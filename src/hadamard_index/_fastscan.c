#include <stddef.h>
#include <stdint.h>
#if defined(__wasm__)
#define HI_SQRTF(x) __builtin_sqrtf(x)
#define HI_FABSF(x) __builtin_fabsf(x)
#define HI_ISFINITE(x) (((x) == (x)) && (((x) - (x)) == 0.0f))
#define HI_LRINTF(x) ((int)((x) >= 0.0f ? ((x) + 0.5f) : ((x) - 0.5f)))
#define HI_EXPORT __attribute__((visibility("default")))

void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}

void *memset(void *dst, int c, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    uint8_t v = (uint8_t)c;
    for (size_t i = 0; i < n; i++) d[i] = v;
    return dst;
}

extern unsigned char __heap_base;
static size_t hi_wasm_heap_ptr = 0u;

HI_EXPORT size_t hadamard_wasm_heap_base(void) {
    return (size_t)&__heap_base;
}

HI_EXPORT size_t hadamard_wasm_alloc(size_t nbytes) {
    if (hi_wasm_heap_ptr == 0u) {
        hi_wasm_heap_ptr = ((size_t)&__heap_base + 15u) & ~(size_t)15u;
    }
    size_t aligned = (nbytes + 15u) & ~(size_t)15u;
    if (aligned < nbytes) {
        return 0u;
    }
    size_t ptr = hi_wasm_heap_ptr;
    size_t end = ptr + aligned;
    if (end < ptr) {
        return 0u;
    }
    size_t cur_bytes = __builtin_wasm_memory_size(0) << 16;
    if (end > cur_bytes) {
        size_t need_pages = ((end - cur_bytes) + 65535u) >> 16;
        if (__builtin_wasm_memory_grow(0, need_pages) == (size_t)-1) {
            return 0u;
        }
    }
    hi_wasm_heap_ptr = end;
    return ptr;
}

HI_EXPORT void hadamard_wasm_reset(size_t mark) {
    size_t base = ((size_t)&__heap_base + 15u) & ~(size_t)15u;
    hi_wasm_heap_ptr = (mark < base) ? base : ((mark + 15u) & ~(size_t)15u);
}

#define HI_MALLOC(sz) ((void *)hadamard_wasm_alloc(sz))
#define HI_FREE(p) ((void)(p))
#else
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define HI_SQRTF(x) sqrtf(x)
#define HI_FABSF(x) fabsf(x)
#define HI_ISFINITE(x) isfinite(x)
#define HI_LRINTF(x) ((int)lrintf(x))
#define HI_MALLOC(sz) malloc(sz)
#define HI_FREE(p) free(p)
#define HI_EXPORT
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define HADAMARD_NEON 1
#else
#define HADAMARD_NEON 0
#endif

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define HADAMARD_WASM_SIMD 1
#else
#define HADAMARD_WASM_SIMD 0
#endif

#if defined(__SSSE3__) && !HADAMARD_NEON && !HADAMARD_WASM_SIMD
#include <tmmintrin.h>
#define HADAMARD_X86_SSSE3 1
#else
#define HADAMARD_X86_SSSE3 0
#endif

#define HADAMARD_SIMD_PACKED (HADAMARD_NEON || HADAMARD_WASM_SIMD || HADAMARD_X86_SSSE3)

#define HI_MAX_DIM 1024u
#define HI_MAX_BYTES_PER_VEC 256u
#define HI_MAX_CAND_K 4096u
#define HI_MAX_N ((SIZE_MAX - 15u) / (HI_MAX_DIM * sizeof(float)))
#define HI_SPLITMIX_SEED 0x484144414D415244ULL

#if defined(__wasm__)
#define HI_THREAD_LOCAL
#elif defined(_MSC_VER)
#define HI_THREAD_LOCAL __declspec(thread)
#else
#define HI_THREAD_LOCAL __thread
#endif

static HI_THREAD_LOCAL uint64_t hi_thread_seed = HI_SPLITMIX_SEED;

HI_EXPORT uint64_t hadamard_set_thread_seed(uint64_t seed) {
    uint64_t prev = hi_thread_seed;
    hi_thread_seed = (seed == 0ULL) ? HI_SPLITMIX_SEED : seed;
    return prev;
}

HI_EXPORT uint64_t hadamard_get_thread_seed(void) {
    return hi_thread_seed;
}

static const float HI_LLOYD2_THRESH[3] = {
    -0.98159883f,
    0.0f,
    0.98159883f,
};

static const float HI_LLOYD2_LEVELS[4] = {
    -1.51041761f,
    -0.45278004f,
    0.45278004f,
    1.51041761f,
};

static inline int is_supported_dim(size_t dim) {
    return dim == 128u || dim == 256u || dim == 512u || dim == 768u || dim == 1024u;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void fwht_pow2_inplace(float *buf, size_t n) {
    for (size_t step = 1; step < n; step <<= 1) {
        for (size_t i = 0; i < n; i += (step << 1)) {
            for (size_t j = 0; j < step; j++) {
                float a = buf[i + j];
                float b = buf[i + j + step];
                buf[i + j] = a + b;
                buf[i + j + step] = a - b;
            }
        }
    }
}

HI_EXPORT int hadamard_rotate_seeded_f32(const float *in, float *out, size_t dim, int mode, uint64_t seed) {
    if (in == NULL || out == NULL || !is_supported_dim(dim)) {
        return -1;
    }
    if (mode <= 0) {
        if (out != in) {
            memcpy(out, in, dim * sizeof(float));
        }
        return 0;
    }

    uint64_t state = (seed == 0ULL) ? HI_SPLITMIX_SEED : seed;

    if (dim == 768u) {
        for (size_t j = 0; j < 768u; j++) {
            uint64_t z = splitmix64_next(&state);
            out[j] = (z & 1ULL) ? in[j] : -in[j];
        }
        const float inv16 = 1.0f / 16.0f;
        for (size_t blk = 0; blk < 3u; blk++) {
            float *p = out + blk * 256u;
            fwht_pow2_inplace(p, 256u);
            for (size_t j = 0; j < 256u; j++) {
                p[j] *= inv16;
            }
        }
        const float two_thirds = 2.0f / 3.0f;
        for (size_t j = 0; j < 256u; j++) {
            float a = out[j];
            float b = out[256u + j];
            float c = out[512u + j];
            float t = two_thirds * (a + b + c);
            out[j] = a - t;
            out[256u + j] = b - t;
            out[512u + j] = c - t;
        }
        for (size_t j = 0; j < 768u; j++) {
            uint64_t z = splitmix64_next(&state);
            out[j] = (z & 1ULL) ? out[j] : -out[j];
        }
        for (size_t blk = 0; blk < 3u; blk++) {
            float *p = out + blk * 256u;
            fwht_pow2_inplace(p, 256u);
            for (size_t j = 0; j < 256u; j++) {
                p[j] *= inv16;
            }
        }
        return 0;
    }

    const float inv_sqrt = 1.0f / HI_SQRTF((float)dim);
    for (size_t j = 0; j < dim; j++) {
        uint64_t z = splitmix64_next(&state);
        out[j] = (z & 1ULL) ? in[j] : -in[j];
    }
    fwht_pow2_inplace(out, dim);
    for (size_t j = 0; j < dim; j++) {
        out[j] *= inv_sqrt;
    }

    if (mode >= 2) {

        float tmp[HI_MAX_DIM];
        const size_t mask = dim - 1u;
        for (size_t j = 0; j < dim; j++) {
            uint64_t z = splitmix64_next(&state);
            float v = out[(j * 17u + 5u) & mask];
            tmp[j] = (z & 1ULL) ? v : -v;
        }
        fwht_pow2_inplace(tmp, dim);
        for (size_t j = 0; j < dim; j++) {
            out[j] = tmp[j] * inv_sqrt;
        }
    }
    return 0;
}

HI_EXPORT int hadamard_rotate_ex_f32(const float *in, float *out, size_t dim, int mode) {
    return hadamard_rotate_seeded_f32(in, out, dim, mode, hi_thread_seed);
}

HI_EXPORT int hadamard_rotate_f32(const float *in, float *out, size_t dim) {
    return hadamard_rotate_ex_f32(in, out, dim, 1);
}

static inline float normalize_vec_f32(const float *in, float *out, size_t dim) {
    float nsq = 0.0f;
    for (size_t j = 0; j < dim; j++) {
        float x = in[j];
        if (!HI_ISFINITE(x)) {
            for (size_t k = 0; k < dim; k++) {
                out[k] = 0.0f;
            }
            return 0.0f;
        }
        nsq += x * x;
    }
    if (!HI_ISFINITE(nsq)) {

        float max_abs = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            float a = HI_FABSF(in[j]);
            if (a > max_abs) max_abs = a;
        }
        if (!(max_abs > 0.0f) || !HI_ISFINITE(max_abs)) {
            for (size_t k = 0; k < dim; k++) out[k] = 0.0f;
            return 0.0f;
        }
        float inv_m = 1.0f / max_abs;
        float scaled_nsq = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            float s = in[j] * inv_m;
            scaled_nsq += s * s;
        }
        float scaled_norm = HI_SQRTF(scaled_nsq);
        if (!(scaled_norm > 0.0f) || !HI_ISFINITE(scaled_norm)) {
            for (size_t k = 0; k < dim; k++) out[k] = 0.0f;
            return 0.0f;
        }
        float inv = inv_m / scaled_norm;
        for (size_t j = 0; j < dim; j++) {
            out[j] = in[j] * inv;
        }
        return max_abs;
    }
    float norm = HI_SQRTF(nsq);
    if (HI_ISFINITE(norm) && norm > 1e-8f) {
        float inv = 1.0f / norm;
        for (size_t j = 0; j < dim; j++) {
            out[j] = in[j] * inv;
        }
        return norm;
    }
    for (size_t j = 0; j < dim; j++) {
        out[j] = 0.0f;
    }
    return 0.0f;
}

static inline int vec_all_finite_f32(const float *v, size_t len) {
    for (size_t j = 0; j < len; j++) {
        if (!HI_ISFINITE(v[j])) {
            return 0;
        }
    }
    return 1;
}

HI_EXPORT int rabitq_encode_1bit(
    const float *vecs,
    size_t n,
    size_t dim,
    const float *centroid,
    int use_hadamard,
    uint8_t *out_bits,
    float *out_factors,
    float *out_proj_mu
) {
    if (vecs == NULL || out_bits == NULL || !is_supported_dim(dim) || n > HI_MAX_N) {
        return -1;
    }
    const size_t bytes_per_vec = dim / 8u;
    float mu_hat[HI_MAX_DIM];
    int has_mu = 0;
    if (centroid != NULL) {
        float mu_norm = normalize_vec_f32(centroid, mu_hat, dim);
        has_mu = (mu_norm > 1e-8f);
    }

    float unit[HI_MAX_DIM];
    float res[HI_MAX_DIM];
    float rot[HI_MAX_DIM];

    for (size_t i = 0; i < n; i++) {
        const float *row = vecs + i * dim;
        uint8_t *dst = out_bits + i * bytes_per_vec;
        memset(dst, 0, bytes_per_vec);

        float norm = normalize_vec_f32(row, unit, dim);
        if (norm <= 1e-8f) {
            if (out_factors != NULL) out_factors[i] = 0.0f;
            if (out_proj_mu != NULL) out_proj_mu[i] = 0.0f;
            continue;
        }

        float a_i = 0.0f;
        float rho_sq = 0.0f;
        if (has_mu) {
            for (size_t j = 0; j < dim; j++) {
                a_i += unit[j] * mu_hat[j];
            }
            for (size_t j = 0; j < dim; j++) {
                float r = unit[j] - a_i * mu_hat[j];
                res[j] = r;
                rho_sq += r * r;
            }
        } else {
            for (size_t j = 0; j < dim; j++) {
                res[j] = unit[j];
                rho_sq += unit[j] * unit[j];
            }
        }

        if (out_proj_mu != NULL) {
            out_proj_mu[i] = a_i;
        }

        const float *src = res;
        if (use_hadamard > 0) {
            hadamard_rotate_ex_f32(res, rot, dim, use_hadamard);
            src = rot;
        }

        float l1 = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            float v = src[j];
            l1 += HI_FABSF(v);
            if (v > 0.0f) {
                dst[j >> 3] |= (uint8_t)(1u << (j & 7u));
            }
        }
        if (out_factors != NULL) {
            out_factors[i] = (l1 > 1e-8f) ? (rho_sq / l1) : 0.0f;
        }
    }
    return 0;
}

HI_EXPORT int rabitq_encode_2bit(
    const float *vecs,
    size_t n,
    size_t dim,
    const float *centroid,
    int use_hadamard,
    uint8_t *out_codes,
    float *out_factors,
    float *out_proj_mu
) {
    if (vecs == NULL || out_codes == NULL || !is_supported_dim(dim) || n > HI_MAX_N) {
        return -1;
    }
    const size_t bytes_per_vec = dim / 4u;
    const float sqrt_d = HI_SQRTF((float)dim);
    float mu_hat[HI_MAX_DIM];
    int has_mu = 0;
    if (centroid != NULL) {
        float mu_norm = normalize_vec_f32(centroid, mu_hat, dim);
        has_mu = (mu_norm > 1e-8f);
    }

    float unit[HI_MAX_DIM];
    float res[HI_MAX_DIM];
    float rot[HI_MAX_DIM];

    for (size_t i = 0; i < n; i++) {
        const float *row = vecs + i * dim;
        uint8_t *dst = out_codes + i * bytes_per_vec;
        memset(dst, 0, bytes_per_vec);

        float norm = normalize_vec_f32(row, unit, dim);
        if (norm <= 1e-8f) {
            if (out_factors != NULL) out_factors[i] = 0.0f;
            if (out_proj_mu != NULL) out_proj_mu[i] = 0.0f;
            continue;
        }

        float a_i = 0.0f;
        float rho_sq = 0.0f;
        if (has_mu) {
            for (size_t j = 0; j < dim; j++) {
                a_i += unit[j] * mu_hat[j];
            }
            for (size_t j = 0; j < dim; j++) {
                float r = unit[j] - a_i * mu_hat[j];
                res[j] = r;
                rho_sq += r * r;
            }
        } else {
            for (size_t j = 0; j < dim; j++) {
                res[j] = unit[j];
                rho_sq += unit[j] * unit[j];
            }
        }

        if (out_proj_mu != NULL) {
            out_proj_mu[i] = a_i;
        }

        float rho = HI_SQRTF(rho_sq);
        if (rho <= 1e-8f) {
            if (out_factors != NULL) out_factors[i] = 0.0f;
            continue;
        }

        const float *src = res;
        if (use_hadamard > 0) {
            hadamard_rotate_ex_f32(res, rot, dim, use_hadamard);
            src = rot;
        }

        float inv_sigma = sqrt_d / rho;
        float dot_cr = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            float v = src[j];
            float z = v * inv_sigma;
            uint8_t code;
            if (z < HI_LLOYD2_THRESH[1]) {
                code = (z < HI_LLOYD2_THRESH[0]) ? 0u : 1u;
            } else {
                code = (z < HI_LLOYD2_THRESH[2]) ? 2u : 3u;
            }
            dst[j >> 2] |= (uint8_t)(code << ((j & 3u) * 2u));
            dot_cr += HI_LLOYD2_LEVELS[code] * v;
        }
        if (out_factors != NULL) {
            out_factors[i] = (HI_FABSF(dot_cr) > 1e-8f) ? (rho_sq / dot_cr) : 0.0f;
        }
    }
    return 0;
}

HI_EXPORT int quantize_int8_rows(
    const float *vecs,
    size_t n,
    size_t dim,
    int8_t *out_i8,
    float *out_scales
) {
    if (vecs == NULL || out_i8 == NULL || dim == 0u || dim > HI_MAX_DIM || n > HI_MAX_N) {
        return -1;
    }
    float unit[HI_MAX_DIM];
    for (size_t i = 0; i < n; i++) {
        normalize_vec_f32(vecs + i * dim, unit, dim);
        float max_abs = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            float a = HI_FABSF(unit[j]);
            if (a > max_abs) {
                max_abs = a;
            }
        }
        float scale = max_abs / 127.0f;
        if (scale < 1e-8f) {
            scale = 1e-8f;
        }
        float inv_scale = 1.0f / scale;
        int8_t *dst = out_i8 + i * dim;
        for (size_t j = 0; j < dim; j++) {
            int q = HI_LRINTF(unit[j] * inv_scale);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            dst[j] = (int8_t)q;
        }
        if (out_scales != NULL) {
            out_scales[i] = scale;
        }
    }
    return 0;
}

static inline uint16_t row_hamming256(
    const uint8_t *row,
    uint64_t q0,
    uint64_t q1,
    uint64_t q2,
    uint64_t q3
) {
#if HADAMARD_NEON
    uint8x16_t r0 = vld1q_u8(row);
    uint8x16_t r1 = vld1q_u8(row + 16);
    uint64x2_t qv0 = {q0, q1};
    uint64x2_t qv1 = {q2, q3};
    uint8x16_t c0 = vcntq_u8(veorq_u8(r0, vreinterpretq_u8_u64(qv0)));
    uint8x16_t c1 = vcntq_u8(veorq_u8(r1, vreinterpretq_u8_u64(qv1)));
    return (uint16_t)(vaddlvq_u8(c0) + vaddlvq_u8(c1));
#else
    uint64_t r0, r1, r2, r3;
    memcpy(&r0, row + 0, 8);
    memcpy(&r1, row + 8, 8);
    memcpy(&r2, row + 16, 8);
    memcpy(&r3, row + 24, 8);
    return (uint16_t)(
        __builtin_popcountll(r0 ^ q0)
        + __builtin_popcountll(r1 ^ q1)
        + __builtin_popcountll(r2 ^ q2)
        + __builtin_popcountll(r3 ^ q3)
    );
#endif
}

HI_EXPORT size_t hamming_topk_u64(
    const uint8_t *bits,
    const uint8_t *codes,
    size_t n,
    const uint8_t *query,
    int filter_mode,
    size_t k,
    int64_t *out_idx,
    uint16_t *out_dist,
    uint16_t *scratch
) {
    if (n == 0 || k == 0 || bits == NULL || query == NULL || out_idx == NULL || n > HI_MAX_N) {
        return 0;
    }
    if (codes != NULL && filter_mode != -1 && (filter_mode < -3 || filter_mode >= 256)) {
        return 0;
    }

    uint64_t q0, q1, q2, q3;
    memcpy(&q0, query + 0, 8);
    memcpy(&q1, query + 8, 8);
    memcpy(&q2, query + 16, 8);
    memcpy(&q3, query + 24, 8);

    int own_dists = (scratch == NULL);
#if defined(__wasm__)
    size_t wasm_mark = hi_wasm_heap_ptr;
#endif
    uint16_t *dists = own_dists ? (uint16_t *)HI_MALLOC(n * sizeof(uint16_t)) : scratch;
    if (dists == NULL) {
        return 0;
    }

    uint32_t hist[257] = {0};
    size_t total_match = 0;

    if (codes == NULL || filter_mode == -1) {
        for (size_t i = 0; i < n; i++) {
            uint16_t d = row_hamming256(bits + i * 32, q0, q1, q2, q3);
            dists[i] = d;
            hist[d]++;
        }
        total_match = n;
    } else if (filter_mode == -2) {
        for (size_t i = 0; i < n; i++) {
            uint8_t c = codes[i];
            if (c != 0 && c != 6) {
                dists[i] = 0xFFFFu;
                continue;
            }
            uint16_t d = row_hamming256(bits + i * 32, q0, q1, q2, q3);
            dists[i] = d;
            hist[d]++;
            total_match++;
        }
    } else if (filter_mode == -3) {
        for (size_t i = 0; i < n; i++) {
            if (codes[i] >= 7) {
                dists[i] = 0xFFFFu;
                continue;
            }
            uint16_t d = row_hamming256(bits + i * 32, q0, q1, q2, q3);
            dists[i] = d;
            hist[d]++;
            total_match++;
        }
    } else {
        uint8_t want_code = (uint8_t)filter_mode;
        for (size_t i = 0; i < n; i++) {
            if (codes[i] != want_code) {
                dists[i] = 0xFFFFu;
                continue;
            }
            uint16_t d = row_hamming256(bits + i * 32, q0, q1, q2, q3);
            dists[i] = d;
            hist[d]++;
            total_match++;
        }
    }

    if (total_match == 0) {
        if (own_dists) {
            HI_FREE(dists);
#if defined(__wasm__)
            hadamard_wasm_reset(wasm_mark);
#endif
        }
        return 0;
    }
    size_t want = k < total_match ? k : total_match;

    size_t cum = 0;
    int thresh = 256;
    for (int d = 0; d <= 256; d++) {
        cum += hist[d];
        if (cum >= want) {
            thresh = d;
            break;
        }
    }

    uint32_t off[257];
    uint32_t acc = 0;
    for (int d = 0; d < thresh; d++) {
        off[d] = acc;
        acc += hist[d];
    }
    size_t tie_pos = acc;

    for (size_t i = 0; i < n; i++) {
        uint16_t d = dists[i];
        if (d < (uint16_t)thresh) {
            uint32_t pos = off[d]++;
            out_idx[pos] = (int64_t)i;
            if (out_dist != NULL) {
                out_dist[pos] = d;
            }
        } else if (d == (uint16_t)thresh && tie_pos < want) {
            out_idx[tie_pos] = (int64_t)i;
            if (out_dist != NULL) {
                out_dist[tie_pos] = d;
            }
            tie_pos++;
        }
    }

    if (own_dists) {
        HI_FREE(dists);
#if defined(__wasm__)
        hadamard_wasm_reset(wasm_mark);
#endif
    }
    return want;
}

static inline float cosine_i8_dim(const int8_t *row, const float *q, size_t dim) {
#if HADAMARD_NEON && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t dot0 = vdupq_n_f32(0.0f);
    float32x4_t dot1 = vdupq_n_f32(0.0f);
    int32x4_t nrm_i = vdupq_n_s32(0);
    for (size_t j = 0; j < dim; j += 16u) {
        int8x16_t b = vld1q_s8(row + j);
        nrm_i = vdotq_s32(nrm_i, b, b);
        int16x8_t w0 = vmovl_s8(vget_low_s8(b));
        int16x8_t w1 = vmovl_s8(vget_high_s8(b));
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0)));
        float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1)));
        float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1)));
        float32x4_t q0 = vld1q_f32(q + j);
        float32x4_t q1 = vld1q_f32(q + j + 4);
        float32x4_t q2 = vld1q_f32(q + j + 8);
        float32x4_t q3 = vld1q_f32(q + j + 12);
        dot0 = vfmaq_f32(dot0, f0, q0);
        dot1 = vfmaq_f32(dot1, f1, q1);
        dot0 = vfmaq_f32(dot0, f2, q2);
        dot1 = vfmaq_f32(dot1, f3, q3);
    }
    float dot = vaddvq_f32(vaddq_f32(dot0, dot1));
    float norm_sq = (float)vaddvq_s32(nrm_i);
#elif HADAMARD_NEON
    float32x4_t dot0 = vdupq_n_f32(0.0f);
    float32x4_t dot1 = vdupq_n_f32(0.0f);
    float32x4_t nrm0 = vdupq_n_f32(0.0f);
    float32x4_t nrm1 = vdupq_n_f32(0.0f);
    for (size_t j = 0; j < dim; j += 8u) {
        int8x8_t b = vld1_s8(row + j);
        int16x8_t w = vmovl_s8(b);
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w)));
        float32x4_t q0 = vld1q_f32(q + j);
        float32x4_t q1 = vld1q_f32(q + j + 4);
        dot0 = vfmaq_f32(dot0, f0, q0);
        dot1 = vfmaq_f32(dot1, f1, q1);
        nrm0 = vfmaq_f32(nrm0, f0, f0);
        nrm1 = vfmaq_f32(nrm1, f1, f1);
    }
    float dot = vaddvq_f32(vaddq_f32(dot0, dot1));
    float norm_sq = vaddvq_f32(vaddq_f32(nrm0, nrm1));
#elif HADAMARD_WASM_SIMD
    v128_t dot0 = wasm_f32x4_splat(0.0f);
    v128_t dot1 = wasm_f32x4_splat(0.0f);
    v128_t nrm_i = wasm_i32x4_splat(0);
    for (size_t j = 0; j < dim; j += 16u) {
        v128_t b = wasm_v128_load(row + j);
        v128_t w0 = wasm_i16x8_extend_low_i8x16(b);
        v128_t w1 = wasm_i16x8_extend_high_i8x16(b);
        nrm_i = wasm_i32x4_add(nrm_i, wasm_i32x4_dot_i16x8(w0, w0));
        nrm_i = wasm_i32x4_add(nrm_i, wasm_i32x4_dot_i16x8(w1, w1));
        v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w0));
        v128_t f1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w0));
        v128_t f2 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w1));
        v128_t f3 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w1));
        dot0 = wasm_f32x4_add(dot0, wasm_f32x4_mul(f0, wasm_v128_load(q + j)));
        dot1 = wasm_f32x4_add(dot1, wasm_f32x4_mul(f1, wasm_v128_load(q + j + 4u)));
        dot0 = wasm_f32x4_add(dot0, wasm_f32x4_mul(f2, wasm_v128_load(q + j + 8u)));
        dot1 = wasm_f32x4_add(dot1, wasm_f32x4_mul(f3, wasm_v128_load(q + j + 12u)));
    }
    v128_t dsum = wasm_f32x4_add(dot0, dot1);
    float dot = wasm_f32x4_extract_lane(dsum, 0) + wasm_f32x4_extract_lane(dsum, 1)
              + wasm_f32x4_extract_lane(dsum, 2) + wasm_f32x4_extract_lane(dsum, 3);
    int32_t nsum = wasm_i32x4_extract_lane(nrm_i, 0) + wasm_i32x4_extract_lane(nrm_i, 1)
                 + wasm_i32x4_extract_lane(nrm_i, 2) + wasm_i32x4_extract_lane(nrm_i, 3);
    float norm_sq = (float)nsum;
#elif HADAMARD_X86_SSSE3
    __m128 dot0 = _mm_setzero_ps();
    __m128 dot1 = _mm_setzero_ps();
    __m128i nrm_i = _mm_setzero_si128();
    const __m128i z = _mm_setzero_si128();
    for (size_t j = 0; j < dim; j += 16u) {
        __m128i b = _mm_loadu_si128((const __m128i *)(row + j));
        __m128i w0 = _mm_srai_epi16(_mm_unpacklo_epi8(z, b), 8);
        __m128i w1 = _mm_srai_epi16(_mm_unpackhi_epi8(z, b), 8);
        nrm_i = _mm_add_epi32(nrm_i, _mm_madd_epi16(w0, w0));
        nrm_i = _mm_add_epi32(nrm_i, _mm_madd_epi16(w1, w1));
        __m128 f0 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(z, w0), 16));
        __m128 f1 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(z, w0), 16));
        __m128 f2 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(z, w1), 16));
        __m128 f3 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(z, w1), 16));
        dot0 = _mm_add_ps(dot0, _mm_mul_ps(f0, _mm_loadu_ps(q + j)));
        dot1 = _mm_add_ps(dot1, _mm_mul_ps(f1, _mm_loadu_ps(q + j + 4u)));
        dot0 = _mm_add_ps(dot0, _mm_mul_ps(f2, _mm_loadu_ps(q + j + 8u)));
        dot1 = _mm_add_ps(dot1, _mm_mul_ps(f3, _mm_loadu_ps(q + j + 12u)));
    }
    float dtmp[4];
    int32_t ntmp[4];
    _mm_storeu_ps(dtmp, _mm_add_ps(dot0, dot1));
    _mm_storeu_si128((__m128i *)ntmp, nrm_i);
    float dot = dtmp[0] + dtmp[1] + dtmp[2] + dtmp[3];
    float norm_sq = (float)(ntmp[0] + ntmp[1] + ntmp[2] + ntmp[3]);
#else
    float dot = 0.0f;
    float norm_sq = 0.0f;
    for (size_t j = 0; j < dim; j++) {
        float v = (float)row[j];
        dot += v * q[j];
        norm_sq += v * v;
    }
#endif
    float norm = HI_SQRTF(norm_sq);
    if (!HI_ISFINITE(dot) || !HI_ISFINITE(norm) || !(norm > 1e-8f)) {
        return 0.0f;
    }
    return dot / norm;
}

static inline float exact_code_dot_1bit(const uint8_t *row, const float *q_rot, size_t dim) {
    float dot = 0.0f;
    const size_t nbytes = dim >> 3;
    for (size_t b = 0; b < nbytes; b++) {
        uint8_t byte = row[b];
        const float *qp = q_rot + (b << 3);
        dot += (byte & 0x01u) ? qp[0] : -qp[0];
        dot += (byte & 0x02u) ? qp[1] : -qp[1];
        dot += (byte & 0x04u) ? qp[2] : -qp[2];
        dot += (byte & 0x08u) ? qp[3] : -qp[3];
        dot += (byte & 0x10u) ? qp[4] : -qp[4];
        dot += (byte & 0x20u) ? qp[5] : -qp[5];
        dot += (byte & 0x40u) ? qp[6] : -qp[6];
        dot += (byte & 0x80u) ? qp[7] : -qp[7];
    }
    return dot;
}

static inline float exact_code_dot_2bit(const uint8_t *row, const float *q_rot, size_t dim) {
    float dot = 0.0f;
    const size_t nbytes = dim >> 2;
    for (size_t b = 0; b < nbytes; b++) {
        uint8_t byte = row[b];
        const float *qp = q_rot + (b << 2);
        dot += HI_LLOYD2_LEVELS[(byte >> 0) & 3u] * qp[0];
        dot += HI_LLOYD2_LEVELS[(byte >> 2) & 3u] * qp[1];
        dot += HI_LLOYD2_LEVELS[(byte >> 4) & 3u] * qp[2];
        dot += HI_LLOYD2_LEVELS[(byte >> 6) & 3u] * qp[3];
    }
    return dot;
}

#if HADAMARD_NEON
static inline void accum_chunk16_stride_neon(
    const uint8_t *base,
    size_t row_stride,
    size_t byte_off,
    const uint8x16_t *lut_lo,
    const uint8x16_t *lut_hi,
    uint8x16_t mask_lo,
    uint16x8_t *acc_lo,
    uint16x8_t *acc_hi
) {
    uint8x16_t r0 = vld1q_u8(base + 0u * row_stride + byte_off);
    uint8x16_t r1 = vld1q_u8(base + 1u * row_stride + byte_off);
    uint8x16_t r2 = vld1q_u8(base + 2u * row_stride + byte_off);
    uint8x16_t r3 = vld1q_u8(base + 3u * row_stride + byte_off);
    uint8x16_t r4 = vld1q_u8(base + 4u * row_stride + byte_off);
    uint8x16_t r5 = vld1q_u8(base + 5u * row_stride + byte_off);
    uint8x16_t r6 = vld1q_u8(base + 6u * row_stride + byte_off);
    uint8x16_t r7 = vld1q_u8(base + 7u * row_stride + byte_off);

    uint8x16_t t0 = vtrn1q_u8(r0, r1);
    uint8x16_t t1 = vtrn2q_u8(r0, r1);
    uint8x16_t t2 = vtrn1q_u8(r2, r3);
    uint8x16_t t3 = vtrn2q_u8(r2, r3);
    uint8x16_t t4 = vtrn1q_u8(r4, r5);
    uint8x16_t t5 = vtrn2q_u8(r4, r5);
    uint8x16_t t6 = vtrn1q_u8(r6, r7);
    uint8x16_t t7 = vtrn2q_u8(r6, r7);

    uint16x8_t u0 = vtrn1q_u16(vreinterpretq_u16_u8(t0), vreinterpretq_u16_u8(t2));
    uint16x8_t u2 = vtrn2q_u16(vreinterpretq_u16_u8(t0), vreinterpretq_u16_u8(t2));
    uint16x8_t u1 = vtrn1q_u16(vreinterpretq_u16_u8(t1), vreinterpretq_u16_u8(t3));
    uint16x8_t u3 = vtrn2q_u16(vreinterpretq_u16_u8(t1), vreinterpretq_u16_u8(t3));
    uint16x8_t u4 = vtrn1q_u16(vreinterpretq_u16_u8(t4), vreinterpretq_u16_u8(t6));
    uint16x8_t u6 = vtrn2q_u16(vreinterpretq_u16_u8(t4), vreinterpretq_u16_u8(t6));
    uint16x8_t u5 = vtrn1q_u16(vreinterpretq_u16_u8(t5), vreinterpretq_u16_u8(t7));
    uint16x8_t u7 = vtrn2q_u16(vreinterpretq_u16_u8(t5), vreinterpretq_u16_u8(t7));

    uint64x2_t vp0 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u16(u0), vreinterpretq_u32_u16(u4)));
    uint64x2_t vp4 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u16(u0), vreinterpretq_u32_u16(u4)));
    uint64x2_t vp1 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u16(u1), vreinterpretq_u32_u16(u5)));
    uint64x2_t vp5 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u16(u1), vreinterpretq_u32_u16(u5)));
    uint64x2_t vp2 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u16(u2), vreinterpretq_u32_u16(u6)));
    uint64x2_t vp6 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u16(u2), vreinterpretq_u32_u16(u6)));
    uint64x2_t vp3 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u16(u3), vreinterpretq_u32_u16(u7)));
    uint64x2_t vp7 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u16(u3), vreinterpretq_u32_u16(u7)));

    uint8x16_t r8  = vld1q_u8(base +  8u * row_stride + byte_off);
    uint8x16_t r9  = vld1q_u8(base +  9u * row_stride + byte_off);
    uint8x16_t r10 = vld1q_u8(base + 10u * row_stride + byte_off);
    uint8x16_t r11 = vld1q_u8(base + 11u * row_stride + byte_off);
    uint8x16_t r12 = vld1q_u8(base + 12u * row_stride + byte_off);
    uint8x16_t r13 = vld1q_u8(base + 13u * row_stride + byte_off);
    uint8x16_t r14 = vld1q_u8(base + 14u * row_stride + byte_off);
    uint8x16_t r15 = vld1q_u8(base + 15u * row_stride + byte_off);

    uint8x16_t t8  = vtrn1q_u8(r8,  r9);
    uint8x16_t t9  = vtrn2q_u8(r8,  r9);
    uint8x16_t t10 = vtrn1q_u8(r10, r11);
    uint8x16_t t11 = vtrn2q_u8(r10, r11);
    uint8x16_t t12 = vtrn1q_u8(r12, r13);
    uint8x16_t t13 = vtrn2q_u8(r12, r13);
    uint8x16_t t14 = vtrn1q_u8(r14, r15);
    uint8x16_t t15 = vtrn2q_u8(r14, r15);

    uint16x8_t u8  = vtrn1q_u16(vreinterpretq_u16_u8(t8),  vreinterpretq_u16_u8(t10));
    uint16x8_t u10 = vtrn2q_u16(vreinterpretq_u16_u8(t8),  vreinterpretq_u16_u8(t10));
    uint16x8_t u9  = vtrn1q_u16(vreinterpretq_u16_u8(t9),  vreinterpretq_u16_u8(t11));
    uint16x8_t u11 = vtrn2q_u16(vreinterpretq_u16_u8(t9),  vreinterpretq_u16_u8(t11));
    uint16x8_t u12 = vtrn1q_u16(vreinterpretq_u16_u8(t12), vreinterpretq_u16_u8(t14));
    uint16x8_t u14 = vtrn2q_u16(vreinterpretq_u16_u8(t12), vreinterpretq_u16_u8(t14));
    uint16x8_t u13 = vtrn1q_u16(vreinterpretq_u16_u8(t13), vreinterpretq_u16_u8(t15));
    uint16x8_t u15 = vtrn2q_u16(vreinterpretq_u16_u8(t13), vreinterpretq_u16_u8(t15));

    uint64x2_t vq0 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u16(u8),  vreinterpretq_u32_u16(u12)));
    uint64x2_t vq4 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u16(u8),  vreinterpretq_u32_u16(u12)));
    uint64x2_t vq1 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u16(u9),  vreinterpretq_u32_u16(u13)));
    uint64x2_t vq5 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u16(u9),  vreinterpretq_u32_u16(u13)));
    uint64x2_t vq2 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u16(u10), vreinterpretq_u32_u16(u14)));
    uint64x2_t vq6 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u16(u10), vreinterpretq_u32_u16(u14)));
    uint64x2_t vq3 = vreinterpretq_u64_u32(vtrn1q_u32(vreinterpretq_u32_u16(u11), vreinterpretq_u32_u16(u15)));
    uint64x2_t vq7 = vreinterpretq_u64_u32(vtrn2q_u32(vreinterpretq_u32_u16(u11), vreinterpretq_u32_u16(u15)));

    uint16x8_t alo0 = *acc_lo;
    uint16x8_t ahi0 = *acc_hi;
    uint16x8_t alo1 = vdupq_n_u16(0);
    uint16x8_t ahi1 = vdupq_n_u16(0);

#define HI_ACCUM_PAIR(P, VP, VQ) do { \
    uint8x16_t c0_ = vreinterpretq_u8_u64(vtrn1q_u64((VP), (VQ))); \
    uint8x16_t c8_ = vreinterpretq_u8_u64(vtrn2q_u64((VP), (VQ))); \
    uint8x16_t lo0_ = vqtbl1q_u8(lut_lo[byte_off + (P)], vandq_u8(c0_, mask_lo)); \
    uint8x16_t hi0_ = vqtbl1q_u8(lut_hi[byte_off + (P)], vshrq_n_u8(c0_, 4)); \
    uint8x16_t lo8_ = vqtbl1q_u8(lut_lo[byte_off + (P) + 8u], vandq_u8(c8_, mask_lo)); \
    uint8x16_t hi8_ = vqtbl1q_u8(lut_hi[byte_off + (P) + 8u], vshrq_n_u8(c8_, 4)); \
    alo0 = vaddq_u16(alo0, vaddl_u8(vget_low_u8(lo0_), vget_low_u8(hi0_))); \
    ahi0 = vaddq_u16(ahi0, vaddl_high_u8(lo0_, hi0_)); \
    alo1 = vaddq_u16(alo1, vaddl_u8(vget_low_u8(lo8_), vget_low_u8(hi8_))); \
    ahi1 = vaddq_u16(ahi1, vaddl_high_u8(lo8_, hi8_)); \
} while (0)

    HI_ACCUM_PAIR(0u, vp0, vq0);
    HI_ACCUM_PAIR(1u, vp1, vq1);
    HI_ACCUM_PAIR(2u, vp2, vq2);
    HI_ACCUM_PAIR(3u, vp3, vq3);
    HI_ACCUM_PAIR(4u, vp4, vq4);
    HI_ACCUM_PAIR(5u, vp5, vq5);
    HI_ACCUM_PAIR(6u, vp6, vq6);
    HI_ACCUM_PAIR(7u, vp7, vq7);

#undef HI_ACCUM_PAIR

    *acc_lo = vaddq_u16(alo0, alo1);
    *acc_hi = vaddq_u16(ahi0, ahi1);
}

static inline void accum_vec16_u32_neon(
    const uint8_t *base,
    size_t bytes_per_vec,
    const uint8x16_t *lut_lo,
    const uint8x16_t *lut_hi,
    uint8x16_t mask_lo,
    uint32x4_t *tot0,
    uint32x4_t *tot1,
    uint32x4_t *tot2,
    uint32x4_t *tot3
) {
    uint32x4_t t0 = vdupq_n_u32(0);
    uint32x4_t t1 = vdupq_n_u32(0);
    uint32x4_t t2 = vdupq_n_u32(0);
    uint32x4_t t3 = vdupq_n_u32(0);

    for (size_t off = 0; off < bytes_per_vec; off += 16u) {
        uint16x8_t clo = vdupq_n_u16(0);
        uint16x8_t chi = vdupq_n_u16(0);
        accum_chunk16_stride_neon(base, bytes_per_vec, off, lut_lo, lut_hi, mask_lo, &clo, &chi);
        t0 = vaddw_u16(t0, vget_low_u16(clo));
        t1 = vaddw_u16(t1, vget_high_u16(clo));
        t2 = vaddw_u16(t2, vget_low_u16(chi));
        t3 = vaddw_u16(t3, vget_high_u16(chi));
    }
    *tot0 = t0;
    *tot1 = t1;
    *tot2 = t2;
    *tot3 = t3;
}
#endif

static inline uint16_t rabitq_quantize_est(float est) {
    if (!HI_ISFINITE(est)) {
        return 1u;
    }
    if (est < -2.0f) {
        est = -2.0f;
    } else if (est > 2.0f) {
        est = 2.0f;
    }
    int v = HI_LRINTF((est + 2.0f) * 4096.0f);
    if (v < 1) v = 1;
    if (v > 16383) v = 16383;
    return (uint16_t)v;
}

#if HADAMARD_NEON

static inline uint16x8_t rabitq_quantize_vec8_neon(
    float32x4_t x0,
    float32x4_t x1,
    float32x4_t v_one_f,
    float32x4_t v_maxq_f,
    uint16x8_t v_one_u16,
    uint16x8_t v_maxq_u16
) {
    const float32x4_t v_inf = vdupq_n_f32(INFINITY);
    const uint32x4_t v_one_u32 = vdupq_n_u32(1u);
    const uint32x4_t fin0 = vandq_u32(vceqq_f32(x0, x0), vcltq_f32(vabsq_f32(x0), v_inf));
    const uint32x4_t fin1 = vandq_u32(vceqq_f32(x1, x1), vcltq_f32(vabsq_f32(x1), v_inf));
    const float32x4_t c0 = vminnmq_f32(v_maxq_f, vmaxnmq_f32(v_one_f, x0));
    const float32x4_t c1 = vminnmq_f32(v_maxq_f, vmaxnmq_f32(v_one_f, x1));
    const uint32x4_t u0 = vbslq_u32(fin0, vcvtq_u32_f32(vrndnq_f32(c0)), v_one_u32);
    const uint32x4_t u1 = vbslq_u32(fin1, vcvtq_u32_f32(vrndnq_f32(c1)), v_one_u32);
    uint16x8_t u = vcombine_u16(vqmovn_u32(u0), vqmovn_u32(u1));
    return vminq_u16(v_maxq_u16, vmaxq_u16(v_one_u16, u));
}
#endif

static void build_lut_tables(
    const float *q_lut,
    size_t dim,
    int bits_per_dim,
    float *out_scale,
    uint8_t tbl_lo_arr[HI_MAX_BYTES_PER_VEC][16],
    uint8_t tbl_hi_arr[HI_MAX_BYTES_PER_VEC][16]
) {
    if (!vec_all_finite_f32(q_lut, dim)) {
        *out_scale = 0.0f;
        return;
    }
    if (bits_per_dim == 1) {
        const size_t nbytes = dim >> 3;
        float max_nib = 0.0f;
        for (size_t t = 0; t < (dim >> 2); t++) {
            float nl1 = HI_FABSF(q_lut[t * 4u + 0u]) + HI_FABSF(q_lut[t * 4u + 1u])
                      + HI_FABSF(q_lut[t * 4u + 2u]) + HI_FABSF(q_lut[t * 4u + 3u]);
            if (nl1 > max_nib) max_nib = nl1;
        }
        if (!(max_nib >= 1e-8f) || !HI_ISFINITE(max_nib)) {
            *out_scale = 0.0f;
            return;
        }
        float scale = 120.0f / max_nib;
        *out_scale = scale;
        for (size_t b = 0; b < nbytes; b++) {
            float w0 = q_lut[b * 8u + 0u] * scale;
            float w1 = q_lut[b * 8u + 1u] * scale;
            float w2 = q_lut[b * 8u + 2u] * scale;
            float w3 = q_lut[b * 8u + 3u] * scale;
            float w4 = q_lut[b * 8u + 4u] * scale;
            float w5 = q_lut[b * 8u + 5u] * scale;
            float w6 = q_lut[b * 8u + 6u] * scale;
            float w7 = q_lut[b * 8u + 7u] * scale;
            for (int m = 0; m < 16; m++) {
                float slo = ((m & 1) ? w0 : -w0) + ((m & 2) ? w1 : -w1)
                          + ((m & 4) ? w2 : -w2) + ((m & 8) ? w3 : -w3);
                float shi = ((m & 1) ? w4 : -w4) + ((m & 2) ? w5 : -w5)
                          + ((m & 4) ? w6 : -w6) + ((m & 8) ? w7 : -w7);
                int vlo = 128 + HI_LRINTF(slo);
                int vhi = 128 + HI_LRINTF(shi);
                if (vlo < 1) vlo = 1;
                if (vlo > 255) vlo = 255;
                if (vhi < 1) vhi = 1;
                if (vhi > 255) vhi = 255;
                tbl_lo_arr[b][m] = (uint8_t)vlo;
                tbl_hi_arr[b][m] = (uint8_t)vhi;
            }
        }
    } else {
        const size_t nbytes = dim >> 2;
        const float max_lvl = HI_LLOYD2_LEVELS[3];
        float max_nib = 0.0f;
        for (size_t t = 0; t < (dim >> 1); t++) {
            float nl1 = max_lvl * (HI_FABSF(q_lut[t * 2u + 0u]) + HI_FABSF(q_lut[t * 2u + 1u]));
            if (nl1 > max_nib) max_nib = nl1;
        }
        if (!(max_nib >= 1e-8f) || !HI_ISFINITE(max_nib)) {
            *out_scale = 0.0f;
            return;
        }
        float scale = 120.0f / max_nib;
        *out_scale = scale;
        for (size_t b = 0; b < nbytes; b++) {
            float q0 = q_lut[b * 4u + 0u] * scale;
            float q1 = q_lut[b * 4u + 1u] * scale;
            float q2 = q_lut[b * 4u + 2u] * scale;
            float q3 = q_lut[b * 4u + 3u] * scale;
            for (int c1 = 0; c1 < 4; c1++) {
                float l1 = HI_LLOYD2_LEVELS[c1];
                for (int c0 = 0; c0 < 4; c0++) {
                    float l0 = HI_LLOYD2_LEVELS[c0];
                    int m = c0 | (c1 << 2);
                    int vlo = 128 + HI_LRINTF(q0 * l0 + q1 * l1);
                    int vhi = 128 + HI_LRINTF(q2 * l0 + q3 * l1);
                    if (vlo < 1) vlo = 1;
                    if (vlo > 255) vlo = 255;
                    if (vhi < 1) vhi = 1;
                    if (vhi > 255) vhi = 255;
                    tbl_lo_arr[b][m] = (uint8_t)vlo;
                    tbl_hi_arr[b][m] = (uint8_t)vhi;
                }
            }
        }
    }
}

HI_EXPORT size_t rabitq_search_topk(
    const uint8_t *codes,
    const float *factors,
    const float *proj_mu,
    const int8_t *int8_vecs,
    const uint8_t *filter_codes,
    const int16_t *years,
    size_t n,
    size_t dim,
    int bits_per_dim,
    const float *query_f32,
    const float *centroid,
    int filter_mode,
    int min_year,
    int max_year,
    int use_hadamard,
    size_t cand_k,
    size_t out_k,
    int64_t *out_idx,
    float *out_score,
    uint16_t *scratch
) {
    if (n == 0 || cand_k == 0 || out_k == 0 || codes == NULL || query_f32 == NULL
        || out_idx == NULL || out_score == NULL || !is_supported_dim(dim)
        || (bits_per_dim != 1 && bits_per_dim != 2) || n > HI_MAX_N) {
        return 0;
    }
    if (cand_k > HI_MAX_CAND_K) {
        cand_k = HI_MAX_CAND_K;
    }
    if (out_k > cand_k) {
        out_k = cand_k;
    }

    float q_unit[HI_MAX_DIM];
    float q_norm = normalize_vec_f32(query_f32, q_unit, dim);
    if (q_norm <= 1e-8f) {
        return 0;
    }

    float q_perp[HI_MAX_DIM];
    float b_q = 0.0f;
    int has_orth_mu = 0;
    if (centroid != NULL && proj_mu != NULL) {
        float mu_hat[HI_MAX_DIM];
        float mu_norm = normalize_vec_f32(centroid, mu_hat, dim);
        if (mu_norm > 1e-8f) {
            has_orth_mu = 1;
            for (size_t j = 0; j < dim; j++) {
                b_q += q_unit[j] * mu_hat[j];
            }
            for (size_t j = 0; j < dim; j++) {
                q_perp[j] = q_unit[j] - b_q * mu_hat[j];
            }
        }
    }
    const float *q_for_rot = has_orth_mu ? q_perp : q_unit;

    float q_rot_buf[HI_MAX_DIM];
    const float *q_lut = q_for_rot;
    if (use_hadamard > 0) {
        hadamard_rotate_ex_f32(q_for_rot, q_rot_buf, dim, use_hadamard);
        q_lut = q_rot_buf;
    }

    const size_t bytes_per_vec = (bits_per_dim == 1) ? (dim >> 3) : (dim >> 2);
    const size_t n_nibbles = bytes_per_vec * 2u;
    const float bias = (float)(n_nibbles * 128u);
    const float default_scale = (bits_per_dim == 1)
        ? (1.25331414f / HI_SQRTF((float)dim))
        : (1.0f / (0.88253f * HI_SQRTF((float)dim)));
    const int use_est = (factors != NULL) || has_orth_mu;

    int store_shift = 0;
    if (n_nibbles > 256u) {
        store_shift = 3;
    } else if (n_nibbles > 128u) {
        store_shift = 2;
    } else if (n_nibbles > 64u) {
        store_shift = 1;
    }

    uint8_t tbl_lo_arr[HI_MAX_BYTES_PER_VEC][16];
    uint8_t tbl_hi_arr[HI_MAX_BYTES_PER_VEC][16];
    float scale = 0.0f;
    build_lut_tables(q_lut, dim, bits_per_dim, &scale, tbl_lo_arr, tbl_hi_arr);

    const int zero_perp = (scale <= 0.0f);
    if (zero_perp && !has_orth_mu) {
        return 0;
    }
    const float inv_scale = zero_perp ? 0.0f : (1.0f / scale);

    int own_buf = (scratch == NULL);
#if defined(__wasm__)
    size_t wasm_mark = hi_wasm_heap_ptr;
#endif
    uint16_t *asym = own_buf ? (uint16_t *)HI_MALLOC(n * sizeof(uint16_t)) : scratch;
    if (asym == NULL) {
        return 0;
    }

    uint32_t hist[1024] = {0};
    size_t total_match = 0;
    const int has_year_filter = (years != NULL && (min_year > 0 || max_year > 0));
    const int has_code_filter = (filter_codes != NULL && filter_mode != -1);

#if HADAMARD_NEON
    uint8x16_t lut_lo[HI_MAX_BYTES_PER_VEC];
    uint8x16_t lut_hi[HI_MAX_BYTES_PER_VEC];
    if (!zero_perp) {
        for (size_t b = 0; b < bytes_per_vec; b++) {
            lut_lo[b] = vld1q_u8(tbl_lo_arr[b]);
            lut_hi[b] = vld1q_u8(tbl_hi_arr[b]);
        }
    }
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const float32x4_t v_bias = vdupq_n_f32(bias);
    const float32x4_t v_inv_scale_q = vdupq_n_f32(inv_scale * 4096.0f);
    const float32x4_t v_two_q = vdupq_n_f32(2.0f * 4096.0f);
    const float32x4_t v_bq_q = vdupq_n_f32(b_q * 4096.0f);
    const float32x4_t v_one_f = vdupq_n_f32(1.0f);
    const float32x4_t v_def_f = vdupq_n_f32(default_scale);
    const float32x4_t v_maxq_f = vdupq_n_f32(16383.0f);
    const int32x4_t v_neg_shift = vdupq_n_s32(-store_shift);
    const uint16x8_t v_one_u16 = vdupq_n_u16(1u);
    const uint16x8_t v_maxq_u16 = vdupq_n_u16(16383u);

    if (!has_code_filter && !has_year_filter) {
        size_t i = 0;
        const size_t pf_stride = 32u * bytes_per_vec;
        for (; i + 16u <= n; i += 16u) {
            uint16x8_t acc_lo, acc_hi;
            if (zero_perp) {
                float32x4_t a0 = vld1q_f32(proj_mu + i);
                float32x4_t a1 = vld1q_f32(proj_mu + i + 4u);
                float32x4_t a2 = vld1q_f32(proj_mu + i + 8u);
                float32x4_t a3 = vld1q_f32(proj_mu + i + 12u);
                acc_lo = rabitq_quantize_vec8_neon(
                    vfmaq_f32(v_two_q, a0, v_bq_q), vfmaq_f32(v_two_q, a1, v_bq_q),
                    v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                );
                acc_hi = rabitq_quantize_vec8_neon(
                    vfmaq_f32(v_two_q, a2, v_bq_q), vfmaq_f32(v_two_q, a3, v_bq_q),
                    v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                );
            } else {
                const uint8_t *base = codes + i * bytes_per_vec;
                if (i + 48u <= n) {
                    __builtin_prefetch(base + pf_stride, 0, 0);
                    __builtin_prefetch(base + pf_stride + 128u, 0, 0);
                    __builtin_prefetch(base + pf_stride + 256u, 0, 0);
                    __builtin_prefetch(base + pf_stride + 384u, 0, 0);
                    if (factors != NULL) __builtin_prefetch(factors + i + 32u, 0, 0);
                    if (has_orth_mu) __builtin_prefetch(proj_mu + i + 32u, 0, 0);
                }
                uint32x4_t tot0, tot1, tot2, tot3;
                accum_vec16_u32_neon(base, bytes_per_vec, lut_lo, lut_hi, mask_lo, &tot0, &tot1, &tot2, &tot3);

                if (use_est) {
                    float32x4_t f0 = (factors != NULL) ? vld1q_f32(factors + i) : v_def_f;
                    float32x4_t f1 = (factors != NULL) ? vld1q_f32(factors + i + 4u) : v_def_f;
                    float32x4_t f2 = (factors != NULL) ? vld1q_f32(factors + i + 8u) : v_def_f;
                    float32x4_t f3 = (factors != NULL) ? vld1q_f32(factors + i + 12u) : v_def_f;
                    float32x4_t d0 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot0), v_bias), v_inv_scale_q);
                    float32x4_t d1 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot1), v_bias), v_inv_scale_q);
                    float32x4_t d2 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot2), v_bias), v_inv_scale_q);
                    float32x4_t d3 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot3), v_bias), v_inv_scale_q);
                    float32x4_t b0 = v_two_q, b1 = v_two_q, b2 = v_two_q, b3 = v_two_q;
                    if (has_orth_mu) {
                        b0 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i), v_bq_q);
                        b1 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 4u), v_bq_q);
                        b2 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 8u), v_bq_q);
                        b3 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 12u), v_bq_q);
                    }
                    acc_lo = rabitq_quantize_vec8_neon(
                        vfmaq_f32(b0, f0, d0), vfmaq_f32(b1, f1, d1),
                        v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                    );
                    acc_hi = rabitq_quantize_vec8_neon(
                        vfmaq_f32(b2, f2, d2), vfmaq_f32(b3, f3, d3),
                        v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                    );
                } else {
                    uint32x4_t s0 = vshlq_u32(tot0, v_neg_shift);
                    uint32x4_t s1 = vshlq_u32(tot1, v_neg_shift);
                    uint32x4_t s2 = vshlq_u32(tot2, v_neg_shift);
                    uint32x4_t s3 = vshlq_u32(tot3, v_neg_shift);
                    acc_lo = vminq_u16(v_maxq_u16, vmaxq_u16(v_one_u16, vcombine_u16(vqmovn_u32(s0), vqmovn_u32(s1))));
                    acc_hi = vminq_u16(v_maxq_u16, vmaxq_u16(v_one_u16, vcombine_u16(vqmovn_u32(s2), vqmovn_u32(s3))));
                }
            }
            vst1q_u16(asym + i, acc_lo);
            vst1q_u16(asym + i + 8u, acc_hi);
            uint16x8_t bin_lo = vshrq_n_u16(acc_lo, 4);
            uint16x8_t bin_hi = vshrq_n_u16(acc_hi, 4);
            hist[vgetq_lane_u16(bin_lo, 0)]++;
            hist[vgetq_lane_u16(bin_lo, 1)]++;
            hist[vgetq_lane_u16(bin_lo, 2)]++;
            hist[vgetq_lane_u16(bin_lo, 3)]++;
            hist[vgetq_lane_u16(bin_lo, 4)]++;
            hist[vgetq_lane_u16(bin_lo, 5)]++;
            hist[vgetq_lane_u16(bin_lo, 6)]++;
            hist[vgetq_lane_u16(bin_lo, 7)]++;
            hist[vgetq_lane_u16(bin_hi, 0)]++;
            hist[vgetq_lane_u16(bin_hi, 1)]++;
            hist[vgetq_lane_u16(bin_hi, 2)]++;
            hist[vgetq_lane_u16(bin_hi, 3)]++;
            hist[vgetq_lane_u16(bin_hi, 4)]++;
            hist[vgetq_lane_u16(bin_hi, 5)]++;
            hist[vgetq_lane_u16(bin_hi, 6)]++;
            hist[vgetq_lane_u16(bin_hi, 7)]++;
        }
        for (; i < n; i++) {
            uint16_t u;
            if (zero_perp) {
                u = rabitq_quantize_est(proj_mu[i] * b_q);
            } else {
                const uint8_t *row = codes + i * bytes_per_vec;
                uint32_t tot = 0;
                for (size_t b = 0; b < bytes_per_vec; b++) {
                    uint8_t byte = row[b];
                    tot += (uint32_t)tbl_lo_arr[b][byte & 0x0Fu] + (uint32_t)tbl_hi_arr[b][byte >> 4];
                }
                if (use_est) {
                    float base_i = has_orth_mu ? (proj_mu[i] * b_q) : 0.0f;
                    float fi = (factors != NULL) ? factors[i] : default_scale;
                    float est = base_i + fi * ((float)tot - bias) * inv_scale;
                    u = rabitq_quantize_est(est);
                } else {
                    uint32_t sh = tot >> store_shift;
                    if (sh < 1u) sh = 1u;
                    if (sh > 16383u) sh = 16383u;
                    u = (uint16_t)sh;
                }
            }
            asym[i] = u;
            hist[u >> 4]++;
        }
        total_match = n;
    } else {
        static const uint8_t bit_weights[16] = {
            1, 2, 4, 8, 16, 32, 64, 128,
            1, 2, 4, 8, 16, 32, 64, 128,
        };
        const uint8x16_t vweights = vld1q_u8(bit_weights);
        const uint16x8_t zero16 = vdupq_n_u16(0);
        const uint8x16_t v0_u8 = vdupq_n_u8(0);
        const uint8x16_t v6_u8 = vdupq_n_u8(6);
        const uint8x16_t v7_u8 = vdupq_n_u8(7);
        const uint8x16_t vcode_u8 = vdupq_n_u8((uint8_t)(filter_mode & 0xFF));
        const int16x8_t v0_s16 = vdupq_n_s16(0);
        const int16x8_t vmin_y = vdupq_n_s16((int16_t)(min_year <= 32767 ? min_year : 32767));
        const int16x8_t vmax_y = vdupq_n_s16((int16_t)(max_year <= 32767 ? max_year : 32767));
        const int impossible_filter = (has_code_filter && (filter_mode < -3 || filter_mode >= 256))
                                   || (has_year_filter && min_year > 32767);

        size_t i = 0;
        if (!impossible_filter) {
            for (; i + 16u <= n; i += 16u) {
                uint8x16_t m = vdupq_n_u8(0xFFu);
                if (has_code_filter) {
                    uint8x16_t c = vld1q_u8(filter_codes + i);
                    if (filter_mode == -2) {
                        m = vorrq_u8(vceqq_u8(c, v0_u8), vceqq_u8(c, v6_u8));
                    } else if (filter_mode == -3) {
                        m = vcltq_u8(c, v7_u8);
                    } else if (filter_mode >= 0) {
                        m = vceqq_u8(c, vcode_u8);
                    }
                }
                if (has_year_filter) {
                    int16x8_t y0 = vld1q_s16(years + i);
                    int16x8_t y1 = vld1q_s16(years + i + 8u);
                    uint16x8_t ym0 = vcgtq_s16(y0, v0_s16);
                    uint16x8_t ym1 = vcgtq_s16(y1, v0_s16);
                    if (min_year > 0) {
                        ym0 = vandq_u16(ym0, vcgeq_s16(y0, vmin_y));
                        ym1 = vandq_u16(ym1, vcgeq_s16(y1, vmin_y));
                    }
                    if (max_year > 0 && max_year <= 32767) {
                        ym0 = vandq_u16(ym0, vcleq_s16(y0, vmax_y));
                        ym1 = vandq_u16(ym1, vcleq_s16(y1, vmax_y));
                    }
                    uint8x16_t ym = vcombine_u8(vmovn_u16(ym0), vmovn_u16(ym1));
                    m = vandq_u8(m, ym);
                }

                uint8x16_t bm = vandq_u8(m, vweights);
                uint32_t mask16 = (uint32_t)vaddv_u8(vget_low_u8(bm))
                                | ((uint32_t)vaddv_u8(vget_high_u8(bm)) << 8);
                if (mask16 == 0u) {
                    vst1q_u16(asym + i, zero16);
                    vst1q_u16(asym + i + 8u, zero16);
                    continue;
                }

                uint16x8_t acc_lo, acc_hi;
                if (zero_perp) {
                    float32x4_t a0 = vld1q_f32(proj_mu + i);
                    float32x4_t a1 = vld1q_f32(proj_mu + i + 4u);
                    float32x4_t a2 = vld1q_f32(proj_mu + i + 8u);
                    float32x4_t a3 = vld1q_f32(proj_mu + i + 12u);
                    acc_lo = rabitq_quantize_vec8_neon(
                        vfmaq_f32(v_two_q, a0, v_bq_q), vfmaq_f32(v_two_q, a1, v_bq_q),
                        v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                    );
                    acc_hi = rabitq_quantize_vec8_neon(
                        vfmaq_f32(v_two_q, a2, v_bq_q), vfmaq_f32(v_two_q, a3, v_bq_q),
                        v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                    );
                } else {
                    const uint8_t *base = codes + i * bytes_per_vec;
                    uint32x4_t tot0, tot1, tot2, tot3;
                    accum_vec16_u32_neon(base, bytes_per_vec, lut_lo, lut_hi, mask_lo, &tot0, &tot1, &tot2, &tot3);

                    if (use_est) {
                        float32x4_t f0 = (factors != NULL) ? vld1q_f32(factors + i) : v_def_f;
                        float32x4_t f1 = (factors != NULL) ? vld1q_f32(factors + i + 4u) : v_def_f;
                        float32x4_t f2 = (factors != NULL) ? vld1q_f32(factors + i + 8u) : v_def_f;
                        float32x4_t f3 = (factors != NULL) ? vld1q_f32(factors + i + 12u) : v_def_f;
                        float32x4_t d0 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot0), v_bias), v_inv_scale_q);
                        float32x4_t d1 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot1), v_bias), v_inv_scale_q);
                        float32x4_t d2 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot2), v_bias), v_inv_scale_q);
                        float32x4_t d3 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot3), v_bias), v_inv_scale_q);
                        float32x4_t b0 = v_two_q, b1 = v_two_q, b2 = v_two_q, b3 = v_two_q;
                        if (has_orth_mu) {
                            b0 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i), v_bq_q);
                            b1 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 4u), v_bq_q);
                            b2 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 8u), v_bq_q);
                            b3 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 12u), v_bq_q);
                        }
                        acc_lo = rabitq_quantize_vec8_neon(
                            vfmaq_f32(b0, f0, d0), vfmaq_f32(b1, f1, d1),
                            v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                        );
                        acc_hi = rabitq_quantize_vec8_neon(
                            vfmaq_f32(b2, f2, d2), vfmaq_f32(b3, f3, d3),
                            v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                        );
                    } else {
                        uint32x4_t s0 = vshlq_u32(tot0, v_neg_shift);
                        uint32x4_t s1 = vshlq_u32(tot1, v_neg_shift);
                        uint32x4_t s2 = vshlq_u32(tot2, v_neg_shift);
                        uint32x4_t s3 = vshlq_u32(tot3, v_neg_shift);
                        acc_lo = vminq_u16(v_maxq_u16, vmaxq_u16(v_one_u16, vcombine_u16(vqmovn_u32(s0), vqmovn_u32(s1))));
                        acc_hi = vminq_u16(v_maxq_u16, vmaxq_u16(v_one_u16, vcombine_u16(vqmovn_u32(s2), vqmovn_u32(s3))));
                    }
                }

                if (mask16 == 0xFFFFu) {
                    vst1q_u16(asym + i, acc_lo);
                    vst1q_u16(asym + i + 8u, acc_hi);
                    uint16x8_t bin_lo = vshrq_n_u16(acc_lo, 4);
                    uint16x8_t bin_hi = vshrq_n_u16(acc_hi, 4);
                    hist[vgetq_lane_u16(bin_lo, 0)]++;
                    hist[vgetq_lane_u16(bin_lo, 1)]++;
                    hist[vgetq_lane_u16(bin_lo, 2)]++;
                    hist[vgetq_lane_u16(bin_lo, 3)]++;
                    hist[vgetq_lane_u16(bin_lo, 4)]++;
                    hist[vgetq_lane_u16(bin_lo, 5)]++;
                    hist[vgetq_lane_u16(bin_lo, 6)]++;
                    hist[vgetq_lane_u16(bin_lo, 7)]++;
                    hist[vgetq_lane_u16(bin_hi, 0)]++;
                    hist[vgetq_lane_u16(bin_hi, 1)]++;
                    hist[vgetq_lane_u16(bin_hi, 2)]++;
                    hist[vgetq_lane_u16(bin_hi, 3)]++;
                    hist[vgetq_lane_u16(bin_hi, 4)]++;
                    hist[vgetq_lane_u16(bin_hi, 5)]++;
                    hist[vgetq_lane_u16(bin_hi, 6)]++;
                    hist[vgetq_lane_u16(bin_hi, 7)]++;
                    total_match += 16u;
                } else {
                    uint16x8_t m_lo = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vget_low_u8(m))));
                    uint16x8_t m_hi = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vget_high_u8(m))));
                    acc_lo = vandq_u16(acc_lo, m_lo);
                    acc_hi = vandq_u16(acc_hi, m_hi);
                    vst1q_u16(asym + i, acc_lo);
                    vst1q_u16(asym + i + 8u, acc_hi);
                    total_match += (size_t)__builtin_popcount(mask16);
                    while (mask16 != 0u) {
                        int r = __builtin_ctz(mask16);
                        hist[asym[i + (size_t)r] >> 4]++;
                        mask16 &= mask16 - 1u;
                    }
                }
            }
        }
        for (; i < n; i++) {
            if (impossible_filter) {
                asym[i] = 0;
                continue;
            }
            if (has_code_filter) {
                uint8_t c = filter_codes[i];
                if (filter_mode < -3 || filter_mode >= 256
                    || (filter_mode == -2 && c != 0 && c != 6)
                    || (filter_mode == -3 && c >= 7)
                    || (filter_mode >= 0 && (int)c != filter_mode)) {
                    asym[i] = 0;
                    continue;
                }
            }
            if (has_year_filter) {
                int16_t y = years[i];
                if (y <= 0 || (min_year > 0 && y < min_year) || (max_year > 0 && y > max_year)) {
                    asym[i] = 0;
                    continue;
                }
            }
            uint16_t u;
            if (zero_perp) {
                u = rabitq_quantize_est(proj_mu[i] * b_q);
            } else {
                const uint8_t *row = codes + i * bytes_per_vec;
                uint32_t tot = 0;
                for (size_t b = 0; b < bytes_per_vec; b++) {
                    uint8_t byte = row[b];
                    tot += (uint32_t)tbl_lo_arr[b][byte & 0x0Fu] + (uint32_t)tbl_hi_arr[b][byte >> 4];
                }
                if (use_est) {
                    float base_i = has_orth_mu ? (proj_mu[i] * b_q) : 0.0f;
                    float fi = (factors != NULL) ? factors[i] : default_scale;
                    float est = base_i + fi * ((float)tot - bias) * inv_scale;
                    u = rabitq_quantize_est(est);
                } else {
                    uint32_t sh = tot >> store_shift;
                    if (sh < 1u) sh = 1u;
                    if (sh > 16383u) sh = 16383u;
                    u = (uint16_t)sh;
                }
            }
            asym[i] = u;
            hist[u >> 4]++;
            total_match++;
        }
    }
#else
    for (size_t i = 0; i < n; i++) {
        if (has_code_filter) {
            uint8_t c = filter_codes[i];
            if (filter_mode < -3 || filter_mode >= 256
                || (filter_mode == -2 && c != 0 && c != 6)
                || (filter_mode == -3 && c >= 7)
                || (filter_mode >= 0 && (int)c != filter_mode)) {
                asym[i] = 0;
                continue;
            }
        }
        if (has_year_filter) {
            int16_t y = years[i];
            if (y <= 0 || (min_year > 0 && y < min_year) || (max_year > 0 && y > max_year)) {
                asym[i] = 0;
                continue;
            }
        }
        uint16_t u;
        if (zero_perp) {
            u = rabitq_quantize_est(proj_mu[i] * b_q);
        } else {
            const uint8_t *row = codes + i * bytes_per_vec;
            uint32_t tot = 0;
            for (size_t b = 0; b < bytes_per_vec; b++) {
                uint8_t byte = row[b];
                tot += (uint32_t)tbl_lo_arr[b][byte & 0x0Fu] + (uint32_t)tbl_hi_arr[b][byte >> 4];
            }
            if (use_est) {
                float base_i = has_orth_mu ? (proj_mu[i] * b_q) : 0.0f;
                float fi = (factors != NULL) ? factors[i] : default_scale;
                float est = base_i + fi * ((float)tot - bias) * inv_scale;
                u = rabitq_quantize_est(est);
            } else {
                uint32_t sh = tot >> store_shift;
                if (sh < 1u) sh = 1u;
                if (sh > 16383u) sh = 16383u;
                u = (uint16_t)sh;
            }
        }
        asym[i] = u;
        hist[u >> 4]++;
        total_match++;
    }
#endif

    if (total_match == 0) {
        if (own_buf) {
            HI_FREE(asym);
#if defined(__wasm__)
            hadamard_wasm_reset(wasm_mark);
#endif
        }
        return 0;
    }

    size_t want_cands = cand_k < total_match ? cand_k : total_match;
    size_t cum = 0;
    int thresh_bin = 0;
    for (int b = 1023; b >= 0; b--) {
        cum += hist[b];
        if (cum >= want_cands) {
            thresh_bin = b;
            break;
        }
    }

    int64_t cands[HI_MAX_CAND_K];
    int64_t ties[HI_MAX_CAND_K];
    size_t got = 0;
    size_t tie_got = 0;
    uint16_t strict_min = (uint16_t)((thresh_bin + 1) << 4);
    uint16_t bin_min = (uint16_t)(thresh_bin << 4);
    int check_nonzero = (has_code_filter || has_year_filter);
    uint16_t eff_min = (check_nonzero && bin_min == 0u) ? 1u : bin_min;

    size_t ci = 0;
#if HADAMARD_NEON
    for (; ci + 16u <= n; ci += 16u) {
        uint16x8_t v0 = vld1q_u16(asym + ci);
        uint16x8_t v1 = vld1q_u16(asym + ci + 8u);
        if (vmaxvq_u16(vmaxq_u16(v0, v1)) < eff_min) {
            continue;
        }
        for (size_t r = 0; r < 16u; r++) {
            uint16_t u = asym[ci + r];
            if (u < eff_min) continue;
            if (u >= strict_min) {
                cands[got++] = (int64_t)(ci + r);
                if (got == want_cands) {
                    ci = n;
                    break;
                }
            } else if (tie_got < want_cands) {
                ties[tie_got++] = (int64_t)(ci + r);
            }
        }
    }
#endif
    for (; ci < n && got < want_cands; ci++) {
        uint16_t u = asym[ci];
        if (u < eff_min) continue;
        if (u >= strict_min) {
            cands[got++] = (int64_t)ci;
        } else if (tie_got < want_cands) {
            ties[tie_got++] = (int64_t)ci;
        }
    }
    if (got < want_cands) {
        size_t need = want_cands - got;
        if (need > tie_got) need = tie_got;
        for (size_t t = 0; t < need; t++) {
            cands[got++] = ties[t];
        }
    }

    if (own_buf) {
        HI_FREE(asym);
#if defined(__wasm__)
        hadamard_wasm_reset(wasm_mark);
#endif
    }

    if (got == 0) {
        return 0;
    }
    if (out_k > got) {
        out_k = got;
    }

    float scores[HI_MAX_CAND_K];
    if (int8_vecs != NULL) {
        for (size_t i = 0; i < got; i++) {
            int64_t row_idx = cands[i];
            scores[i] = cosine_i8_dim(int8_vecs + (size_t)row_idx * dim, q_unit, dim);
        }
    } else {
        for (size_t i = 0; i < got; i++) {
            size_t row_idx = (size_t)cands[i];
            float base_i = has_orth_mu ? (proj_mu[row_idx] * b_q) : 0.0f;
            if (zero_perp) {
                scores[i] = base_i;
            } else {
                const uint8_t *row = codes + row_idx * bytes_per_vec;
                float dot = (bits_per_dim == 1)
                    ? exact_code_dot_1bit(row, q_lut, dim)
                    : exact_code_dot_2bit(row, q_lut, dim);
                float f = (factors != NULL) ? factors[row_idx] : default_scale;
                scores[i] = base_i + f * dot;
            }
        }
    }

    for (size_t i = 0; i < got; i++) {
        if (!HI_ISFINITE(scores[i])) {
            scores[i] = -1e30f;
        }
    }

    for (size_t i = 0; i < out_k; i++) {
        size_t best = i;
        float best_s = scores[i];
        for (size_t j = i + 1u; j < got; j++) {
            if (scores[j] > best_s) {
                best_s = scores[j];
                best = j;
            }
        }
        if (best != i) {
            float ts = scores[i];
            scores[i] = scores[best];
            scores[best] = ts;
            int64_t ti = cands[i];
            cands[i] = cands[best];
            cands[best] = ti;
        }
        out_idx[i] = cands[i];
        out_score[i] = scores[i];
    }
    return out_k;
}

HI_EXPORT size_t search_topk_u64_i8(
    const uint8_t *bits,
    const int8_t *int8_vecs,
    const uint8_t *codes,
    const int16_t *years,
    size_t n,
    const uint8_t *query_bits,
    const float *query_f32,
    int filter_mode,
    int min_year,
    int max_year,
    int use_hadamard,
    size_t cand_k,
    size_t out_k,
    int64_t *out_idx,
    float *out_cos,
    uint16_t *scratch
) {
    (void)query_bits;
    if (int8_vecs == NULL) {
        return 0;
    }
    return rabitq_search_topk(
        bits,
        NULL,
        NULL,
        int8_vecs,
        codes,
        years,
        n,
        256u,
        1,
        query_f32,
        NULL,
        filter_mode,
        min_year,
        max_year,
        use_hadamard,
        cand_k,
        out_k,
        out_idx,
        out_cos,
        scratch
    );
}

#define HI_MAX_RANK 32u
#define HI_Q14_SCALE 16383.0f
#define HI_INV_Q14_SCALE (1.0f / 16383.0f)

static const float HI_LLOYD4_THRESH[15] = {
    -2.459242f, -1.903083f, -1.493072f, -1.148772f, -0.839813f, -0.550699f, -0.272674f,
     0.0f,
     0.272674f,  0.550699f,  0.839813f,  1.148772f,  1.493072f,  1.903083f,  2.459242f,
};

static const float HI_LLOYD4_LEVELS[16] = {
    -2.788768f, -2.129715f, -1.676451f, -1.309694f,
    -0.987851f, -0.691775f, -0.409623f, -0.135725f,
     0.135725f,  0.409623f,  0.691775f,  0.987851f,
     1.309694f,  1.676451f,  2.129715f,  2.788768f,
};

static const float HI_LLOYD4_COARSE[4] = {
    -1.646070f, -0.514689f, 0.514689f, 1.646070f,
};

HI_EXPORT int fastscan_pack_blocks(
    const uint8_t *codes,
    size_t n,
    size_t bytes_per_vec,
    uint8_t *out_packed
) {
    if (codes == NULL || out_packed == NULL || bytes_per_vec == 0u || bytes_per_vec > HI_MAX_BYTES_PER_VEC
        || n > HI_MAX_N) {
        return -1;
    }
    const size_t n_blocks = (n + 15u) / 16u;
    const size_t block_bytes = bytes_per_vec * 16u;
    for (size_t blk = 0; blk < n_blocks; blk++) {
        uint8_t *dst = out_packed + blk * block_bytes;
        const size_t base_row = blk * 16u;
        const size_t valid = (base_row + 16u <= n) ? 16u : (n - base_row);
        if (valid < 16u) {
            memset(dst, 0, block_bytes);
        }
        for (size_t b = 0; b < bytes_per_vec; b++) {
            uint8_t *lane_dst = dst + b * 16u;
            for (size_t l = 0; l < valid; l++) {
                lane_dst[l] = codes[(base_row + l) * bytes_per_vec + b];
            }
        }
    }
    return 0;
}

static inline uint8_t quantize_lloyd4_scalar(float z) {

    uint8_t lo = 0u;
    uint8_t hi = 15u;
    while (lo < hi) {
        uint8_t mid = (uint8_t)((lo + hi) >> 1);
        if (z < HI_LLOYD4_THRESH[mid]) {
            hi = mid;
        } else {
            lo = (uint8_t)(mid + 1u);
        }
    }
    return lo;
}

HI_EXPORT int rabitq_encode_subspace(
    const float *vecs,
    size_t n,
    size_t dim,
    int bits_per_dim,
    const float *basis_u,
    size_t rank,
    int use_hadamard,
    uint8_t *out_codes,
    float *out_factors,
    int16_t *out_subspace_q14
) {
    if (vecs == NULL || basis_u == NULL || out_codes == NULL || out_subspace_q14 == NULL
        || !is_supported_dim(dim) || (bits_per_dim != 1 && bits_per_dim != 2)
        || rank == 0u || rank > HI_MAX_RANK || n > HI_MAX_N || !vec_all_finite_f32(basis_u, rank * dim)) {
        return -1;
    }
    const size_t bytes_per_vec = (bits_per_dim == 1) ? (dim >> 3) : (dim >> 2);
    const float sqrt_d = HI_SQRTF((float)dim);
    float unit[HI_MAX_DIM];
    float res[HI_MAX_DIM];
    float rot[HI_MAX_DIM];

    for (size_t i = 0; i < n; i++) {
        uint8_t *dst = out_codes + i * bytes_per_vec;
        int16_t *dst_q14 = out_subspace_q14 + i * rank;
        memset(dst, 0, bytes_per_vec);

        float norm = normalize_vec_f32(vecs + i * dim, unit, dim);
        if (norm <= 1e-8f) {
            if (out_factors != NULL) out_factors[i] = 0.0f;
            memset(dst_q14, 0, rank * sizeof(int16_t));
            continue;
        }

        memcpy(res, unit, dim * sizeof(float));
        for (size_t k = 0; k < rank; k++) {
            const float *uk = basis_u + k * dim;
            float a = 0.0f;
            for (size_t j = 0; j < dim; j++) {
                a += unit[j] * uk[j];
            }
            float clamped = !HI_ISFINITE(a) ? 0.0f : (a < -1.0f ? -1.0f : (a > 1.0f ? 1.0f : a));
            int q14 = HI_LRINTF(clamped * HI_Q14_SCALE);
            if (q14 < -16383) q14 = -16383;
            if (q14 > 16383) q14 = 16383;
            dst_q14[k] = (int16_t)q14;
            for (size_t j = 0; j < dim; j++) {
                res[j] -= a * uk[j];
            }
        }

        float rho_sq = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            rho_sq += res[j] * res[j];
        }
        float rho = HI_SQRTF(rho_sq);
        if (rho <= 1e-8f) {
            if (out_factors != NULL) out_factors[i] = 0.0f;
            continue;
        }

        const float *src = res;
        if (use_hadamard > 0) {
            hadamard_rotate_ex_f32(res, rot, dim, use_hadamard);
            src = rot;
        }

        if (bits_per_dim == 1) {
            float l1 = 0.0f;
            for (size_t j = 0; j < dim; j++) {
                float v = src[j];
                l1 += HI_FABSF(v);
                if (v > 0.0f) {
                    dst[j >> 3] |= (uint8_t)(1u << (j & 7u));
                }
            }
            if (out_factors != NULL) {
                out_factors[i] = (l1 > 1e-8f) ? (rho_sq / l1) : 0.0f;
            }
        } else {
            float inv_sigma = sqrt_d / rho;
            float dot_cr = 0.0f;
            for (size_t j = 0; j < dim; j++) {
                float v = src[j];
                float z = v * inv_sigma;
                uint8_t code;
                if (z < HI_LLOYD2_THRESH[1]) {
                    code = (z < HI_LLOYD2_THRESH[0]) ? 0u : 1u;
                } else {
                    code = (z < HI_LLOYD2_THRESH[2]) ? 2u : 3u;
                }
                dst[j >> 2] |= (uint8_t)(code << ((j & 3u) * 2u));
                dot_cr += HI_LLOYD2_LEVELS[code] * v;
            }
            if (out_factors != NULL) {
                out_factors[i] = (HI_FABSF(dot_cr) > 1e-8f) ? (rho_sq / dot_cr) : 0.0f;
            }
        }
    }
    return 0;
}

HI_EXPORT int rabitq_encode_4bit_split(
    const float *vecs,
    size_t n,
    size_t dim,
    const float *centroid,
    const float *basis_u,
    size_t rank,
    int use_hadamard,
    uint8_t *out_hi2,
    uint8_t *out_lo2,
    float *out_f_coarse,
    float *out_f_fine,
    float *out_proj_mu,
    int16_t *out_subspace_q14
) {
    if (vecs == NULL || out_hi2 == NULL || out_lo2 == NULL || !is_supported_dim(dim)
        || rank > HI_MAX_RANK || n > HI_MAX_N) {
        return -1;
    }
    const size_t bytes_per_vec = dim >> 2;
    const float sqrt_d = HI_SQRTF((float)dim);
    const int use_subspace = (basis_u != NULL && rank > 0u);
    if (use_subspace && !vec_all_finite_f32(basis_u, rank * dim)) {
        return -1;
    }
    float mu_hat[HI_MAX_DIM];
    int has_mu = 0;
    if (!use_subspace && centroid != NULL) {
        float mu_norm = normalize_vec_f32(centroid, mu_hat, dim);
        has_mu = (mu_norm > 1e-8f);
    }

    float unit[HI_MAX_DIM];
    float res[HI_MAX_DIM];
    float rot[HI_MAX_DIM];

    for (size_t i = 0; i < n; i++) {
        uint8_t *dst_hi = out_hi2 + i * bytes_per_vec;
        uint8_t *dst_lo = out_lo2 + i * bytes_per_vec;
        memset(dst_hi, 0, bytes_per_vec);
        memset(dst_lo, 0, bytes_per_vec);

        float norm = normalize_vec_f32(vecs + i * dim, unit, dim);
        if (norm <= 1e-8f) {
            if (out_f_coarse != NULL) out_f_coarse[i] = 0.0f;
            if (out_f_fine != NULL) out_f_fine[i] = 0.0f;
            if (out_proj_mu != NULL) out_proj_mu[i] = 0.0f;
            if (use_subspace && out_subspace_q14 != NULL) {
                memset(out_subspace_q14 + i * rank, 0, rank * sizeof(int16_t));
            }
            continue;
        }

        memcpy(res, unit, dim * sizeof(float));
        if (use_subspace) {
            if (out_proj_mu != NULL) out_proj_mu[i] = 0.0f;
            int16_t *dst_q14 = (out_subspace_q14 != NULL) ? (out_subspace_q14 + i * rank) : NULL;
            for (size_t k = 0; k < rank; k++) {
                const float *uk = basis_u + k * dim;
                float a = 0.0f;
                for (size_t j = 0; j < dim; j++) a += unit[j] * uk[j];
                if (dst_q14 != NULL) {
                    float clamped = !HI_ISFINITE(a) ? 0.0f : (a < -1.0f ? -1.0f : (a > 1.0f ? 1.0f : a));
                    int q14 = HI_LRINTF(clamped * HI_Q14_SCALE);
                    if (q14 < -16383) q14 = -16383;
                    if (q14 > 16383) q14 = 16383;
                    dst_q14[k] = (int16_t)q14;
                }
                for (size_t j = 0; j < dim; j++) res[j] -= a * uk[j];
            }
        } else if (has_mu) {
            float a_i = 0.0f;
            for (size_t j = 0; j < dim; j++) a_i += unit[j] * mu_hat[j];
            if (out_proj_mu != NULL) out_proj_mu[i] = a_i;
            for (size_t j = 0; j < dim; j++) res[j] -= a_i * mu_hat[j];
        } else if (out_proj_mu != NULL) {
            out_proj_mu[i] = 0.0f;
        }

        float rho_sq = 0.0f;
        for (size_t j = 0; j < dim; j++) rho_sq += res[j] * res[j];
        float rho = HI_SQRTF(rho_sq);
        if (rho <= 1e-8f) {
            if (out_f_coarse != NULL) out_f_coarse[i] = 0.0f;
            if (out_f_fine != NULL) out_f_fine[i] = 0.0f;
            continue;
        }

        const float *src = res;
        if (use_hadamard > 0) {
            hadamard_rotate_ex_f32(res, rot, dim, use_hadamard);
            src = rot;
        }

        float inv_sigma = sqrt_d / rho;
        float dot_coarse = 0.0f;
        float dot_fine = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            float v = src[j];
            uint8_t q4 = quantize_lloyd4_scalar(v * inv_sigma);
            uint8_t hi2 = (uint8_t)(q4 >> 2);
            uint8_t lo2 = (uint8_t)(q4 & 3u);
            unsigned shift = (unsigned)((j & 3u) * 2u);
            dst_hi[j >> 2] |= (uint8_t)(hi2 << shift);
            dst_lo[j >> 2] |= (uint8_t)(lo2 << shift);
            dot_coarse += HI_LLOYD4_COARSE[hi2] * v;
            dot_fine += HI_LLOYD4_LEVELS[q4] * v;
        }
        if (out_f_coarse != NULL) {
            out_f_coarse[i] = (HI_FABSF(dot_coarse) > 1e-8f) ? (rho_sq / dot_coarse) : 0.0f;
        }
        if (out_f_fine != NULL) {
            out_f_fine[i] = (HI_FABSF(dot_fine) > 1e-8f) ? (rho_sq / dot_fine) : 0.0f;
        }
    }
    return 0;
}

static void build_lut_tables_levels(
    const float *q_lut,
    size_t dim,
    int bits_per_dim,
    const float *levels2,
    float *out_scale,
    uint8_t tbl_lo_arr[HI_MAX_BYTES_PER_VEC][16],
    uint8_t tbl_hi_arr[HI_MAX_BYTES_PER_VEC][16]
) {
    if (!vec_all_finite_f32(q_lut, dim)) {
        *out_scale = 0.0f;
        return;
    }
    if (bits_per_dim == 1) {
        build_lut_tables(q_lut, dim, 1, out_scale, tbl_lo_arr, tbl_hi_arr);
        return;
    }
    const size_t nbytes = dim >> 2;
    const float max_lvl = HI_FABSF(levels2[3]);
    float max_nib = 0.0f;
    for (size_t t = 0; t < (dim >> 1); t++) {
        float nl1 = max_lvl * (HI_FABSF(q_lut[t * 2u + 0u]) + HI_FABSF(q_lut[t * 2u + 1u]));
        if (nl1 > max_nib) max_nib = nl1;
    }
    if (!(max_nib >= 1e-8f) || !HI_ISFINITE(max_nib)) {
        *out_scale = 0.0f;
        return;
    }
    float scale = 120.0f / max_nib;
    *out_scale = scale;
    for (size_t b = 0; b < nbytes; b++) {
        float q0 = q_lut[b * 4u + 0u] * scale;
        float q1 = q_lut[b * 4u + 1u] * scale;
        float q2 = q_lut[b * 4u + 2u] * scale;
        float q3 = q_lut[b * 4u + 3u] * scale;
        for (int c1 = 0; c1 < 4; c1++) {
            float l1 = levels2[c1];
            for (int c0 = 0; c0 < 4; c0++) {
                float l0 = levels2[c0];
                int m = c0 | (c1 << 2);
                int vlo = 128 + HI_LRINTF(q0 * l0 + q1 * l1);
                int vhi = 128 + HI_LRINTF(q2 * l0 + q3 * l1);
                if (vlo < 1) vlo = 1;
                if (vlo > 255) vlo = 255;
                if (vhi < 1) vhi = 1;
                if (vhi > 255) vhi = 255;
                tbl_lo_arr[b][m] = (uint8_t)vlo;
                tbl_hi_arr[b][m] = (uint8_t)vhi;
            }
        }
    }
}

#if HADAMARD_NEON

static inline void accum_packed16_u32_neon(
    const uint8_t *blk_ptr,
    size_t bytes_per_vec,
    const uint8x16_t *lut_lo,
    const uint8x16_t *lut_hi,
    uint8x16_t mask_lo,
    uint32x4_t *tot0,
    uint32x4_t *tot1,
    uint32x4_t *tot2,
    uint32x4_t *tot3
) {
    uint32x4_t t0 = vdupq_n_u32(0);
    uint32x4_t t1 = vdupq_n_u32(0);
    uint32x4_t t2 = vdupq_n_u32(0);
    uint32x4_t t3 = vdupq_n_u32(0);

    for (size_t off = 0; off < bytes_per_vec; off += 16u) {
        uint16x8_t clo0 = vdupq_n_u16(0);
        uint16x8_t chi0 = vdupq_n_u16(0);
        uint16x8_t clo1 = vdupq_n_u16(0);
        uint16x8_t chi1 = vdupq_n_u16(0);
        const uint8_t *p = blk_ptr + off * 16u;
        for (size_t b = 0; b < 16u; b += 2u) {
            uint8x16_t c0 = vld1q_u8(p + b * 16u);
            uint8x16_t c1 = vld1q_u8(p + (b + 1u) * 16u);
            uint8x16_t lo0 = vqtbl1q_u8(lut_lo[off + b], vandq_u8(c0, mask_lo));
            uint8x16_t hi0 = vqtbl1q_u8(lut_hi[off + b], vshrq_n_u8(c0, 4));
            uint8x16_t lo1 = vqtbl1q_u8(lut_lo[off + b + 1u], vandq_u8(c1, mask_lo));
            uint8x16_t hi1 = vqtbl1q_u8(lut_hi[off + b + 1u], vshrq_n_u8(c1, 4));
            clo0 = vaddq_u16(clo0, vaddl_u8(vget_low_u8(lo0), vget_low_u8(hi0)));
            chi0 = vaddq_u16(chi0, vaddl_high_u8(lo0, hi0));
            clo1 = vaddq_u16(clo1, vaddl_u8(vget_low_u8(lo1), vget_low_u8(hi1)));
            chi1 = vaddq_u16(chi1, vaddl_high_u8(lo1, hi1));
        }
        uint16x8_t clo = vaddq_u16(clo0, clo1);
        uint16x8_t chi = vaddq_u16(chi0, chi1);
        t0 = vaddw_u16(t0, vget_low_u16(clo));
        t1 = vaddw_u16(t1, vget_high_u16(clo));
        t2 = vaddw_u16(t2, vget_low_u16(chi));
        t3 = vaddw_u16(t3, vget_high_u16(chi));
    }
    *tot0 = t0;
    *tot1 = t1;
    *tot2 = t2;
    *tot3 = t3;
}
#endif

#if HADAMARD_WASM_SIMD
static inline v128_t rabitq_quantize_vec8_wasm(
    v128_t x0,
    v128_t x1,
    v128_t v_one_f,
    v128_t v_maxq_f,
    v128_t v_inf,
    v128_t v_one_u32
) {
    v128_t fin0 = wasm_v128_and(wasm_f32x4_eq(x0, x0), wasm_f32x4_lt(wasm_f32x4_abs(x0), v_inf));
    v128_t fin1 = wasm_v128_and(wasm_f32x4_eq(x1, x1), wasm_f32x4_lt(wasm_f32x4_abs(x1), v_inf));
    v128_t c0 = wasm_f32x4_pmin(v_maxq_f, wasm_f32x4_pmax(v_one_f, x0));
    v128_t c1 = wasm_f32x4_pmin(v_maxq_f, wasm_f32x4_pmax(v_one_f, x1));
    v128_t u0 = wasm_v128_bitselect(wasm_u32x4_trunc_sat_f32x4(wasm_f32x4_nearest(c0)), v_one_u32, fin0);
    v128_t u1 = wasm_v128_bitselect(wasm_u32x4_trunc_sat_f32x4(wasm_f32x4_nearest(c1)), v_one_u32, fin1);
    return wasm_u16x8_narrow_i32x4(u0, u1);
}

static inline void accum_packed16_u32_wasm(
    const uint8_t *blk_ptr,
    size_t bytes_per_vec,
    const v128_t *lut_lo,
    const v128_t *lut_hi,
    v128_t mask_lo,
    v128_t *tot0,
    v128_t *tot1,
    v128_t *tot2,
    v128_t *tot3
) {
    v128_t t0 = wasm_i32x4_splat(0);
    v128_t t1 = wasm_i32x4_splat(0);
    v128_t t2 = wasm_i32x4_splat(0);
    v128_t t3 = wasm_i32x4_splat(0);
    for (size_t off = 0; off < bytes_per_vec; off += 16u) {
        v128_t clo = wasm_i16x8_splat(0);
        v128_t chi = wasm_i16x8_splat(0);
        const uint8_t *p = blk_ptr + off * 16u;
        for (size_t b = 0; b < 16u; b++) {
            v128_t c = wasm_v128_load(p + b * 16u);
            v128_t lo = wasm_i8x16_swizzle(lut_lo[off + b], wasm_v128_and(c, mask_lo));
            v128_t hi = wasm_i8x16_swizzle(lut_hi[off + b], wasm_u8x16_shr(c, 4));
            clo = wasm_i16x8_add(clo, wasm_i16x8_add(wasm_u16x8_extend_low_u8x16(lo), wasm_u16x8_extend_low_u8x16(hi)));
            chi = wasm_i16x8_add(chi, wasm_i16x8_add(wasm_u16x8_extend_high_u8x16(lo), wasm_u16x8_extend_high_u8x16(hi)));
        }
        t0 = wasm_i32x4_add(t0, wasm_u32x4_extend_low_u16x8(clo));
        t1 = wasm_i32x4_add(t1, wasm_u32x4_extend_high_u16x8(clo));
        t2 = wasm_i32x4_add(t2, wasm_u32x4_extend_low_u16x8(chi));
        t3 = wasm_i32x4_add(t3, wasm_u32x4_extend_high_u16x8(chi));
    }
    *tot0 = t0;
    *tot1 = t1;
    *tot2 = t2;
    *tot3 = t3;
}
#endif

#if HADAMARD_X86_SSSE3
static inline __m128i rabitq_quantize_vec8_ssse3(
    __m128 x0,
    __m128 x1,
    __m128 v_one_f,
    __m128 v_maxq_f,
    __m128 v_abs_mask,
    __m128 v_inf,
    __m128i v_one_i32
) {
    __m128 fin0 = _mm_and_ps(_mm_cmpeq_ps(x0, x0), _mm_cmplt_ps(_mm_and_ps(x0, v_abs_mask), v_inf));
    __m128 fin1 = _mm_and_ps(_mm_cmpeq_ps(x1, x1), _mm_cmplt_ps(_mm_and_ps(x1, v_abs_mask), v_inf));
    __m128 c0 = _mm_min_ps(v_maxq_f, _mm_max_ps(v_one_f, x0));
    __m128 c1 = _mm_min_ps(v_maxq_f, _mm_max_ps(v_one_f, x1));
    __m128i i0 = _mm_cvtps_epi32(c0);
    __m128i i1 = _mm_cvtps_epi32(c1);
    __m128i m0 = _mm_castps_si128(fin0);
    __m128i m1 = _mm_castps_si128(fin1);
    __m128i u0 = _mm_or_si128(_mm_and_si128(m0, i0), _mm_andnot_si128(m0, v_one_i32));
    __m128i u1 = _mm_or_si128(_mm_and_si128(m1, i1), _mm_andnot_si128(m1, v_one_i32));
    return _mm_packs_epi32(u0, u1);
}

static inline void accum_packed16_u32_ssse3(
    const uint8_t *blk_ptr,
    size_t bytes_per_vec,
    const __m128i *lut_lo,
    const __m128i *lut_hi,
    __m128i mask_lo,
    __m128i *tot0,
    __m128i *tot1,
    __m128i *tot2,
    __m128i *tot3
) {
    const __m128i z = _mm_setzero_si128();
    __m128i t0 = z;
    __m128i t1 = z;
    __m128i t2 = z;
    __m128i t3 = z;
    for (size_t off = 0; off < bytes_per_vec; off += 16u) {
        __m128i clo = z;
        __m128i chi = z;
        const uint8_t *p = blk_ptr + off * 16u;
        for (size_t b = 0; b < 16u; b++) {
            __m128i c = _mm_loadu_si128((const __m128i *)(p + b * 16u));
            __m128i lo_idx = _mm_and_si128(c, mask_lo);
            __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(c, 4), mask_lo);
            __m128i lo = _mm_shuffle_epi8(lut_lo[off + b], lo_idx);
            __m128i hi = _mm_shuffle_epi8(lut_hi[off + b], hi_idx);
            clo = _mm_add_epi16(clo, _mm_add_epi16(_mm_unpacklo_epi8(lo, z), _mm_unpacklo_epi8(hi, z)));
            chi = _mm_add_epi16(chi, _mm_add_epi16(_mm_unpackhi_epi8(lo, z), _mm_unpackhi_epi8(hi, z)));
        }
        t0 = _mm_add_epi32(t0, _mm_unpacklo_epi16(clo, z));
        t1 = _mm_add_epi32(t1, _mm_unpackhi_epi16(clo, z));
        t2 = _mm_add_epi32(t2, _mm_unpacklo_epi16(chi, z));
        t3 = _mm_add_epi32(t3, _mm_unpackhi_epi16(chi, z));
    }
    *tot0 = t0;
    *tot1 = t1;
    *tot2 = t2;
    *tot3 = t3;
}
#endif

static inline float subspace_dot_q14(const int16_t *row_q14, const float *bq_scaled, size_t rank) {
#if HADAMARD_NEON
    if (rank == 8u) {
        int16x8_t a = vld1q_s16(row_q14);
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(a)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(a)));
        float32x4_t acc = vfmaq_f32(vmulq_f32(f0, vld1q_f32(bq_scaled)), f1, vld1q_f32(bq_scaled + 4u));
        return vaddvq_f32(acc);
    }
#endif
    float sum = 0.0f;
    for (size_t k = 0; k < rank; k++) {
        sum += (float)row_q14[k] * bq_scaled[k];
    }
    return sum;
}

static inline float exact_packed_dot_1bit(
    const uint8_t *packed_codes,
    size_t local_idx,
    const float *q_rot,
    size_t dim
) {
    const size_t nbytes = dim >> 3;
    const uint8_t *blk = packed_codes + (local_idx >> 4) * (nbytes * 16u);
    const size_t lane = local_idx & 15u;
    float dot = 0.0f;
    for (size_t b = 0; b < nbytes; b++) {
        uint8_t byte = blk[b * 16u + lane];
        const float *qp = q_rot + (b << 3);
        dot += (byte & 0x01u) ? qp[0] : -qp[0];
        dot += (byte & 0x02u) ? qp[1] : -qp[1];
        dot += (byte & 0x04u) ? qp[2] : -qp[2];
        dot += (byte & 0x08u) ? qp[3] : -qp[3];
        dot += (byte & 0x10u) ? qp[4] : -qp[4];
        dot += (byte & 0x20u) ? qp[5] : -qp[5];
        dot += (byte & 0x40u) ? qp[6] : -qp[6];
        dot += (byte & 0x80u) ? qp[7] : -qp[7];
    }
    return dot;
}

static inline float exact_packed_dot_2bit(
    const uint8_t *packed_codes,
    size_t local_idx,
    const float *q_rot,
    size_t dim,
    const float *levels2
) {
    const size_t nbytes = dim >> 2;
    const uint8_t *blk = packed_codes + (local_idx >> 4) * (nbytes * 16u);
    const size_t lane = local_idx & 15u;
    float dot = 0.0f;
    for (size_t b = 0; b < nbytes; b++) {
        uint8_t byte = blk[b * 16u + lane];
        const float *qp = q_rot + (b << 2);
        dot += levels2[(byte >> 0) & 3u] * qp[0];
        dot += levels2[(byte >> 2) & 3u] * qp[1];
        dot += levels2[(byte >> 4) & 3u] * qp[2];
        dot += levels2[(byte >> 6) & 3u] * qp[3];
    }
    return dot;
}

static inline float exact_packed_dot_4bit_split(
    const uint8_t *packed_hi2,
    size_t local_idx,
    const uint8_t *lo2_row,
    const float *q_rot,
    size_t dim
) {
    const size_t nbytes = dim >> 2;
    const uint8_t *blk = packed_hi2 + (local_idx >> 4) * (nbytes * 16u);
    const size_t lane = local_idx & 15u;
    float dot = 0.0f;
    for (size_t b = 0; b < nbytes; b++) {
        uint8_t h = blk[b * 16u + lane];
        uint8_t l = lo2_row[b];
        const float *qp = q_rot + (b << 2);
        dot += HI_LLOYD4_LEVELS[(((h >> 0) & 3u) << 2) | ((l >> 0) & 3u)] * qp[0];
        dot += HI_LLOYD4_LEVELS[(((h >> 2) & 3u) << 2) | ((l >> 2) & 3u)] * qp[1];
        dot += HI_LLOYD4_LEVELS[(((h >> 4) & 3u) << 2) | ((l >> 4) & 3u)] * qp[2];
        dot += HI_LLOYD4_LEVELS[(((h >> 6) & 3u) << 2) | ((l >> 6) & 3u)] * qp[3];
    }
    return dot;
}

static inline uint16_t packed_block_filter_mask16(
    size_t i,
    const uint8_t *filter_codes,
    int filter_mode,
    const int16_t *years,
    int min_year,
    int max_year,
    const uint8_t *allow_bitmap,
    const uint32_t *type_bits,
    uint32_t type_mask,
    const int32_t *dates,
    int32_t min_date,
    int32_t max_date
) {
    uint16_t mask = 0xFFFFu;
    if (allow_bitmap != NULL) {
        size_t boff = i >> 3;
        mask &= (uint16_t)((uint16_t)allow_bitmap[boff] | ((uint16_t)allow_bitmap[boff + 1u] << 8));
        if (mask == 0u) return 0u;
    }
    if (filter_codes != NULL && filter_mode != -1) {
        if (filter_mode < -3 || filter_mode >= 256) return 0u;
        for (size_t l = 0; l < 16u; l++) {
            if ((mask & (uint16_t)(1u << l)) == 0u) continue;
            uint8_t c = filter_codes[i + l];
            if ((filter_mode == -2 && c != 0 && c != 6)
                || (filter_mode == -3 && c >= 7)
                || (filter_mode >= 0 && (int)c != filter_mode)) {
                mask &= (uint16_t)~(1u << l);
            }
        }
        if (mask == 0u) return 0u;
    }
    if (years != NULL && (min_year > 0 || max_year > 0)) {
        for (size_t l = 0; l < 16u; l++) {
            if ((mask & (uint16_t)(1u << l)) == 0u) continue;
            int16_t y = years[i + l];
            if (y <= 0 || (min_year > 0 && y < min_year) || (max_year > 0 && y > max_year)) {
                mask &= (uint16_t)~(1u << l);
            }
        }
        if (mask == 0u) return 0u;
    }
    if (type_bits != NULL && type_mask != 0u) {
        for (size_t l = 0; l < 16u; l++) {
            if ((mask & (uint16_t)(1u << l)) == 0u) continue;
            if ((type_bits[i + l] & type_mask) == 0u) {
                mask &= (uint16_t)~(1u << l);
            }
        }
        if (mask == 0u) return 0u;
    }
    if (dates != NULL && (min_date != 0 || max_date != 0)) {
        for (size_t l = 0; l < 16u; l++) {
            if ((mask & (uint16_t)(1u << l)) == 0u) continue;
            int32_t d = dates[i + l];
            if (d == 0 || (min_date != 0 && d < min_date) || (max_date != 0 && d > max_date)) {
                mask &= (uint16_t)~(1u << l);
            }
        }
    }
    return mask;
}

static inline int packed_row_passes_filters(
    size_t i,
    const uint8_t *filter_codes,
    int filter_mode,
    const int16_t *years,
    int min_year,
    int max_year,
    const uint8_t *allow_bitmap,
    const uint32_t *type_bits,
    uint32_t type_mask,
    const int32_t *dates,
    int32_t min_date,
    int32_t max_date
) {
    if (allow_bitmap != NULL) {
        if (((allow_bitmap[i >> 3] >> (i & 7u)) & 1u) == 0u) return 0;
    }
    if (filter_codes != NULL && filter_mode != -1) {
        if (filter_mode < -3 || filter_mode >= 256) return 0;
        uint8_t c = filter_codes[i];
        if ((filter_mode == -2 && c != 0 && c != 6)
            || (filter_mode == -3 && c >= 7)
            || (filter_mode >= 0 && (int)c != filter_mode)) {
            return 0;
        }
    }
    if (years != NULL && (min_year > 0 || max_year > 0)) {
        int16_t y = years[i];
        if (y <= 0 || (min_year > 0 && y < min_year) || (max_year > 0 && y > max_year)) return 0;
    }
    if (type_bits != NULL && type_mask != 0u) {
        if ((type_bits[i] & type_mask) == 0u) return 0;
    }
    if (dates != NULL && (min_date != 0 || max_date != 0)) {
        int32_t d = dates[i];
        if (d == 0 || (min_date != 0 && d < min_date) || (max_date != 0 && d > max_date)) return 0;
    }
    return 1;
}

static size_t rabitq_search_packed_core(
    const uint8_t *packed_codes,
    const float *factors,
    const float *proj_mu,
    const int16_t *subspace_q14,
    const uint8_t *lo2_codes,
    const float *f_fine,
    const int8_t *int8_vecs,
    const uint8_t *filter_codes,
    const int16_t *years,
    const uint8_t *allow_bitmap,
    const uint32_t *type_bits,
    const int32_t *dates,
    size_t n,
    size_t dim,
    int bits_per_dim,
    const float *query_f32,
    const float *centroid,
    const float *basis_u,
    size_t rank,
    int filter_mode,
    int min_year,
    int max_year,
    uint32_t type_mask,
    int32_t min_date,
    int32_t max_date,
    int use_hadamard,
    size_t cand_k,
    size_t out_k,
    int64_t *out_idx,
    float *out_score,
    uint16_t *scratch
) {
    if (n == 0 || cand_k == 0 || out_k == 0 || packed_codes == NULL || query_f32 == NULL
        || out_idx == NULL || out_score == NULL || !is_supported_dim(dim)
        || (bits_per_dim != 1 && bits_per_dim != 2 && bits_per_dim != 4)
        || rank > HI_MAX_RANK || n > HI_MAX_N) {
        return 0;
    }
    if (cand_k > HI_MAX_CAND_K) cand_k = HI_MAX_CAND_K;
    if (out_k > cand_k) out_k = cand_k;

    float q_unit[HI_MAX_DIM];
    if (normalize_vec_f32(query_f32, q_unit, dim) <= 1e-8f) {
        return 0;
    }

    const int use_subspace = (basis_u != NULL && subspace_q14 != NULL && rank > 0u);
    int has_orth_mu = 0;
    float b_q = 0.0f;
    float bq_sub[HI_MAX_RANK];
#if HADAMARD_SIMD_PACKED
    float bq_sub_q[HI_MAX_RANK];
#endif
    float q_perp[HI_MAX_DIM];
    const float *q_for_rot = q_unit;

    if (use_subspace) {
        if (!vec_all_finite_f32(basis_u, rank * dim)) {
            return 0;
        }
        memcpy(q_perp, q_unit, dim * sizeof(float));
        for (size_t k = 0; k < rank; k++) {
            const float *uk = basis_u + k * dim;
            float bk = 0.0f;
            for (size_t j = 0; j < dim; j++) bk += q_unit[j] * uk[j];
            bq_sub[k] = bk * HI_INV_Q14_SCALE;
#if HADAMARD_SIMD_PACKED
            bq_sub_q[k] = bk * HI_INV_Q14_SCALE * 4096.0f;
#endif
            for (size_t j = 0; j < dim; j++) q_perp[j] -= bk * uk[j];
        }
        q_for_rot = q_perp;
    } else if (centroid != NULL && proj_mu != NULL) {
        float mu_hat[HI_MAX_DIM];
        if (normalize_vec_f32(centroid, mu_hat, dim) > 1e-8f) {
            has_orth_mu = 1;
            for (size_t j = 0; j < dim; j++) b_q += q_unit[j] * mu_hat[j];
            for (size_t j = 0; j < dim; j++) q_perp[j] = q_unit[j] - b_q * mu_hat[j];
            q_for_rot = q_perp;
        }
    }

    float q_rot_buf[HI_MAX_DIM];
    const float *q_lut = q_for_rot;
    if (use_hadamard > 0) {
        hadamard_rotate_ex_f32(q_for_rot, q_rot_buf, dim, use_hadamard);
        q_lut = q_rot_buf;
    }

    const int stage1_bits = (bits_per_dim == 1) ? 1 : 2;
    const float *levels2 = (bits_per_dim == 4) ? HI_LLOYD4_COARSE : HI_LLOYD2_LEVELS;
    const size_t bytes_per_vec = (stage1_bits == 1) ? (dim >> 3) : (dim >> 2);
    const size_t block_bytes = bytes_per_vec * 16u;
    const size_t n_nibbles = bytes_per_vec * 2u;
    const float bias = (float)(n_nibbles * 128u);
    const float default_scale = (stage1_bits == 1)
        ? (1.25331414f / HI_SQRTF((float)dim))
        : (1.0f / (0.88253f * HI_SQRTF((float)dim)));
    const int use_est = (factors != NULL) || use_subspace || has_orth_mu;

    int store_shift = 0;
    if (n_nibbles > 256u) store_shift = 3;
    else if (n_nibbles > 128u) store_shift = 2;
    else if (n_nibbles > 64u) store_shift = 1;

    uint8_t tbl_lo_arr[HI_MAX_BYTES_PER_VEC][16];
    uint8_t tbl_hi_arr[HI_MAX_BYTES_PER_VEC][16];
    float scale = 0.0f;
    build_lut_tables_levels(q_lut, dim, stage1_bits, levels2, &scale, tbl_lo_arr, tbl_hi_arr);
    const int zero_perp = (scale <= 0.0f);
    if (zero_perp && !has_orth_mu && !use_subspace) {
        return 0;
    }
    const float inv_scale = zero_perp ? 0.0f : (1.0f / scale);

    int own_buf = (scratch == NULL);
#if defined(__wasm__)
    size_t wasm_mark = hi_wasm_heap_ptr;
#endif
    uint16_t *asym = own_buf ? (uint16_t *)HI_MALLOC(n * sizeof(uint16_t)) : scratch;
    if (asym == NULL) {
        return 0;
    }

    uint32_t hist[1024] = {0};
    size_t total_match = 0;
    const int has_any_filter =
        (filter_codes != NULL && filter_mode != -1)
        || (years != NULL && (min_year > 0 || max_year > 0))
        || (allow_bitmap != NULL)
        || (type_bits != NULL && type_mask != 0u)
        || (dates != NULL && (min_date != 0 || max_date != 0));

#if HADAMARD_NEON
    uint8x16_t lut_lo[HI_MAX_BYTES_PER_VEC];
    uint8x16_t lut_hi[HI_MAX_BYTES_PER_VEC];
    if (!zero_perp) {
        for (size_t b = 0; b < bytes_per_vec; b++) {
            lut_lo[b] = vld1q_u8(tbl_lo_arr[b]);
            lut_hi[b] = vld1q_u8(tbl_hi_arr[b]);
        }
    }
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const float32x4_t v_bias = vdupq_n_f32(bias);
    const float32x4_t v_inv_scale_q = vdupq_n_f32(inv_scale * 4096.0f);
    const float32x4_t v_two_q = vdupq_n_f32(2.0f * 4096.0f);
    const float32x4_t v_bq_q = vdupq_n_f32(b_q * 4096.0f);
    const float32x4_t v_one_f = vdupq_n_f32(1.0f);
    const float32x4_t v_def_f = vdupq_n_f32(default_scale);
    const float32x4_t v_maxq_f = vdupq_n_f32(16383.0f);
    const int32x4_t v_neg_shift = vdupq_n_s32(-store_shift);
    const uint16x8_t v_one_u16 = vdupq_n_u16(1u);
    const uint16x8_t v_maxq_u16 = vdupq_n_u16(16383u);

    size_t i = 0;
    const size_t pf_bytes = 2u * block_bytes;
    for (; i + 16u <= n; i += 16u) {
        uint16_t mask16 = 0xFFFFu;
        if (has_any_filter) {
            mask16 = packed_block_filter_mask16(
                i, filter_codes, filter_mode, years, min_year, max_year,
                allow_bitmap, type_bits, type_mask, dates, min_date, max_date
            );
            if (mask16 == 0u) {
                memset(asym + i, 0, 16u * sizeof(uint16_t));
                continue;
            }
        }
        const uint8_t *blk_ptr = packed_codes + (i >> 4) * block_bytes;
        if (i + 48u <= n) {
            __builtin_prefetch(blk_ptr + pf_bytes, 0, 0);
            __builtin_prefetch(blk_ptr + pf_bytes + 128u, 0, 0);
            __builtin_prefetch(blk_ptr + pf_bytes + 256u, 0, 0);
            if (factors != NULL) __builtin_prefetch(factors + i + 32u, 0, 0);
            if (has_orth_mu) __builtin_prefetch(proj_mu + i + 32u, 0, 0);
            if (use_subspace) __builtin_prefetch(subspace_q14 + (i + 32u) * rank, 0, 0);
        }
        uint16x8_t acc_lo, acc_hi;
        float base_q_arr[16];
        if (use_subspace) {
            for (size_t l = 0; l < 16u; l++) {
                base_q_arr[l] = 2.0f * 4096.0f + subspace_dot_q14(subspace_q14 + (i + l) * rank, bq_sub_q, rank);
            }
        }
        if (zero_perp) {
            float32x4_t b0, b1, b2, b3;
            if (use_subspace) {
                b0 = vld1q_f32(base_q_arr);
                b1 = vld1q_f32(base_q_arr + 4u);
                b2 = vld1q_f32(base_q_arr + 8u);
                b3 = vld1q_f32(base_q_arr + 12u);
            } else {
                b0 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i), v_bq_q);
                b1 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 4u), v_bq_q);
                b2 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 8u), v_bq_q);
                b3 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 12u), v_bq_q);
            }
            acc_lo = rabitq_quantize_vec8_neon(b0, b1, v_one_f, v_maxq_f, v_one_u16, v_maxq_u16);
            acc_hi = rabitq_quantize_vec8_neon(b2, b3, v_one_f, v_maxq_f, v_one_u16, v_maxq_u16);
        } else {
            uint32x4_t tot0, tot1, tot2, tot3;
            accum_packed16_u32_neon(blk_ptr, bytes_per_vec, lut_lo, lut_hi, mask_lo, &tot0, &tot1, &tot2, &tot3);
            if (use_est) {
                float32x4_t f0 = (factors != NULL) ? vld1q_f32(factors + i) : v_def_f;
                float32x4_t f1 = (factors != NULL) ? vld1q_f32(factors + i + 4u) : v_def_f;
                float32x4_t f2 = (factors != NULL) ? vld1q_f32(factors + i + 8u) : v_def_f;
                float32x4_t f3 = (factors != NULL) ? vld1q_f32(factors + i + 12u) : v_def_f;
                float32x4_t d0 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot0), v_bias), v_inv_scale_q);
                float32x4_t d1 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot1), v_bias), v_inv_scale_q);
                float32x4_t d2 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot2), v_bias), v_inv_scale_q);
                float32x4_t d3 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot3), v_bias), v_inv_scale_q);
                float32x4_t b0 = v_two_q, b1 = v_two_q, b2 = v_two_q, b3 = v_two_q;
                if (use_subspace) {
                    b0 = vld1q_f32(base_q_arr);
                    b1 = vld1q_f32(base_q_arr + 4u);
                    b2 = vld1q_f32(base_q_arr + 8u);
                    b3 = vld1q_f32(base_q_arr + 12u);
                } else if (has_orth_mu) {
                    b0 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i), v_bq_q);
                    b1 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 4u), v_bq_q);
                    b2 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 8u), v_bq_q);
                    b3 = vfmaq_f32(v_two_q, vld1q_f32(proj_mu + i + 12u), v_bq_q);
                }
                acc_lo = rabitq_quantize_vec8_neon(
                    vfmaq_f32(b0, f0, d0), vfmaq_f32(b1, f1, d1),
                    v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                );
                acc_hi = rabitq_quantize_vec8_neon(
                    vfmaq_f32(b2, f2, d2), vfmaq_f32(b3, f3, d3),
                    v_one_f, v_maxq_f, v_one_u16, v_maxq_u16
                );
            } else {
                uint32x4_t s0 = vshlq_u32(tot0, v_neg_shift);
                uint32x4_t s1 = vshlq_u32(tot1, v_neg_shift);
                uint32x4_t s2 = vshlq_u32(tot2, v_neg_shift);
                uint32x4_t s3 = vshlq_u32(tot3, v_neg_shift);
                acc_lo = vminq_u16(v_maxq_u16, vmaxq_u16(v_one_u16, vcombine_u16(vqmovn_u32(s0), vqmovn_u32(s1))));
                acc_hi = vminq_u16(v_maxq_u16, vmaxq_u16(v_one_u16, vcombine_u16(vqmovn_u32(s2), vqmovn_u32(s3))));
            }
        }
        vst1q_u16(asym + i, acc_lo);
        vst1q_u16(asym + i + 8u, acc_hi);
        if (mask16 == 0xFFFFu) {
            uint16x8_t bin_lo = vshrq_n_u16(acc_lo, 4);
            uint16x8_t bin_hi = vshrq_n_u16(acc_hi, 4);
            hist[vgetq_lane_u16(bin_lo, 0)]++;
            hist[vgetq_lane_u16(bin_lo, 1)]++;
            hist[vgetq_lane_u16(bin_lo, 2)]++;
            hist[vgetq_lane_u16(bin_lo, 3)]++;
            hist[vgetq_lane_u16(bin_lo, 4)]++;
            hist[vgetq_lane_u16(bin_lo, 5)]++;
            hist[vgetq_lane_u16(bin_lo, 6)]++;
            hist[vgetq_lane_u16(bin_lo, 7)]++;
            hist[vgetq_lane_u16(bin_hi, 0)]++;
            hist[vgetq_lane_u16(bin_hi, 1)]++;
            hist[vgetq_lane_u16(bin_hi, 2)]++;
            hist[vgetq_lane_u16(bin_hi, 3)]++;
            hist[vgetq_lane_u16(bin_hi, 4)]++;
            hist[vgetq_lane_u16(bin_hi, 5)]++;
            hist[vgetq_lane_u16(bin_hi, 6)]++;
            hist[vgetq_lane_u16(bin_hi, 7)]++;
            total_match += 16u;
        } else {
            for (size_t l = 0; l < 16u; l++) {
                if ((mask16 & (uint16_t)(1u << l)) != 0u) {
                    hist[asym[i + l] >> 4]++;
                    total_match++;
                } else {
                    asym[i + l] = 0u;
                }
            }
        }
    }
#elif HADAMARD_WASM_SIMD
    v128_t lut_lo[HI_MAX_BYTES_PER_VEC];
    v128_t lut_hi[HI_MAX_BYTES_PER_VEC];
    if (!zero_perp) {
        for (size_t b = 0; b < bytes_per_vec; b++) {
            lut_lo[b] = wasm_v128_load(tbl_lo_arr[b]);
            lut_hi[b] = wasm_v128_load(tbl_hi_arr[b]);
        }
    }
    const v128_t mask_lo = wasm_i8x16_splat(0x0F);
    const v128_t v_bias = wasm_f32x4_splat(bias);
    const v128_t v_inv_scale_q = wasm_f32x4_splat(inv_scale * 4096.0f);
    const v128_t v_two_q = wasm_f32x4_splat(2.0f * 4096.0f);
    const v128_t v_bq_q = wasm_f32x4_splat(b_q * 4096.0f);
    const v128_t v_one_f = wasm_f32x4_splat(1.0f);
    const v128_t v_def_f = wasm_f32x4_splat(default_scale);
    const v128_t v_maxq_f = wasm_f32x4_splat(16383.0f);
    const v128_t v_inf = wasm_f32x4_splat(__builtin_inff());
    const v128_t v_one_u32 = wasm_i32x4_splat(1);
    const v128_t v_one_u16 = wasm_i16x8_splat(1);
    const v128_t v_maxq_u16 = wasm_i16x8_splat(16383);

    size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        uint16_t mask16 = 0xFFFFu;
        if (has_any_filter) {
            mask16 = packed_block_filter_mask16(
                i, filter_codes, filter_mode, years, min_year, max_year,
                allow_bitmap, type_bits, type_mask, dates, min_date, max_date
            );
            if (mask16 == 0u) {
                memset(asym + i, 0, 16u * sizeof(uint16_t));
                continue;
            }
        }
        const uint8_t *blk_ptr = packed_codes + (i >> 4) * block_bytes;
        v128_t acc_lo, acc_hi;
        float base_q_arr[16];
        if (use_subspace) {
            for (size_t l = 0; l < 16u; l++) {
                base_q_arr[l] = 2.0f * 4096.0f + subspace_dot_q14(subspace_q14 + (i + l) * rank, bq_sub_q, rank);
            }
        }
        if (zero_perp) {
            v128_t b0, b1, b2, b3;
            if (use_subspace) {
                b0 = wasm_v128_load(base_q_arr);
                b1 = wasm_v128_load(base_q_arr + 4u);
                b2 = wasm_v128_load(base_q_arr + 8u);
                b3 = wasm_v128_load(base_q_arr + 12u);
            } else {
                b0 = wasm_f32x4_add(v_two_q, wasm_f32x4_mul(wasm_v128_load(proj_mu + i), v_bq_q));
                b1 = wasm_f32x4_add(v_two_q, wasm_f32x4_mul(wasm_v128_load(proj_mu + i + 4u), v_bq_q));
                b2 = wasm_f32x4_add(v_two_q, wasm_f32x4_mul(wasm_v128_load(proj_mu + i + 8u), v_bq_q));
                b3 = wasm_f32x4_add(v_two_q, wasm_f32x4_mul(wasm_v128_load(proj_mu + i + 12u), v_bq_q));
            }
            acc_lo = rabitq_quantize_vec8_wasm(b0, b1, v_one_f, v_maxq_f, v_inf, v_one_u32);
            acc_hi = rabitq_quantize_vec8_wasm(b2, b3, v_one_f, v_maxq_f, v_inf, v_one_u32);
        } else {
            v128_t tot0, tot1, tot2, tot3;
            accum_packed16_u32_wasm(blk_ptr, bytes_per_vec, lut_lo, lut_hi, mask_lo, &tot0, &tot1, &tot2, &tot3);
            if (use_est) {
                v128_t f0 = (factors != NULL) ? wasm_v128_load(factors + i) : v_def_f;
                v128_t f1 = (factors != NULL) ? wasm_v128_load(factors + i + 4u) : v_def_f;
                v128_t f2 = (factors != NULL) ? wasm_v128_load(factors + i + 8u) : v_def_f;
                v128_t f3 = (factors != NULL) ? wasm_v128_load(factors + i + 12u) : v_def_f;
                v128_t d0 = wasm_f32x4_mul(wasm_f32x4_sub(wasm_f32x4_convert_u32x4(tot0), v_bias), v_inv_scale_q);
                v128_t d1 = wasm_f32x4_mul(wasm_f32x4_sub(wasm_f32x4_convert_u32x4(tot1), v_bias), v_inv_scale_q);
                v128_t d2 = wasm_f32x4_mul(wasm_f32x4_sub(wasm_f32x4_convert_u32x4(tot2), v_bias), v_inv_scale_q);
                v128_t d3 = wasm_f32x4_mul(wasm_f32x4_sub(wasm_f32x4_convert_u32x4(tot3), v_bias), v_inv_scale_q);
                v128_t b0 = v_two_q, b1 = v_two_q, b2 = v_two_q, b3 = v_two_q;
                if (use_subspace) {
                    b0 = wasm_v128_load(base_q_arr);
                    b1 = wasm_v128_load(base_q_arr + 4u);
                    b2 = wasm_v128_load(base_q_arr + 8u);
                    b3 = wasm_v128_load(base_q_arr + 12u);
                } else if (has_orth_mu) {
                    b0 = wasm_f32x4_add(v_two_q, wasm_f32x4_mul(wasm_v128_load(proj_mu + i), v_bq_q));
                    b1 = wasm_f32x4_add(v_two_q, wasm_f32x4_mul(wasm_v128_load(proj_mu + i + 4u), v_bq_q));
                    b2 = wasm_f32x4_add(v_two_q, wasm_f32x4_mul(wasm_v128_load(proj_mu + i + 8u), v_bq_q));
                    b3 = wasm_f32x4_add(v_two_q, wasm_f32x4_mul(wasm_v128_load(proj_mu + i + 12u), v_bq_q));
                }
                acc_lo = rabitq_quantize_vec8_wasm(
                    wasm_f32x4_add(b0, wasm_f32x4_mul(f0, d0)),
                    wasm_f32x4_add(b1, wasm_f32x4_mul(f1, d1)),
                    v_one_f, v_maxq_f, v_inf, v_one_u32
                );
                acc_hi = rabitq_quantize_vec8_wasm(
                    wasm_f32x4_add(b2, wasm_f32x4_mul(f2, d2)),
                    wasm_f32x4_add(b3, wasm_f32x4_mul(f3, d3)),
                    v_one_f, v_maxq_f, v_inf, v_one_u32
                );
            } else {
                v128_t s0 = wasm_u32x4_shr(tot0, (uint32_t)store_shift);
                v128_t s1 = wasm_u32x4_shr(tot1, (uint32_t)store_shift);
                v128_t s2 = wasm_u32x4_shr(tot2, (uint32_t)store_shift);
                v128_t s3 = wasm_u32x4_shr(tot3, (uint32_t)store_shift);
                acc_lo = wasm_u16x8_min(v_maxq_u16, wasm_u16x8_max(v_one_u16, wasm_u16x8_narrow_i32x4(s0, s1)));
                acc_hi = wasm_u16x8_min(v_maxq_u16, wasm_u16x8_max(v_one_u16, wasm_u16x8_narrow_i32x4(s2, s3)));
            }
        }
        wasm_v128_store(asym + i, acc_lo);
        wasm_v128_store(asym + i + 8u, acc_hi);
        if (mask16 == 0xFFFFu) {
            for (size_t l = 0; l < 16u; l++) hist[asym[i + l] >> 4]++;
            total_match += 16u;
        } else {
            for (size_t l = 0; l < 16u; l++) {
                if ((mask16 & (uint16_t)(1u << l)) != 0u) {
                    hist[asym[i + l] >> 4]++;
                    total_match++;
                } else {
                    asym[i + l] = 0u;
                }
            }
        }
    }
#elif HADAMARD_X86_SSSE3
    __m128i lut_lo[HI_MAX_BYTES_PER_VEC];
    __m128i lut_hi[HI_MAX_BYTES_PER_VEC];
    if (!zero_perp) {
        for (size_t b = 0; b < bytes_per_vec; b++) {
            lut_lo[b] = _mm_loadu_si128((const __m128i *)tbl_lo_arr[b]);
            lut_hi[b] = _mm_loadu_si128((const __m128i *)tbl_hi_arr[b]);
        }
    }
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128 v_bias = _mm_set1_ps(bias);
    const __m128 v_inv_scale_q = _mm_set1_ps(inv_scale * 4096.0f);
    const __m128 v_two_q = _mm_set1_ps(2.0f * 4096.0f);
    const __m128 v_bq_q = _mm_set1_ps(b_q * 4096.0f);
    const __m128 v_one_f = _mm_set1_ps(1.0f);
    const __m128 v_def_f = _mm_set1_ps(default_scale);
    const __m128 v_maxq_f = _mm_set1_ps(16383.0f);
    const __m128 v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 v_inf = _mm_set1_ps(INFINITY);
    const __m128i v_one_i32 = _mm_set1_epi32(1);
    const __m128i v_one_i16 = _mm_set1_epi16(1);
    const __m128i v_maxq_i16 = _mm_set1_epi16(16383);

    size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        uint16_t mask16 = 0xFFFFu;
        if (has_any_filter) {
            mask16 = packed_block_filter_mask16(
                i, filter_codes, filter_mode, years, min_year, max_year,
                allow_bitmap, type_bits, type_mask, dates, min_date, max_date
            );
            if (mask16 == 0u) {
                memset(asym + i, 0, 16u * sizeof(uint16_t));
                continue;
            }
        }
        const uint8_t *blk_ptr = packed_codes + (i >> 4) * block_bytes;
        __m128i acc_lo, acc_hi;
        float base_q_arr[16];
        if (use_subspace) {
            for (size_t l = 0; l < 16u; l++) {
                base_q_arr[l] = 2.0f * 4096.0f + subspace_dot_q14(subspace_q14 + (i + l) * rank, bq_sub_q, rank);
            }
        }
        if (zero_perp) {
            __m128 b0, b1, b2, b3;
            if (use_subspace) {
                b0 = _mm_loadu_ps(base_q_arr);
                b1 = _mm_loadu_ps(base_q_arr + 4u);
                b2 = _mm_loadu_ps(base_q_arr + 8u);
                b3 = _mm_loadu_ps(base_q_arr + 12u);
            } else {
                b0 = _mm_add_ps(v_two_q, _mm_mul_ps(_mm_loadu_ps(proj_mu + i), v_bq_q));
                b1 = _mm_add_ps(v_two_q, _mm_mul_ps(_mm_loadu_ps(proj_mu + i + 4u), v_bq_q));
                b2 = _mm_add_ps(v_two_q, _mm_mul_ps(_mm_loadu_ps(proj_mu + i + 8u), v_bq_q));
                b3 = _mm_add_ps(v_two_q, _mm_mul_ps(_mm_loadu_ps(proj_mu + i + 12u), v_bq_q));
            }
            acc_lo = rabitq_quantize_vec8_ssse3(b0, b1, v_one_f, v_maxq_f, v_abs_mask, v_inf, v_one_i32);
            acc_hi = rabitq_quantize_vec8_ssse3(b2, b3, v_one_f, v_maxq_f, v_abs_mask, v_inf, v_one_i32);
        } else {
            __m128i tot0, tot1, tot2, tot3;
            accum_packed16_u32_ssse3(blk_ptr, bytes_per_vec, lut_lo, lut_hi, mask_lo, &tot0, &tot1, &tot2, &tot3);
            if (use_est) {
                __m128 f0 = (factors != NULL) ? _mm_loadu_ps(factors + i) : v_def_f;
                __m128 f1 = (factors != NULL) ? _mm_loadu_ps(factors + i + 4u) : v_def_f;
                __m128 f2 = (factors != NULL) ? _mm_loadu_ps(factors + i + 8u) : v_def_f;
                __m128 f3 = (factors != NULL) ? _mm_loadu_ps(factors + i + 12u) : v_def_f;
                __m128 d0 = _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(tot0), v_bias), v_inv_scale_q);
                __m128 d1 = _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(tot1), v_bias), v_inv_scale_q);
                __m128 d2 = _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(tot2), v_bias), v_inv_scale_q);
                __m128 d3 = _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(tot3), v_bias), v_inv_scale_q);
                __m128 b0 = v_two_q, b1 = v_two_q, b2 = v_two_q, b3 = v_two_q;
                if (use_subspace) {
                    b0 = _mm_loadu_ps(base_q_arr);
                    b1 = _mm_loadu_ps(base_q_arr + 4u);
                    b2 = _mm_loadu_ps(base_q_arr + 8u);
                    b3 = _mm_loadu_ps(base_q_arr + 12u);
                } else if (has_orth_mu) {
                    b0 = _mm_add_ps(v_two_q, _mm_mul_ps(_mm_loadu_ps(proj_mu + i), v_bq_q));
                    b1 = _mm_add_ps(v_two_q, _mm_mul_ps(_mm_loadu_ps(proj_mu + i + 4u), v_bq_q));
                    b2 = _mm_add_ps(v_two_q, _mm_mul_ps(_mm_loadu_ps(proj_mu + i + 8u), v_bq_q));
                    b3 = _mm_add_ps(v_two_q, _mm_mul_ps(_mm_loadu_ps(proj_mu + i + 12u), v_bq_q));
                }
                acc_lo = rabitq_quantize_vec8_ssse3(
                    _mm_add_ps(b0, _mm_mul_ps(f0, d0)),
                    _mm_add_ps(b1, _mm_mul_ps(f1, d1)),
                    v_one_f, v_maxq_f, v_abs_mask, v_inf, v_one_i32
                );
                acc_hi = rabitq_quantize_vec8_ssse3(
                    _mm_add_ps(b2, _mm_mul_ps(f2, d2)),
                    _mm_add_ps(b3, _mm_mul_ps(f3, d3)),
                    v_one_f, v_maxq_f, v_abs_mask, v_inf, v_one_i32
                );
            } else {
                __m128i s0 = _mm_srli_epi32(tot0, store_shift);
                __m128i s1 = _mm_srli_epi32(tot1, store_shift);
                __m128i s2 = _mm_srli_epi32(tot2, store_shift);
                __m128i s3 = _mm_srli_epi32(tot3, store_shift);
                acc_lo = _mm_min_epi16(v_maxq_i16, _mm_max_epi16(v_one_i16, _mm_packs_epi32(s0, s1)));
                acc_hi = _mm_min_epi16(v_maxq_i16, _mm_max_epi16(v_one_i16, _mm_packs_epi32(s2, s3)));
            }
        }
        _mm_storeu_si128((__m128i *)(asym + i), acc_lo);
        _mm_storeu_si128((__m128i *)(asym + i + 8u), acc_hi);
        if (mask16 == 0xFFFFu) {
            for (size_t l = 0; l < 16u; l++) hist[asym[i + l] >> 4]++;
            total_match += 16u;
        } else {
            for (size_t l = 0; l < 16u; l++) {
                if ((mask16 & (uint16_t)(1u << l)) != 0u) {
                    hist[asym[i + l] >> 4]++;
                    total_match++;
                } else {
                    asym[i + l] = 0u;
                }
            }
        }
    }
#else
    size_t i = 0;
#endif
    for (; i < n; i++) {
        if (has_any_filter
            && !packed_row_passes_filters(
                i, filter_codes, filter_mode, years, min_year, max_year,
                allow_bitmap, type_bits, type_mask, dates, min_date, max_date
            )) {
            asym[i] = 0u;
            continue;
        }
        float base_i = use_subspace ? subspace_dot_q14(subspace_q14 + i * rank, bq_sub, rank)
                     : (has_orth_mu ? (proj_mu[i] * b_q) : 0.0f);
        uint16_t u;
        if (zero_perp) {
            u = rabitq_quantize_est(base_i);
        } else {
            const uint8_t *blk = packed_codes + (i >> 4) * block_bytes;
            const size_t lane = i & 15u;
            uint32_t tot = 0;
            for (size_t b = 0; b < bytes_per_vec; b++) {
                uint8_t byte = blk[b * 16u + lane];
                tot += (uint32_t)tbl_lo_arr[b][byte & 0x0Fu] + (uint32_t)tbl_hi_arr[b][byte >> 4];
            }
            if (use_est) {
                u = rabitq_quantize_est(base_i + ((factors != NULL) ? factors[i] : default_scale) * ((float)tot - bias) * inv_scale);
            } else {
                uint32_t sh = tot >> store_shift;
                if (sh < 1u) sh = 1u;
                if (sh > 16383u) sh = 16383u;
                u = (uint16_t)sh;
            }
        }
        asym[i] = u;
        hist[u >> 4]++;
        total_match++;
    }

    if (total_match == 0) {
        if (own_buf) HI_FREE(asym);
#if defined(__wasm__)
        if (own_buf) hadamard_wasm_reset(wasm_mark);
#endif
        return 0;
    }

    size_t want_cands = cand_k < total_match ? cand_k : total_match;
    size_t cum = 0;
    int thresh_bin = 0;
    for (int b = 1023; b >= 0; b--) {
        cum += hist[b];
        if (cum >= want_cands) {
            thresh_bin = b;
            break;
        }
    }

    int64_t cands[HI_MAX_CAND_K];
    int64_t ties[HI_MAX_CAND_K];
    size_t got = 0;
    size_t tie_got = 0;
    uint16_t strict_min = (uint16_t)((thresh_bin + 1) << 4);
    uint16_t bin_min = (uint16_t)(thresh_bin << 4);
    uint16_t eff_min = (has_any_filter && bin_min == 0u) ? 1u : bin_min;

    size_t ci = 0;
#if HADAMARD_NEON
    for (; ci + 16u <= n; ci += 16u) {
        uint16x8_t v0 = vld1q_u16(asym + ci);
        uint16x8_t v1 = vld1q_u16(asym + ci + 8u);
        if (vmaxvq_u16(vmaxq_u16(v0, v1)) < eff_min) continue;
        for (size_t r = 0; r < 16u; r++) {
            uint16_t u = asym[ci + r];
            if (u < eff_min) continue;
            if (u >= strict_min) {
                cands[got++] = (int64_t)(ci + r);
                if (got == want_cands) {
                    ci = n;
                    break;
                }
            } else if (tie_got < want_cands) {
                ties[tie_got++] = (int64_t)(ci + r);
            }
        }
    }
#elif HADAMARD_WASM_SIMD
    const v128_t v_eff_min = wasm_u16x8_splat(eff_min);
    for (; ci + 16u <= n; ci += 16u) {
        v128_t v0 = wasm_v128_load(asym + ci);
        v128_t v1 = wasm_v128_load(asym + ci + 8u);
        v128_t mx = wasm_u16x8_max(v0, v1);
        if (!wasm_v128_any_true(wasm_u16x8_ge(mx, v_eff_min))) continue;
        for (size_t r = 0; r < 16u; r++) {
            uint16_t u = asym[ci + r];
            if (u < eff_min) continue;
            if (u >= strict_min) {
                cands[got++] = (int64_t)(ci + r);
                if (got == want_cands) {
                    ci = n;
                    break;
                }
            } else if (tie_got < want_cands) {
                ties[tie_got++] = (int64_t)(ci + r);
            }
        }
    }
#elif HADAMARD_X86_SSSE3
    const __m128i v_eff_m1 = _mm_set1_epi16((int16_t)(eff_min > 0u ? (eff_min - 1u) : 0u));
    for (; ci + 16u <= n; ci += 16u) {
        __m128i v0 = _mm_loadu_si128((const __m128i *)(asym + ci));
        __m128i v1 = _mm_loadu_si128((const __m128i *)(asym + ci + 8u));
        __m128i mx = _mm_max_epi16(v0, v1);
        if (eff_min > 0u && _mm_movemask_epi8(_mm_cmpgt_epi16(mx, v_eff_m1)) == 0) continue;
        for (size_t r = 0; r < 16u; r++) {
            uint16_t u = asym[ci + r];
            if (u < eff_min) continue;
            if (u >= strict_min) {
                cands[got++] = (int64_t)(ci + r);
                if (got == want_cands) {
                    ci = n;
                    break;
                }
            } else if (tie_got < want_cands) {
                ties[tie_got++] = (int64_t)(ci + r);
            }
        }
    }
#endif
    for (; ci < n && got < want_cands; ci++) {
        uint16_t u = asym[ci];
        if (u < eff_min) continue;
        if (u >= strict_min) {
            cands[got++] = (int64_t)ci;
        } else if (tie_got < want_cands) {
            ties[tie_got++] = (int64_t)ci;
        }
    }
    if (got < want_cands) {
        size_t need = want_cands - got;
        if (need > tie_got) need = tie_got;
        for (size_t t = 0; t < need; t++) cands[got++] = ties[t];
    }

    if (own_buf) HI_FREE(asym);
#if defined(__wasm__)
    if (own_buf) hadamard_wasm_reset(wasm_mark);
#endif
    if (got == 0) return 0;
    if (out_k > got) out_k = got;

    float scores[HI_MAX_CAND_K];
    if (int8_vecs != NULL) {
        for (size_t j = 0; j < got; j++) {
            scores[j] = cosine_i8_dim(int8_vecs + (size_t)cands[j] * dim, q_unit, dim);
        }
    } else if (bits_per_dim == 4 && lo2_codes != NULL && f_fine != NULL) {
        for (size_t j = 0; j < got; j++) {
            size_t row_idx = (size_t)cands[j];
            float base_i = use_subspace ? subspace_dot_q14(subspace_q14 + row_idx * rank, bq_sub, rank)
                         : (has_orth_mu ? (proj_mu[row_idx] * b_q) : 0.0f);
            if (zero_perp) {
                scores[j] = base_i;
            } else {
                float dot = exact_packed_dot_4bit_split(
                    packed_codes, row_idx, lo2_codes + row_idx * bytes_per_vec, q_lut, dim
                );
                scores[j] = base_i + f_fine[row_idx] * dot;
            }
        }
    } else {
        for (size_t j = 0; j < got; j++) {
            size_t row_idx = (size_t)cands[j];
            float base_i = use_subspace ? subspace_dot_q14(subspace_q14 + row_idx * rank, bq_sub, rank)
                         : (has_orth_mu ? (proj_mu[row_idx] * b_q) : 0.0f);
            if (zero_perp) {
                scores[j] = base_i;
            } else {
                float dot = (stage1_bits == 1)
                    ? exact_packed_dot_1bit(packed_codes, row_idx, q_lut, dim)
                    : exact_packed_dot_2bit(packed_codes, row_idx, q_lut, dim, levels2);
                float f = (factors != NULL) ? factors[row_idx] : default_scale;
                scores[j] = base_i + f * dot;
            }
        }
    }

    for (size_t j = 0; j < got; j++) {
        if (!HI_ISFINITE(scores[j])) {
            scores[j] = -1e30f;
        }
    }

    for (size_t j = 0; j < out_k; j++) {
        size_t best = j;
        float best_s = scores[j];
        for (size_t k = j + 1u; k < got; k++) {
            if (scores[k] > best_s) {
                best_s = scores[k];
                best = k;
            }
        }
        if (best != j) {
            float ts = scores[j]; scores[j] = scores[best]; scores[best] = ts;
            int64_t ti = cands[j]; cands[j] = cands[best]; cands[best] = ti;
        }
        out_idx[j] = cands[j];
        out_score[j] = scores[j];
    }
    return out_k;
}

HI_EXPORT size_t rabitq_search_packed_topk(
    const uint8_t *packed_codes,
    const float *factors,
    const float *proj_mu,
    const int16_t *subspace_q14,
    const uint8_t *lo2_codes,
    const float *f_fine,
    const int8_t *int8_vecs,
    const uint8_t *filter_codes,
    const int16_t *years,
    size_t n,
    size_t dim,
    int bits_per_dim,
    const float *query_f32,
    const float *centroid,
    const float *basis_u,
    size_t rank,
    int filter_mode,
    int min_year,
    int max_year,
    int use_hadamard,
    size_t cand_k,
    size_t out_k,
    int64_t *out_idx,
    float *out_score,
    uint16_t *scratch
) {
    return rabitq_search_packed_core(
        packed_codes, factors, proj_mu, subspace_q14, lo2_codes, f_fine, int8_vecs,
        filter_codes, years, NULL, NULL, NULL,
        n, dim, bits_per_dim, query_f32, centroid, basis_u, rank,
        filter_mode, min_year, max_year, 0u, 0, 0,
        use_hadamard, cand_k, out_k, out_idx, out_score, scratch
    );
}

HI_EXPORT size_t rabitq_search_packed_filtered_topk(
    const uint8_t *packed_codes,
    const float *factors,
    const float *proj_mu,
    const int16_t *subspace_q14,
    const uint8_t *lo2_codes,
    const float *f_fine,
    const int8_t *int8_vecs,
    const uint8_t *allow_bitmap,
    const uint32_t *type_bits,
    const int32_t *dates,
    size_t n,
    size_t dim,
    int bits_per_dim,
    const float *query_f32,
    const float *centroid,
    const float *basis_u,
    size_t rank,
    uint32_t type_mask,
    int32_t min_date,
    int32_t max_date,
    int use_hadamard,
    size_t cand_k,
    size_t out_k,
    int64_t *out_idx,
    float *out_score,
    uint16_t *scratch
) {
    return rabitq_search_packed_core(
        packed_codes, factors, proj_mu, subspace_q14, lo2_codes, f_fine, int8_vecs,
        NULL, NULL, allow_bitmap, type_bits, dates,
        n, dim, bits_per_dim, query_f32, centroid, basis_u, rank,
        -1, 0, 0, type_mask, min_date, max_date,
        use_hadamard, cand_k, out_k, out_idx, out_score, scratch
    );
}

typedef struct {
    float score;
    int64_t reordered_idx;
    uint32_t probe_slot;
    uint32_t local_idx;
} hi_ivf_cand_t;

static inline void ivf_heap_push(
    hi_ivf_cand_t *heap,
    size_t *heap_sz,
    size_t cap,
    float score,
    int64_t reordered_idx,
    uint32_t probe_slot,
    uint32_t local_idx,
    float *thresh
) {
    if (!HI_ISFINITE(score)) {
        return;
    }
    size_t sz = *heap_sz;
    if (sz < cap) {
        size_t pos = sz++;
        *heap_sz = sz;
        while (pos > 0u) {
            size_t parent = (pos - 1u) >> 1;
            if (heap[parent].score <= score) break;
            heap[pos] = heap[parent];
            pos = parent;
        }
        heap[pos].score = score;
        heap[pos].reordered_idx = reordered_idx;
        heap[pos].probe_slot = probe_slot;
        heap[pos].local_idx = local_idx;
        if (sz == cap) {
            *thresh = heap[0].score;
        }
    } else if (score > heap[0].score) {
        size_t pos = 0u;
        for (;;) {
            size_t left = (pos << 1) + 1u;
            if (left >= cap) break;
            size_t right = left + 1u;
            size_t smallest = (right < cap && heap[right].score < heap[left].score) ? right : left;
            if (score <= heap[smallest].score) break;
            heap[pos] = heap[smallest];
            pos = smallest;
        }
        heap[pos].score = score;
        heap[pos].reordered_idx = reordered_idx;
        heap[pos].probe_slot = probe_slot;
        heap[pos].local_idx = local_idx;
        *thresh = heap[0].score;
    }
}

HI_EXPORT size_t rabitq_ivf_search_topk(
    const float *centroids,
    size_t n_lists,
    const uint64_t *list_offsets,
    const uint64_t *list_packed_byte_offsets,
    const int64_t *orig_ids,
    const uint8_t *packed_codes,
    const float *factors,
    const float *proj_mu,
    const uint8_t *lo2_codes,
    const float *f_fine,
    const int8_t *int8_vecs,
    size_t dim,
    int bits_per_dim,
    const float *query_f32,
    size_t nprobe,
    int use_hadamard,
    size_t cand_k,
    size_t out_k,
    int64_t *out_idx,
    float *out_score
) {
    if (centroids == NULL || n_lists == 0u || list_offsets == NULL || list_packed_byte_offsets == NULL
        || packed_codes == NULL || query_f32 == NULL || out_idx == NULL || out_score == NULL
        || !is_supported_dim(dim) || (bits_per_dim != 1 && bits_per_dim != 2 && bits_per_dim != 4)
        || nprobe == 0u || cand_k == 0u || out_k == 0u || n_lists > HI_MAX_N) {
        return 0;
    }
    if (nprobe > n_lists) nprobe = n_lists;
    if (nprobe > 256u) nprobe = 256u;
    if (cand_k > HI_MAX_CAND_K) cand_k = HI_MAX_CAND_K;
    if (out_k > cand_k) out_k = cand_k;

    float q_unit[HI_MAX_DIM];
    if (normalize_vec_f32(query_f32, q_unit, dim) <= 1e-8f) {
        return 0;
    }

    size_t probe_lists[256];
    float probe_bq[256];
    size_t probe_got = 0;
    for (size_t c = 0; c < n_lists; c++) {
        float cent_hat[HI_MAX_DIM];
        if (normalize_vec_f32(centroids + c * dim, cent_hat, dim) <= 1e-8f) {
            continue;
        }
        float dot = 0.0f;
        for (size_t j = 0; j < dim; j++) dot += q_unit[j] * cent_hat[j];
        if (!HI_ISFINITE(dot)) {
            continue;
        }
        if (probe_got < nprobe) {
            probe_lists[probe_got] = c;
            probe_bq[probe_got] = dot;
            probe_got++;
        } else {
            size_t min_p = 0;
            for (size_t p = 1u; p < nprobe; p++) {
                if (probe_bq[p] < probe_bq[min_p]) min_p = p;
            }
            if (dot > probe_bq[min_p]) {
                probe_lists[min_p] = c;
                probe_bq[min_p] = dot;
            }
        }
    }

    for (size_t i = 1u; i < probe_got; i++) {
        size_t kc = probe_lists[i];
        float kb = probe_bq[i];
        size_t j = i;
        while (j > 0u && probe_bq[j - 1u] < kb) {
            probe_lists[j] = probe_lists[j - 1u];
            probe_bq[j] = probe_bq[j - 1u];
            j--;
        }
        probe_lists[j] = kc;
        probe_bq[j] = kb;
    }

    const int stage1_bits = (bits_per_dim == 1) ? 1 : 2;
    const float *levels2 = (bits_per_dim == 4) ? HI_LLOYD4_COARSE : HI_LLOYD2_LEVELS;
    const size_t bytes_per_vec = (stage1_bits == 1) ? (dim >> 3) : (dim >> 2);
    const size_t block_bytes = bytes_per_vec * 16u;
    const size_t n_nibbles = bytes_per_vec * 2u;
    const float bias = (float)(n_nibbles * 128u);

    if (list_offsets[n_lists] > HI_MAX_N) return 0;
    for (size_t p = 0; p < probe_got; p++) {
        const size_t c = probe_lists[p];
        if (list_offsets[c] > list_offsets[c + 1u]) return 0;
        if (list_packed_byte_offsets[c] > list_packed_byte_offsets[c + 1u]) return 0;
    }

#if defined(__wasm__)
    size_t wasm_mark = hi_wasm_heap_ptr;
#endif
    float *q_rot_cache = NULL;
    if (int8_vecs == NULL) {
        q_rot_cache = (float *)HI_MALLOC(probe_got * dim * sizeof(float));
        if (q_rot_cache == NULL) return 0;
    }

    hi_ivf_cand_t heap[HI_MAX_CAND_K];
    size_t heap_sz = 0;
    float heap_thresh = -1e30f;

    uint8_t tbl_lo_arr[HI_MAX_BYTES_PER_VEC][16];
    uint8_t tbl_hi_arr[HI_MAX_BYTES_PER_VEC][16];
    float q_perp[HI_MAX_DIM];
    float q_rot_local[HI_MAX_DIM];

    for (size_t p = 0; p < probe_got; p++) {
        const size_t c = probe_lists[p];
        const size_t start = (size_t)list_offsets[c];
        const size_t end = (size_t)list_offsets[c + 1u];
        if (end <= start || (end - start) > HI_MAX_N || (end - start) > (size_t)UINT32_MAX) {
            if (q_rot_cache != NULL) memset(q_rot_cache + p * dim, 0, dim * sizeof(float));
            continue;
        }
        const size_t list_len = end - start;
        const uint8_t *list_packed = packed_codes + (size_t)list_packed_byte_offsets[c];
        const float *list_factors = (factors != NULL) ? (factors + start) : NULL;
        const float *list_proj = (proj_mu != NULL) ? (proj_mu + start) : NULL;
        float cent_hat[HI_MAX_DIM];
        const float b_q = probe_bq[p];
        if (normalize_vec_f32(centroids + c * dim, cent_hat, dim) <= 1e-8f) {
            if (q_rot_cache != NULL) memset(q_rot_cache + p * dim, 0, dim * sizeof(float));
            continue;
        }

        for (size_t j = 0; j < dim; j++) {
            q_perp[j] = q_unit[j] - b_q * cent_hat[j];
        }
        float *q_rot = (q_rot_cache != NULL) ? (q_rot_cache + p * dim) : q_rot_local;
        if (use_hadamard > 0) {
            hadamard_rotate_ex_f32(q_perp, q_rot, dim, use_hadamard);
        } else {
            memcpy(q_rot, q_perp, dim * sizeof(float));
        }

        float scale = 0.0f;
        build_lut_tables_levels(q_rot, dim, stage1_bits, levels2, &scale, tbl_lo_arr, tbl_hi_arr);
        const int zero_perp = (scale <= 0.0f);
        const float inv_scale = zero_perp ? 0.0f : (1.0f / scale);
        const float default_scale = (stage1_bits == 1)
            ? (1.25331414f / HI_SQRTF((float)dim))
            : (1.0f / (0.88253f * HI_SQRTF((float)dim)));

#if HADAMARD_NEON
        uint8x16_t lut_lo[HI_MAX_BYTES_PER_VEC];
        uint8x16_t lut_hi[HI_MAX_BYTES_PER_VEC];
        if (!zero_perp) {
            for (size_t b = 0; b < bytes_per_vec; b++) {
                lut_lo[b] = vld1q_u8(tbl_lo_arr[b]);
                lut_hi[b] = vld1q_u8(tbl_hi_arr[b]);
            }
        }
        const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
        const float32x4_t v_bias = vdupq_n_f32(bias);
        const float32x4_t v_inv_scale = vdupq_n_f32(inv_scale);
        const float32x4_t v_bq = vdupq_n_f32(b_q);
        const float32x4_t v_def_f = vdupq_n_f32(default_scale);

        size_t li = 0;
        const size_t pf_bytes = 2u * block_bytes;
        for (; li + 16u <= list_len; li += 16u) {
            const uint8_t *blk_ptr = list_packed + (li >> 4) * block_bytes;
            if (li + 48u <= list_len) {
                __builtin_prefetch(blk_ptr + pf_bytes, 0, 0);
                __builtin_prefetch(blk_ptr + pf_bytes + 128u, 0, 0);
                if (list_factors != NULL) __builtin_prefetch(list_factors + li + 32u, 0, 0);
                if (list_proj != NULL) __builtin_prefetch(list_proj + li + 32u, 0, 0);
            }
            float32x4_t s0, s1, s2, s3;
            if (zero_perp) {
                s0 = (list_proj != NULL) ? vmulq_f32(vld1q_f32(list_proj + li), v_bq) : vdupq_n_f32(0.0f);
                s1 = (list_proj != NULL) ? vmulq_f32(vld1q_f32(list_proj + li + 4u), v_bq) : vdupq_n_f32(0.0f);
                s2 = (list_proj != NULL) ? vmulq_f32(vld1q_f32(list_proj + li + 8u), v_bq) : vdupq_n_f32(0.0f);
                s3 = (list_proj != NULL) ? vmulq_f32(vld1q_f32(list_proj + li + 12u), v_bq) : vdupq_n_f32(0.0f);
            } else {
                uint32x4_t tot0, tot1, tot2, tot3;
                accum_packed16_u32_neon(blk_ptr, bytes_per_vec, lut_lo, lut_hi, mask_lo, &tot0, &tot1, &tot2, &tot3);
                float32x4_t f0 = (list_factors != NULL) ? vld1q_f32(list_factors + li) : v_def_f;
                float32x4_t f1 = (list_factors != NULL) ? vld1q_f32(list_factors + li + 4u) : v_def_f;
                float32x4_t f2 = (list_factors != NULL) ? vld1q_f32(list_factors + li + 8u) : v_def_f;
                float32x4_t f3 = (list_factors != NULL) ? vld1q_f32(list_factors + li + 12u) : v_def_f;
                float32x4_t d0 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot0), v_bias), v_inv_scale);
                float32x4_t d1 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot1), v_bias), v_inv_scale);
                float32x4_t d2 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot2), v_bias), v_inv_scale);
                float32x4_t d3 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(tot3), v_bias), v_inv_scale);
                if (list_proj != NULL) {
                    s0 = vfmaq_f32(vmulq_f32(vld1q_f32(list_proj + li), v_bq), f0, d0);
                    s1 = vfmaq_f32(vmulq_f32(vld1q_f32(list_proj + li + 4u), v_bq), f1, d1);
                    s2 = vfmaq_f32(vmulq_f32(vld1q_f32(list_proj + li + 8u), v_bq), f2, d2);
                    s3 = vfmaq_f32(vmulq_f32(vld1q_f32(list_proj + li + 12u), v_bq), f3, d3);
                } else {
                    s0 = vmulq_f32(f0, d0);
                    s1 = vmulq_f32(f1, d1);
                    s2 = vmulq_f32(f2, d2);
                    s3 = vmulq_f32(f3, d3);
                }
            }
            float blk_max = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(s0, s1), vmaxnmq_f32(s2, s3)));
            if (HI_ISFINITE(blk_max) && blk_max <= heap_thresh && heap_sz >= cand_k) {
                continue;
            }
            float sc16[16];
            vst1q_f32(sc16, s0);
            vst1q_f32(sc16 + 4u, s1);
            vst1q_f32(sc16 + 8u, s2);
            vst1q_f32(sc16 + 12u, s3);
            for (size_t l = 0; l < 16u; l++) {
                if (HI_ISFINITE(sc16[l]) && (heap_sz < cand_k || sc16[l] > heap_thresh)) {
                    ivf_heap_push(
                        heap, &heap_sz, cand_k, sc16[l],
                        (int64_t)(start + li + l), (uint32_t)p, (uint32_t)(li + l), &heap_thresh
                    );
                }
            }
        }
#elif HADAMARD_WASM_SIMD
        v128_t lut_lo[HI_MAX_BYTES_PER_VEC];
        v128_t lut_hi[HI_MAX_BYTES_PER_VEC];
        if (!zero_perp) {
            for (size_t b = 0; b < bytes_per_vec; b++) {
                lut_lo[b] = wasm_v128_load(tbl_lo_arr[b]);
                lut_hi[b] = wasm_v128_load(tbl_hi_arr[b]);
            }
        }
        const v128_t mask_lo = wasm_i8x16_splat(0x0F);
        const v128_t v_bias = wasm_f32x4_splat(bias);
        const v128_t v_inv_scale = wasm_f32x4_splat(inv_scale);
        const v128_t v_bq = wasm_f32x4_splat(b_q);
        const v128_t v_def_f = wasm_f32x4_splat(default_scale);
        const v128_t v_zero_f = wasm_f32x4_splat(0.0f);

        size_t li = 0;
        for (; li + 16u <= list_len; li += 16u) {
            const uint8_t *blk_ptr = list_packed + (li >> 4) * block_bytes;
            v128_t s0, s1, s2, s3;
            if (zero_perp) {
                s0 = (list_proj != NULL) ? wasm_f32x4_mul(wasm_v128_load(list_proj + li), v_bq) : v_zero_f;
                s1 = (list_proj != NULL) ? wasm_f32x4_mul(wasm_v128_load(list_proj + li + 4u), v_bq) : v_zero_f;
                s2 = (list_proj != NULL) ? wasm_f32x4_mul(wasm_v128_load(list_proj + li + 8u), v_bq) : v_zero_f;
                s3 = (list_proj != NULL) ? wasm_f32x4_mul(wasm_v128_load(list_proj + li + 12u), v_bq) : v_zero_f;
            } else {
                v128_t tot0, tot1, tot2, tot3;
                accum_packed16_u32_wasm(blk_ptr, bytes_per_vec, lut_lo, lut_hi, mask_lo, &tot0, &tot1, &tot2, &tot3);
                v128_t f0 = (list_factors != NULL) ? wasm_v128_load(list_factors + li) : v_def_f;
                v128_t f1 = (list_factors != NULL) ? wasm_v128_load(list_factors + li + 4u) : v_def_f;
                v128_t f2 = (list_factors != NULL) ? wasm_v128_load(list_factors + li + 8u) : v_def_f;
                v128_t f3 = (list_factors != NULL) ? wasm_v128_load(list_factors + li + 12u) : v_def_f;
                v128_t d0 = wasm_f32x4_mul(wasm_f32x4_sub(wasm_f32x4_convert_u32x4(tot0), v_bias), v_inv_scale);
                v128_t d1 = wasm_f32x4_mul(wasm_f32x4_sub(wasm_f32x4_convert_u32x4(tot1), v_bias), v_inv_scale);
                v128_t d2 = wasm_f32x4_mul(wasm_f32x4_sub(wasm_f32x4_convert_u32x4(tot2), v_bias), v_inv_scale);
                v128_t d3 = wasm_f32x4_mul(wasm_f32x4_sub(wasm_f32x4_convert_u32x4(tot3), v_bias), v_inv_scale);
                if (list_proj != NULL) {
                    s0 = wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(list_proj + li), v_bq), wasm_f32x4_mul(f0, d0));
                    s1 = wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(list_proj + li + 4u), v_bq), wasm_f32x4_mul(f1, d1));
                    s2 = wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(list_proj + li + 8u), v_bq), wasm_f32x4_mul(f2, d2));
                    s3 = wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(list_proj + li + 12u), v_bq), wasm_f32x4_mul(f3, d3));
                } else {
                    s0 = wasm_f32x4_mul(f0, d0);
                    s1 = wasm_f32x4_mul(f1, d1);
                    s2 = wasm_f32x4_mul(f2, d2);
                    s3 = wasm_f32x4_mul(f3, d3);
                }
            }
            v128_t mx = wasm_f32x4_pmax(wasm_f32x4_pmax(s0, s1), wasm_f32x4_pmax(s2, s3));
            float m0 = wasm_f32x4_extract_lane(mx, 0);
            float m1 = wasm_f32x4_extract_lane(mx, 1);
            float m2 = wasm_f32x4_extract_lane(mx, 2);
            float m3 = wasm_f32x4_extract_lane(mx, 3);
            if (heap_sz >= cand_k
                && HI_ISFINITE(m0) && m0 <= heap_thresh
                && HI_ISFINITE(m1) && m1 <= heap_thresh
                && HI_ISFINITE(m2) && m2 <= heap_thresh
                && HI_ISFINITE(m3) && m3 <= heap_thresh) {
                continue;
            }
            float sc16[16];
            wasm_v128_store(sc16, s0);
            wasm_v128_store(sc16 + 4u, s1);
            wasm_v128_store(sc16 + 8u, s2);
            wasm_v128_store(sc16 + 12u, s3);
            for (size_t l = 0; l < 16u; l++) {
                if (HI_ISFINITE(sc16[l]) && (heap_sz < cand_k || sc16[l] > heap_thresh)) {
                    ivf_heap_push(
                        heap, &heap_sz, cand_k, sc16[l],
                        (int64_t)(start + li + l), (uint32_t)p, (uint32_t)(li + l), &heap_thresh
                    );
                }
            }
        }
#elif HADAMARD_X86_SSSE3
        __m128i lut_lo[HI_MAX_BYTES_PER_VEC];
        __m128i lut_hi[HI_MAX_BYTES_PER_VEC];
        if (!zero_perp) {
            for (size_t b = 0; b < bytes_per_vec; b++) {
                lut_lo[b] = _mm_loadu_si128((const __m128i *)tbl_lo_arr[b]);
                lut_hi[b] = _mm_loadu_si128((const __m128i *)tbl_hi_arr[b]);
            }
        }
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m128 v_bias = _mm_set1_ps(bias);
        const __m128 v_inv_scale = _mm_set1_ps(inv_scale);
        const __m128 v_bq = _mm_set1_ps(b_q);
        const __m128 v_def_f = _mm_set1_ps(default_scale);
        const __m128 v_zero_f = _mm_setzero_ps();

        size_t li = 0;
        for (; li + 16u <= list_len; li += 16u) {
            const uint8_t *blk_ptr = list_packed + (li >> 4) * block_bytes;
            __m128 s0, s1, s2, s3;
            if (zero_perp) {
                s0 = (list_proj != NULL) ? _mm_mul_ps(_mm_loadu_ps(list_proj + li), v_bq) : v_zero_f;
                s1 = (list_proj != NULL) ? _mm_mul_ps(_mm_loadu_ps(list_proj + li + 4u), v_bq) : v_zero_f;
                s2 = (list_proj != NULL) ? _mm_mul_ps(_mm_loadu_ps(list_proj + li + 8u), v_bq) : v_zero_f;
                s3 = (list_proj != NULL) ? _mm_mul_ps(_mm_loadu_ps(list_proj + li + 12u), v_bq) : v_zero_f;
            } else {
                __m128i tot0, tot1, tot2, tot3;
                accum_packed16_u32_ssse3(blk_ptr, bytes_per_vec, lut_lo, lut_hi, mask_lo, &tot0, &tot1, &tot2, &tot3);
                __m128 f0 = (list_factors != NULL) ? _mm_loadu_ps(list_factors + li) : v_def_f;
                __m128 f1 = (list_factors != NULL) ? _mm_loadu_ps(list_factors + li + 4u) : v_def_f;
                __m128 f2 = (list_factors != NULL) ? _mm_loadu_ps(list_factors + li + 8u) : v_def_f;
                __m128 f3 = (list_factors != NULL) ? _mm_loadu_ps(list_factors + li + 12u) : v_def_f;
                __m128 d0 = _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(tot0), v_bias), v_inv_scale);
                __m128 d1 = _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(tot1), v_bias), v_inv_scale);
                __m128 d2 = _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(tot2), v_bias), v_inv_scale);
                __m128 d3 = _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(tot3), v_bias), v_inv_scale);
                if (list_proj != NULL) {
                    s0 = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(list_proj + li), v_bq), _mm_mul_ps(f0, d0));
                    s1 = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(list_proj + li + 4u), v_bq), _mm_mul_ps(f1, d1));
                    s2 = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(list_proj + li + 8u), v_bq), _mm_mul_ps(f2, d2));
                    s3 = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(list_proj + li + 12u), v_bq), _mm_mul_ps(f3, d3));
                } else {
                    s0 = _mm_mul_ps(f0, d0);
                    s1 = _mm_mul_ps(f1, d1);
                    s2 = _mm_mul_ps(f2, d2);
                    s3 = _mm_mul_ps(f3, d3);
                }
            }
            float m4[4];
            _mm_storeu_ps(m4, _mm_max_ps(_mm_max_ps(s0, s1), _mm_max_ps(s2, s3)));
            if (heap_sz >= cand_k
                && HI_ISFINITE(m4[0]) && m4[0] <= heap_thresh
                && HI_ISFINITE(m4[1]) && m4[1] <= heap_thresh
                && HI_ISFINITE(m4[2]) && m4[2] <= heap_thresh
                && HI_ISFINITE(m4[3]) && m4[3] <= heap_thresh) {
                continue;
            }
            float sc16[16];
            _mm_storeu_ps(sc16, s0);
            _mm_storeu_ps(sc16 + 4u, s1);
            _mm_storeu_ps(sc16 + 8u, s2);
            _mm_storeu_ps(sc16 + 12u, s3);
            for (size_t l = 0; l < 16u; l++) {
                if (HI_ISFINITE(sc16[l]) && (heap_sz < cand_k || sc16[l] > heap_thresh)) {
                    ivf_heap_push(
                        heap, &heap_sz, cand_k, sc16[l],
                        (int64_t)(start + li + l), (uint32_t)p, (uint32_t)(li + l), &heap_thresh
                    );
                }
            }
        }
#else
        size_t li = 0;
#endif
        for (; li < list_len; li++) {
            float base_i = (list_proj != NULL) ? (list_proj[li] * b_q) : 0.0f;
            float est = base_i;
            if (!zero_perp) {
                const uint8_t *blk = list_packed + (li >> 4) * block_bytes;
                const size_t lane = li & 15u;
                uint32_t tot = 0;
                for (size_t b = 0; b < bytes_per_vec; b++) {
                    uint8_t byte = blk[b * 16u + lane];
                    tot += (uint32_t)tbl_lo_arr[b][byte & 0x0Fu] + (uint32_t)tbl_hi_arr[b][byte >> 4];
                }
                float f = (list_factors != NULL) ? list_factors[li] : default_scale;
                est = base_i + f * ((float)tot - bias) * inv_scale;
            }
            if (heap_sz < cand_k || est > heap_thresh) {
                ivf_heap_push(
                    heap, &heap_sz, cand_k, est,
                    (int64_t)(start + li), (uint32_t)p, (uint32_t)li, &heap_thresh
                );
            }
        }
    }

    if (heap_sz == 0u) {
        if (q_rot_cache != NULL) HI_FREE(q_rot_cache);
#if defined(__wasm__)
        if (q_rot_cache != NULL) hadamard_wasm_reset(wasm_mark);
#endif
        return 0;
    }
    if (out_k > heap_sz) out_k = heap_sz;

    float scores[HI_MAX_CAND_K];
    int64_t cands[HI_MAX_CAND_K];
    if (int8_vecs != NULL) {
        for (size_t i = 0; i < heap_sz; i++) {
            size_t ridx = (size_t)heap[i].reordered_idx;
            cands[i] = (orig_ids != NULL) ? orig_ids[ridx] : (int64_t)ridx;
            scores[i] = cosine_i8_dim(int8_vecs + ridx * dim, q_unit, dim);
        }
    } else if (bits_per_dim == 4 && lo2_codes != NULL && f_fine != NULL) {
        for (size_t i = 0; i < heap_sz; i++) {
            size_t ridx = (size_t)heap[i].reordered_idx;
            uint32_t p = heap[i].probe_slot;
            size_t c = probe_lists[p];
            const uint8_t *list_packed = packed_codes + (size_t)list_packed_byte_offsets[c];
            const float *q_rot = q_rot_cache + (size_t)p * dim;
            float base_i = (proj_mu != NULL) ? (proj_mu[ridx] * probe_bq[p]) : 0.0f;
            float dot = exact_packed_dot_4bit_split(
                list_packed, (size_t)heap[i].local_idx, lo2_codes + ridx * bytes_per_vec, q_rot, dim
            );
            cands[i] = (orig_ids != NULL) ? orig_ids[ridx] : (int64_t)ridx;
            scores[i] = base_i + f_fine[ridx] * dot;
        }
    } else {
        const float default_scale = (stage1_bits == 1)
            ? (1.25331414f / HI_SQRTF((float)dim))
            : (1.0f / (0.88253f * HI_SQRTF((float)dim)));
        for (size_t i = 0; i < heap_sz; i++) {
            size_t ridx = (size_t)heap[i].reordered_idx;
            uint32_t p = heap[i].probe_slot;
            size_t c = probe_lists[p];
            const uint8_t *list_packed = packed_codes + (size_t)list_packed_byte_offsets[c];
            const float *q_rot = q_rot_cache + (size_t)p * dim;
            float base_i = (proj_mu != NULL) ? (proj_mu[ridx] * probe_bq[p]) : 0.0f;
            float dot = (stage1_bits == 1)
                ? exact_packed_dot_1bit(list_packed, (size_t)heap[i].local_idx, q_rot, dim)
                : exact_packed_dot_2bit(list_packed, (size_t)heap[i].local_idx, q_rot, dim, levels2);
            float f = (factors != NULL) ? factors[ridx] : default_scale;
            cands[i] = (orig_ids != NULL) ? orig_ids[ridx] : (int64_t)ridx;
            scores[i] = base_i + f * dot;
        }
    }

    if (q_rot_cache != NULL) {
        HI_FREE(q_rot_cache);
#if defined(__wasm__)
        hadamard_wasm_reset(wasm_mark);
#endif
    }

    for (size_t i = 0; i < heap_sz; i++) {
        if (!HI_ISFINITE(scores[i])) {
            scores[i] = -1e30f;
        }
    }

    for (size_t i = 0; i < out_k; i++) {
        size_t best = i;
        float best_s = scores[i];
        for (size_t j = i + 1u; j < heap_sz; j++) {
            if (scores[j] > best_s) {
                best_s = scores[j];
                best = j;
            }
        }
        if (best != i) {
            float ts = scores[i]; scores[i] = scores[best]; scores[best] = ts;
            int64_t ti = cands[i]; cands[i] = cands[best]; cands[best] = ti;
        }
        out_idx[i] = cands[i];
        out_score[i] = scores[i];
    }
    return out_k;
}
