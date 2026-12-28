#include <assert.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hadamard_index.h"

static uint64_t g_rng = 0xCAFEBABE12345678ULL;

static uint64_t next_u64(void) {
    g_rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float next_unit_f32(void) {
    return ((float)(next_u64() & 0xFFFFFFu) / (float)0x800000u) - 1.0f;
}

static void fill_adversarial_floats(float *buf, size_t count) {
    for (size_t i = 0; i < count; i++) {
        switch (i % 13u) {
            case 0: buf[i] = NAN; break;
            case 1: buf[i] = INFINITY; break;
            case 2: buf[i] = -INFINITY; break;
            case 3: buf[i] = FLT_MAX; break;
            case 4: buf[i] = -FLT_MAX; break;
            case 5: buf[i] = FLT_MIN * 0.5f; break;
            case 6: buf[i] = 0.0f; break;
            case 7: buf[i] = -0.0f; break;
            default: buf[i] = next_unit_f32(); break;
        }
    }
}

static void test_null_and_overflow_guards(void) {
    float q[256] = {0};
    q[0] = 1.0f;
    uint8_t dummy[32] = {0};
    int64_t out_idx[4] = {0};
    float out_sc[4] = {0};
    uint16_t out_d[4] = {0};

    assert(hadamard_rotate_ex_f32(NULL, q, 256, 2) == -1);
    assert(hadamard_rotate_ex_f32(q, NULL, 256, 2) == -1);
    assert(hadamard_rotate_ex_f32(q, q, 123, 2) == -1);
    assert(hadamard_rotate_seeded_f32(NULL, q, 256, 2, 0x1234ULL) == -1);
    assert(hadamard_get_thread_seed() == HI_DEFAULT_ROTATION_SEED);
    assert(hadamard_set_thread_seed(0xDEADBEEFCAFEBABEULL) == HI_DEFAULT_ROTATION_SEED);
    assert(hadamard_get_thread_seed() == 0xDEADBEEFCAFEBABEULL);
    assert(hadamard_set_thread_seed(0ULL) == 0xDEADBEEFCAFEBABEULL);
    assert(hadamard_get_thread_seed() == HI_DEFAULT_ROTATION_SEED);
    assert(rabitq_encode_1bit(NULL, 10, 256, NULL, 2, dummy, NULL, NULL) == -1);
    assert(rabitq_encode_1bit(q, SIZE_MAX, 256, NULL, 2, dummy, NULL, NULL) == -1);
    assert(rabitq_encode_2bit(q, SIZE_MAX, 256, NULL, 2, dummy, NULL, NULL) == -1);
    assert(fastscan_pack_blocks(dummy, SIZE_MAX, 32, dummy) == -1);
    assert(fastscan_pack_blocks(dummy, 16, 0, dummy) == -1);
    assert(fastscan_pack_blocks(dummy, 16, 999, dummy) == -1);
    assert(quantize_int8_rows(q, SIZE_MAX, 256, (int8_t *)dummy, NULL) == -1);
    assert(rabitq_search_topk(dummy, NULL, NULL, NULL, NULL, NULL, SIZE_MAX, 256, 1, q, NULL, -1, 0, 0, 2, 4, 4, out_idx, out_sc, NULL) == 0);
    assert(rabitq_search_packed_topk(dummy, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, SIZE_MAX, 256, 1, q, NULL, NULL, 0, -1, 0, 0, 2, 4, 4, out_idx, out_sc, NULL) == 0);
    assert(hamming_topk_u64(dummy, NULL, SIZE_MAX, dummy, -1, 4, out_idx, out_d, NULL) == 0);

    assert(hamming_topk_u64(dummy, dummy, 1, dummy, 256, 4, out_idx, out_d, NULL) == 0);
    assert(hamming_topk_u64(dummy, dummy, 1, dummy, -99, 4, out_idx, out_d, NULL) == 0);
    assert(rabitq_search_topk(dummy, NULL, NULL, NULL, dummy, NULL, 1, 256, 1, q, NULL, 256, 0, 0, 2, 4, 4, out_idx, out_sc, NULL) == 0);
    assert(rabitq_search_topk(dummy, NULL, NULL, NULL, dummy, NULL, 1, 256, 1, q, NULL, -99, 0, 0, 2, 4, 4, out_idx, out_sc, NULL) == 0);
}

static void test_nan_inf_and_edge_sizes(void) {
    const size_t dims[5] = {128u, 256u, 512u, 768u, 1024u};
    const size_t ns[4] = {1u, 15u, 16u, 37u};

    for (size_t di = 0; di < 5u; di++) {
        size_t dim = dims[di];
        for (size_t ni = 0; ni < 4u; ni++) {
            size_t n = ns[ni];
            size_t bpv1 = dim / 8u;
            size_t bpv2 = dim / 4u;
            size_t n_blocks = (n + 15u) / 16u;

            float *vecs = (float *)calloc(n * dim, sizeof(float));
            float *centroid = (float *)calloc(dim, sizeof(float));
            float *basis = (float *)calloc(8u * dim, sizeof(float));
            uint8_t *codes1 = (uint8_t *)calloc(n * bpv1, 1u);
            uint8_t *codes2 = (uint8_t *)calloc(n * bpv2, 1u);
            uint8_t *packed1 = (uint8_t *)calloc(n_blocks * bpv1 * 16u, 1u);
            uint8_t *packed2 = (uint8_t *)calloc(n_blocks * bpv2 * 16u, 1u);
            uint8_t *lo2 = (uint8_t *)calloc(n * bpv2, 1u);
            float *fac = (float *)calloc(n, sizeof(float));
            float *fac2 = (float *)calloc(n, sizeof(float));
            float *pm = (float *)calloc(n, sizeof(float));
            int16_t *sq14 = (int16_t *)calloc(n * 8u, sizeof(int16_t));
            int8_t *i8 = (int8_t *)calloc(n * dim, 1u);
            uint8_t *fc = (uint8_t *)calloc(n, 1u);
            int16_t *yrs = (int16_t *)calloc(n, sizeof(int16_t));
            int64_t out_idx[16];
            float out_sc[16];

            fill_adversarial_floats(vecs, n * dim);
            fill_adversarial_floats(centroid, dim);
            for (size_t j = 0; j < 8u * dim; j++) basis[j] = next_unit_f32() * 0.05f;
            for (size_t i = 0; i < n; i++) {
                fc[i] = (uint8_t)(i % 8u);
                yrs[i] = (int16_t)(2015 + (int)(i % 15u));
            }

            assert(rabitq_encode_1bit(vecs, n, dim, centroid, 2, codes1, fac, pm) == 0);
            assert(rabitq_encode_2bit(vecs, n, dim, centroid, 2, codes2, fac, pm) == 0);
            assert(quantize_int8_rows(vecs, n, dim, i8, fac) == 0);
            assert(rabitq_encode_subspace(vecs, n, dim, 1, basis, 8u, 2, codes1, fac, sq14) == 0);
            assert(rabitq_encode_4bit_split(vecs, n, dim, centroid, basis, 8u, 2, codes2, lo2, fac, fac2, pm, sq14) == 0);
            assert(fastscan_pack_blocks(codes1, n, bpv1, packed1) == 0);
            assert(fastscan_pack_blocks(codes2, n, bpv2, packed2) == 0);

            basis[0] = NAN;
            assert(rabitq_encode_subspace(vecs, n, dim, 1, basis, 8u, 2, codes1, fac, sq14) == -1);
            assert(rabitq_encode_4bit_split(vecs, n, dim, NULL, basis, 8u, 2, codes2, lo2, fac, fac2, pm, sq14) == -1);
            basis[0] = 0.01f;

            fill_adversarial_floats(fac, n);
            fill_adversarial_floats(fac2, n);
            fill_adversarial_floats(pm, n);

            float q_valid[1024];
            float q_bad[1024];
            for (size_t j = 0; j < dim; j++) q_valid[j] = next_unit_f32();
            fill_adversarial_floats(q_bad, dim);

            size_t got1 = rabitq_search_topk(codes1, fac, pm, NULL, NULL, NULL, n, dim, 1, q_valid, centroid, -1, 0, 0, 2, 16, 10, out_idx, out_sc, NULL);
            for (size_t k = 0; k < got1; k++) assert(isfinite(out_sc[k]));

            size_t got2 = rabitq_search_topk(codes2, fac, pm, NULL, fc, yrs, n, dim, 2, q_valid, centroid, 0, 2020, 2026, 2, 16, 10, out_idx, out_sc, NULL);
            for (size_t k = 0; k < got2; k++) assert(isfinite(out_sc[k]));

            size_t got3 = rabitq_search_packed_topk(packed2, fac, pm, sq14, lo2, fac2, NULL, fc, yrs, n, dim, 4, q_valid, NULL, basis, 8u, -3, 2018, 2026, 2, 16, 10, out_idx, out_sc, NULL);
            for (size_t k = 0; k < got3; k++) assert(isfinite(out_sc[k]));

            assert(rabitq_search_topk(codes1, fac, pm, i8, NULL, NULL, n, dim, 1, q_bad, centroid, -1, 0, 0, 2, 16, 10, out_idx, out_sc, NULL) == 0);
            assert(rabitq_search_packed_topk(packed1, fac, pm, NULL, NULL, NULL, i8, NULL, NULL, n, dim, 1, q_bad, centroid, NULL, 0, -1, 0, 0, 2, 16, 10, out_idx, out_sc, NULL) == 0);

            uint64_t loff[3] = {0u, (uint64_t)(n / 2u), (uint64_t)n};
            size_t b0 = ((size_t)loff[1] + 15u) / 16u;
            size_t b1 = ((size_t)(loff[2] - loff[1]) + 15u) / 16u;
            uint64_t pboff[3] = {0u, (uint64_t)(b0 * bpv2 * 16u), (uint64_t)((b0 + b1) * bpv2 * 16u)};
            uint8_t *ivf_pk = (uint8_t *)calloc((b0 + b1) * bpv2 * 16u + 16u, 1u);
            float *ivf_c = (float *)calloc(2u * dim, sizeof(float));
            int64_t *oids = (int64_t *)calloc(n, sizeof(int64_t));
            for (size_t j = 0; j < dim; j++) ivf_c[j] = next_unit_f32();
            fill_adversarial_floats(ivf_c + dim, dim);
            for (size_t i = 0; i < n; i++) oids[i] = (int64_t)(n - 1u - i);

            size_t got_ivf = rabitq_ivf_search_topk(
                ivf_c, 2u, loff, pboff, oids, ivf_pk, fac, pm, lo2, fac2, NULL,
                dim, 4, q_valid, 2u, 2, 16u, 10u, out_idx, out_sc
            );
            for (size_t k = 0; k < got_ivf; k++) {
                assert(isfinite(out_sc[k]));
                assert(out_idx[k] >= 0 && (size_t)out_idx[k] < n);
            }

            free(ivf_pk);
            free(ivf_c);
            free(oids);
            free(vecs);
            free(centroid);
            free(basis);
            free(codes1);
            free(codes2);
            free(packed1);
            free(packed2);
            free(lo2);
            free(fac);
            free(fac2);
            free(pm);
            free(sq14);
            free(i8);
            free(fc);
            free(yrs);
        }
    }
}

static void fill_random_bytes(uint8_t *buf, size_t count) {
    for (size_t i = 0; i < count; i++) buf[i] = (uint8_t)next_u64();
}

static void make_unit_random(float *v, size_t dim) {
    float nsq = 0.0f;
    for (size_t j = 0; j < dim; j++) {
        v[j] = next_unit_f32();
        nsq += v[j] * v[j];
    }
    float inv = 1.0f / sqrtf(nsq);
    for (size_t j = 0; j < dim; j++) v[j] *= inv;
}

#define T_DIM 128u
#define T_N 37u
#define T_BPV (T_DIM / 8u)
#define T_BLOCKS ((T_N + 15u) / 16u)

static float poison_value(size_t i) {
    switch ((i / 4u) % 3u) {
        case 0: return NAN;
        case 1: return INFINITY;
        default: return -INFINITY;
    }
}

static void test_poisoned_rows_never_rank_top(void) {
    uint8_t codes[T_N * T_BPV];
    uint8_t packed[T_BLOCKS * T_BPV * 16u];
    float fac[T_N], pm[T_N], cen[T_DIM], q[T_DIM], out_sc[16];
    int64_t out_idx[16];

    fill_random_bytes(codes, sizeof(codes));
    make_unit_random(q, T_DIM);
    make_unit_random(cen, T_DIM);
    assert(fastscan_pack_blocks(codes, T_N, T_BPV, packed) == 0);

    for (int variant = 0; variant < 2; variant++) {
        for (size_t i = 0; i < T_N; i++) {
            fac[i] = 0.5f;
            pm[i] = 0.1f * (float)((i % 5u) + 1u);
            if (i % 4u == 0u) {
                if (variant == 0) {
                    fac[i] = poison_value(i);
                } else {
                    pm[i] = poison_value(i);
                }
            }
        }

        size_t got = rabitq_search_topk(codes, fac, pm, NULL, NULL, NULL, T_N, T_DIM, 1, q, cen, -1, 0, 0, 2, 16u, 10u, out_idx, out_sc, NULL);
        assert(got == 10u);
        for (size_t k = 0; k < got; k++) {
            assert(out_idx[k] >= 0 && (size_t)out_idx[k] < T_N);
            assert(out_idx[k] % 4 != 0);
            assert(isfinite(out_sc[k]));
        }

        size_t got_p = rabitq_search_packed_topk(packed, fac, pm, NULL, NULL, NULL, NULL, NULL, NULL, T_N, T_DIM, 1, q, cen, NULL, 0u, -1, 0, 0, 2, 16u, 10u, out_idx, out_sc, NULL);
        assert(got_p == 10u);
        for (size_t k = 0; k < got_p; k++) {
            assert(out_idx[k] >= 0 && (size_t)out_idx[k] < T_N);
            assert(out_idx[k] % 4 != 0);
            assert(isfinite(out_sc[k]));
        }
    }
}

#define E_DIM 128u
#define E_N 37u
#define E_BPV (E_DIM / 8u)
#define E_RANK 2u

static void test_factors_null_exact_match_ranks_first(void) {
    float vecs[E_N * E_DIM];
    float cen[E_DIM];
    float basis[E_RANK * E_DIM];
    float fac[E_N], pm[E_N], q[E_DIM], out_sc[16];
    uint8_t codes[E_N * E_BPV];
    uint8_t packed[T_BLOCKS * E_BPV * 16u];
    int16_t sq14[E_N * E_RANK];
    int64_t out_idx[16];
    const size_t probes[3] = {0u, 17u, 36u};

    for (size_t i = 0; i < E_N; i++) make_unit_random(vecs + i * E_DIM, E_DIM);
    make_unit_random(cen, E_DIM);
    for (size_t k = 0; k < E_RANK; k++) make_unit_random(basis + k * E_DIM, E_DIM);

    for (size_t pi = 0; pi < 3u; pi++) {
        const size_t t = probes[pi];
        memcpy(q, vecs + t * E_DIM, E_DIM * sizeof(float));

        assert(rabitq_encode_1bit(vecs, E_N, E_DIM, cen, 2, codes, fac, pm) == 0);
        size_t got = rabitq_search_topk(codes, NULL, pm, NULL, NULL, NULL, E_N, E_DIM, 1, q, cen, -1, 0, 0, 2, 16u, 10u, out_idx, out_sc, NULL);
        assert(got > 0u);
        assert(out_idx[0] == (int64_t)t);

        assert(rabitq_encode_subspace(vecs, E_N, E_DIM, 1, basis, E_RANK, 2, codes, fac, sq14) == 0);
        assert(fastscan_pack_blocks(codes, E_N, E_BPV, packed) == 0);
        got = rabitq_search_packed_topk(packed, NULL, NULL, sq14, NULL, NULL, NULL, NULL, NULL, E_N, E_DIM, 1, q, NULL, basis, E_RANK, -1, 0, 0, 2, 16u, 10u, out_idx, out_sc, NULL);
        assert(got > 0u);
        assert(out_idx[0] == (int64_t)t);
    }
}

#define I_DIM 128u
#define I_N 20u
#define I_BPV (I_DIM / 8u)
#define I_LISTS 3u

static void test_ivf_scaled_centroids_and_empty_lists(void) {
    const uint64_t loff[4] = {0u, 8u, 8u, 20u};
    const uint64_t pboff[4] = {0u, 16u * I_BPV, 16u * I_BPV, 32u * I_BPV};
    float vecs[I_N * I_DIM];
    float cents_scaled[I_LISTS * I_DIM];
    float cents_unit[I_LISTS * I_DIM];
    float fac[I_N], pm[I_N];
    uint8_t codes[I_N * I_BPV];
    uint8_t packed[32u * I_BPV];
    uint8_t blk[16u * I_BPV];
    int64_t out_idx[16];
    float out_sc[16];
    float q[I_DIM];

    for (size_t i = 0; i < I_N; i++) make_unit_random(vecs + i * I_DIM, I_DIM);
    memset(packed, 0, sizeof(packed));

    for (size_t c = 0; c < I_LISTS; c++) {
        float *dst = cents_unit + c * I_DIM;
        if (c == 1u) {
            make_unit_random(dst, I_DIM);
        } else {
            size_t s = loff[c];
            size_t e = loff[c + 1u];
            memset(dst, 0, I_DIM * sizeof(float));
            for (size_t i = s; i < e; i++) {
                for (size_t j = 0; j < I_DIM; j++) dst[j] += vecs[i * I_DIM + j];
            }
            float nsq = 0.0f;
            for (size_t j = 0; j < I_DIM; j++) nsq += dst[j] * dst[j];
            float inv = 1.0f / sqrtf(nsq);
            for (size_t j = 0; j < I_DIM; j++) dst[j] *= inv;
        }
        for (size_t j = 0; j < I_DIM; j++) cents_scaled[c * I_DIM + j] = 5.0f * cents_unit[c * I_DIM + j];
    }

    for (size_t c = 0; c < I_LISTS; c++) {
        size_t s = loff[c];
        size_t cnt = loff[c + 1u] - s;
        if (cnt == 0u) continue;
        assert(rabitq_encode_1bit(vecs + s * I_DIM, cnt, I_DIM, cents_unit + c * I_DIM, 2, codes + s * I_BPV, fac + s, pm + s) == 0);
        memset(blk, 0, sizeof(blk));
        assert(fastscan_pack_blocks(codes + s * I_BPV, cnt, I_BPV, blk) == 0);
        memcpy(packed + pboff[c], blk, ((cnt + 15u) / 16u) * 16u * I_BPV);
    }

    const size_t probes[2] = {3u, 13u};
    for (size_t pi = 0; pi < 2u; pi++) {
        const size_t t = probes[pi];
        memcpy(q, vecs + t * I_DIM, I_DIM * sizeof(float));

        size_t got_scaled = rabitq_ivf_search_topk(
            cents_scaled, I_LISTS, loff, pboff, NULL, packed, fac, pm, NULL, NULL, NULL,
            I_DIM, 1, q, I_LISTS + 4u, 2, 16u, 10u, out_idx, out_sc
        );
        assert(got_scaled > 0u);
        for (size_t k = 0; k < got_scaled; k++) {
            assert(out_idx[k] >= 0 && (size_t)out_idx[k] < I_N);
            assert(isfinite(out_sc[k]));
        }
        assert(out_idx[0] == (int64_t)t);

        size_t got_unit = rabitq_ivf_search_topk(
            cents_unit, I_LISTS, loff, pboff, NULL, packed, fac, pm, NULL, NULL, NULL,
            I_DIM, 1, q, I_LISTS, 2, 16u, 10u, out_idx, out_sc
        );
        assert(got_unit > 0u);
        assert(out_idx[0] == (int64_t)t);
    }
}

static void test_encode_split_zeroes_proj_mu_with_subspace(void) {
    float vecs[5u * E_DIM];
    float cen[E_DIM];
    float basis[E_RANK * E_DIM];
    float fc[5], ff[5], pm[5];
    uint8_t hi[5u * E_DIM / 4u];
    uint8_t lo[5u * E_DIM / 4u];
    int16_t sq14[5u * E_RANK];

    for (size_t i = 0; i < 5u; i++) make_unit_random(vecs + i * E_DIM, E_DIM);
    make_unit_random(cen, E_DIM);
    for (size_t k = 0; k < E_RANK; k++) make_unit_random(basis + k * E_DIM, E_DIM);
    for (size_t i = 0; i < 5u; i++) pm[i] = 123.0f;

    assert(rabitq_encode_4bit_split(vecs, 5u, E_DIM, cen, basis, E_RANK, 2, hi, lo, fc, ff, pm, sq14) == 0);
    for (size_t i = 0; i < 5u; i++) assert(pm[i] == 0.0f);
}

static void test_packed_general_filters(void) {
    const size_t n = 37u;
    const size_t dim = 128u;
    const size_t bpv = dim / 8u;
    const size_t nblk = (n + 15u) / 16u;
    float vecs[37u * 128u];
    float fac[37];
    uint8_t codes[37u * 16u];
    uint8_t packed[3u * 16u * 16u];
    uint8_t bmp[5] = {0};
    uint32_t tbits[37];
    int32_t dates[37];
    int64_t out_idx[16];
    float out_sc[16];

    for (size_t i = 0; i < n; i++) {
        make_unit_random(vecs + i * dim, dim);
        tbits[i] = 1u << (i % 5u);
        dates[i] = (i % 7u == 0u) ? 0 : (int32_t)(20200101 + (int32_t)i * 100);
        if (i % 2u == 0u) {
            bmp[i >> 3] |= (uint8_t)(1u << (i & 7u));
        }
    }
    assert(rabitq_encode_1bit(vecs, n, dim, NULL, 2, codes, fac, NULL) == 0);
    assert(fastscan_pack_blocks(codes, n, bpv, packed) == 0);
    assert(nblk == 3u);

    uint32_t mask = (1u << 1u) | (1u << 3u);
    int32_t min_d = 20200501;
    int32_t max_d = 20203001;
    size_t got = rabitq_search_packed_filtered_topk(
        packed, fac, NULL, NULL, NULL, NULL, NULL,
        bmp, tbits, dates, n, dim, 1, vecs, NULL, NULL, 0u,
        mask, min_d, max_d, 2, 16u, 10u, out_idx, out_sc, NULL
    );
    assert(got > 0u);
    for (size_t k = 0; k < got; k++) {
        size_t id = (size_t)out_idx[k];
        assert(id < n);
        assert((id % 2u) == 0u);
        assert((tbits[id] & mask) != 0u);
        assert(dates[id] >= min_d && dates[id] <= max_d);
        assert(isfinite(out_sc[k]));
    }

    size_t got_empty = rabitq_search_packed_filtered_topk(
        packed, fac, NULL, NULL, NULL, NULL, NULL,
        bmp, tbits, dates, n, dim, 1, vecs, NULL, NULL, 0u,
        1u << 31u, 0, 0, 2, 16u, 10u, out_idx, out_sc, NULL
    );
    assert(got_empty == 0u);
}

int main(void) {
    test_null_and_overflow_guards();
    test_nan_inf_and_edge_sizes();
    test_poisoned_rows_never_rank_top();
    test_factors_null_exact_match_ranks_first();
    test_ivf_scaled_centroids_and_empty_lists();
    test_encode_split_zeroes_proj_mu_with_subspace();
    test_packed_general_filters();
    printf("ASan/UBSan adversarial security harness: ALL PASSED\n");
    return 0;
}
