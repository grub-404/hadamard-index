/* ASan + UBSan adversarial security & memory-safety harness for _fastscan.c.
 *
 * Build & run:
 *   cc -O1 -g -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer \
 *      tests/asan_fuzz.c src/hadamard_index/_fastscan.c -Iinclude -o /tmp/hadamard_asan_fuzz -lm
 *   /tmp/hadamard_asan_fuzz
 */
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
    /* Out-of-range filter modes must return 0 without uint8 truncation wraparound. */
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

            /* Adversarial NaN/Inf/FLT_MAX vectors and centroid during encoding. */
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

            /* Poison basis with NaN -> must cleanly fail (-1). */
            basis[0] = NAN;
            assert(rabitq_encode_subspace(vecs, n, dim, 1, basis, 8u, 2, codes1, fac, sq14) == -1);
            assert(rabitq_encode_4bit_split(vecs, n, dim, NULL, basis, 8u, 2, codes2, lo2, fac, fac2, pm, sq14) == -1);
            basis[0] = 0.01f;

            /* Now poison stored factors/proj_mu with NaN/Inf/huge floats (simulating tampered mmap). */
            fill_adversarial_floats(fac, n);
            fill_adversarial_floats(fac2, n);
            fill_adversarial_floats(pm, n);

            /* Valid query against poisoned stored metadata must NEVER crash or emit NaN scores. */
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

            /* NaN/Inf query must return 0 cleanly. */
            assert(rabitq_search_topk(codes1, fac, pm, i8, NULL, NULL, n, dim, 1, q_bad, centroid, -1, 0, 0, 2, 16, 10, out_idx, out_sc, NULL) == 0);
            assert(rabitq_search_packed_topk(packed1, fac, pm, NULL, NULL, NULL, i8, NULL, NULL, n, dim, 1, q_bad, centroid, NULL, 0, -1, 0, 0, 2, 16, 10, out_idx, out_sc, NULL) == 0);

            /* IVF search with poisoned factors, proj_mu, and centroids. */
            uint64_t loff[3] = {0u, (uint64_t)(n / 2u), (uint64_t)n};
            size_t b0 = ((size_t)loff[1] + 15u) / 16u;
            size_t b1 = ((size_t)(loff[2] - loff[1]) + 15u) / 16u;
            uint64_t pboff[3] = {0u, (uint64_t)(b0 * bpv2 * 16u), (uint64_t)((b0 + b1) * bpv2 * 16u)};
            uint8_t *ivf_pk = (uint8_t *)calloc((b0 + b1) * bpv2 * 16u + 16u, 1u);
            float *ivf_c = (float *)calloc(2u * dim, sizeof(float));
            int64_t *oids = (int64_t *)calloc(n, sizeof(int64_t));
            for (size_t j = 0; j < dim; j++) ivf_c[j] = next_unit_f32();
            fill_adversarial_floats(ivf_c + dim, dim); /* Second centroid poisoned with NaN/Inf. */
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

int main(void) {
    test_null_and_overflow_guards();
    test_nan_inf_and_edge_sizes();
    printf("ASan/UBSan adversarial security harness: ALL PASSED\n");
    return 0;
}
