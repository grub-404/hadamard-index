#ifndef HADAMARD_INDEX_H
#define HADAMARD_INDEX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Supported Matryoshka dimensions: 128, 256, 512, 768, 1024.
 *
 * Rotation modes (use_hadamard):
 *   0: none (identity)
 *   1: fwht_d_v1  -- single-round H_d * D (legacy v0.1 compatible at dim=256)
 *   2: fwht_d2_v2 -- 2-round orthogonal H_d * D_2 * Pi * H_d * D_1 (breaks
 *                    Kronecker-block aliasing on anisotropic/Matryoshka vectors;
 *                    dim=768 uses 2-round block-FWHT256 + Householder H_3).
 */

/* Legacy 1-round orthogonal Hadamard rotation (equivalent to mode=1). */
int hadamard_rotate_f32(const float *in, float *out, size_t dim);

/* Mode-selectable exact orthogonal Hadamard rotation (mode=0, 1, or 2). */
int hadamard_rotate_ex_f32(const float *in, float *out, size_t dim, int mode);

/* Encode n vectors of dimension dim into 1-bit RaBitQ codes (dim/8 bytes/vec).
 * - centroid == NULL: uncentered; r_i = x_unit, f_i = 1 / ||P x_unit||_1.
 * - centroid != NULL: orthogonal centroid decomposition along u = centroid/||centroid||:
 *     a_i = <x_unit, u>, r_i = x_unit - a_i * u (orthogonal to u, ||r_i||^2 = 1 - a_i^2 <= 1),
 *     f_i = ||r_i||_2^2 / ||P r_i||_1.
 * out_factors and out_proj_mu may be NULL. Returns 0 on success, -1 on error. */
int rabitq_encode_1bit(
    const float *vecs,
    size_t n,
    size_t dim,
    const float *centroid,
    int use_hadamard,
    uint8_t *out_bits,
    float *out_factors,
    float *out_proj_mu
);

/* Encode n vectors of dimension dim into 2-bit Lloyd-Max Gaussian RaBitQ codes
 * (dim/4 bytes/vec, 4 dims/byte little-endian) with orthogonal centroid decomposition.
 * out_factors and out_proj_mu may be NULL. Returns 0 on success, -1 on error. */
int rabitq_encode_2bit(
    const float *vecs,
    size_t n,
    size_t dim,
    const float *centroid,
    int use_hadamard,
    uint8_t *out_codes,
    float *out_factors,
    float *out_proj_mu
);

/* Symmetric per-row int8 quantization of n vectors of dimension dim.
 * out_scales may be NULL. Returns 0 on success, -1 on error. */
int quantize_int8_rows(
    const float *vecs,
    size_t n,
    size_t dim,
    int8_t *out_i8,
    float *out_scales
);

/* Generalized ARM64 NEON / C99 multi-dim (128/256/512/768/1024) 1-bit or 2-bit
 * RaBitQ FastScan with optional orthogonal centroid decomposition, optional
 * Stage-2 int8 rescore, and optional metadata filters.
 *
 * - factors == NULL: uncalibrated asymmetric LUT scan.
 * - factors != NULL: unbiased RaBitQ-calibrated cosine estimation in Stage 1:
 *     est_i = proj_mu[i] * <q_unit, u> + factors[i] * <code_i, P q_perp>
 *   where u = centroid / ||centroid|| and q_perp = q_unit - <q_unit, u> * u
 *   (when centroid != NULL && proj_mu != NULL; otherwise proj_mu term is 0).
 * - int8_vecs == NULL: pure quantized Stage-1 + exact-code Stage-1.5 rescore.
 * - int8_vecs != NULL: Stage-2 NEON vdotq_s32 int8 cosine rescore over cand_k.
 */
size_t rabitq_search_topk(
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
);

/* Legacy v0.1 256-d C ABI (preserved 100% backward compatible). */
size_t hamming_topk_u64(
    const uint8_t *bits,
    const uint8_t *codes,
    size_t n,
    const uint8_t *query,
    int filter_mode,
    size_t k,
    int64_t *out_idx,
    uint16_t *out_dist,
    uint16_t *scratch
);

size_t search_topk_u64_i8(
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
    int hadamard,
    size_t cand_k,
    size_t out_k,
    int64_t *out_idx,
    float *out_cos,
    uint16_t *scratch
);

#ifdef __cplusplus
}
#endif

#endif
