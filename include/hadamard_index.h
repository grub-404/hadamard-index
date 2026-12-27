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

/* Default SplitMix64 seed ("HADAMARD") used when seed == 0. */
#define HI_DEFAULT_ROTATION_SEED 0x484144414D415244ULL

/* Set/get the calling thread's SplitMix64 rotation seed used by all C API functions
 * that do not take an explicit seed parameter. Passing seed == 0 resets to
 * HI_DEFAULT_ROTATION_SEED. Returns the previous thread-local seed. */
uint64_t hadamard_set_thread_seed(uint64_t seed);
uint64_t hadamard_get_thread_seed(void);

/* Legacy 1-round orthogonal Hadamard rotation (equivalent to mode=1). */
int hadamard_rotate_f32(const float *in, float *out, size_t dim);

/* Mode-selectable exact orthogonal Hadamard rotation (mode=0, 1, or 2). */
int hadamard_rotate_ex_f32(const float *in, float *out, size_t dim, int mode);

/* Mode-selectable Hadamard rotation with an explicit SplitMix64 seed (0 -> default). */
int hadamard_rotate_seeded_f32(const float *in, float *out, size_t dim, int mode, uint64_t seed);

/* Pre-transpose row-major codes[n, bytes_per_vec] into 16-vector SIMD FastScan blocks:
 *   out_packed[blk * bytes_per_vec * 16 + b * 16 + lane] = codes[(blk*16+lane) * bytes_per_vec + b]
 * out_packed must hold ((n + 15) / 16) * 16 * bytes_per_vec bytes.
 * Returns 0 on success, -1 on error. */
int fastscan_pack_blocks(
    const uint8_t *codes,
    size_t n,
    size_t bytes_per_vec,
    uint8_t *out_packed
);

/* Encode n vectors of dimension dim into 1-bit RaBitQ codes (dim/8 bytes/vec). */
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

/* Encode n vectors of dimension dim into 2-bit Lloyd-Max Gaussian RaBitQ codes (dim/4 bytes/vec). */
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

/* Encode n vectors with rank-r orthonormal subspace U[r, dim] (1 <= r <= 32) + residual RaBitQ.
 * - out_subspace_q14: n * r int16_t values storing round(clamp(<x_unit, u_k>, -1, 1) * 16383).
 * - out_codes: n * (dim/8 for 1-bit, dim/4 for 2-bit) row-major codes of rotated residual r = x - U^T (U x).
 * - out_factors: n float32 unbiased RaBitQ rescaling factors for the orthogonal residual.
 * Returns 0 on success, -1 on error. */
int rabitq_encode_subspace(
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
);

/* Encode n vectors into Hierarchical 2+2 = 4-bit Lloyd-Max Bit-Plane RaBitQ (zero duplicate bits).
 * - out_hi2: n * (dim/4) uint8 top-2-bit coarse codes (for Stage-1 FastScan).
 * - out_lo2: n * (dim/4) uint8 bottom-2-bit refinement codes (for Stage-2 rescore).
 * - out_f_coarse, out_f_fine: n float32 RaBitQ factors for Stage-1 and Stage-2.
 * - out_proj_mu: optional n float32 centroid projections (if centroid != NULL).
 * - out_subspace_q14: optional n * rank int16_t subspace projections (if basis_u != NULL && rank > 0).
 * Returns 0 on success, -1 on error. */
int rabitq_encode_4bit_split(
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
);

/* Symmetric per-row int8 quantization of n vectors of dimension dim. */
int quantize_int8_rows(
    const float *vecs,
    size_t n,
    size_t dim,
    int8_t *out_i8,
    float *out_scales
);

/* Generalized ARM64 NEON / C99 multi-dim (128..1024-d) 1-bit or 2-bit RaBitQ FastScan.
 * Row-major codes layout (v0.2 API, preserved 100% backward compatible). */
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

/* v0.3 Pre-Transposed FastScan + Optional Rank-r Subspace + Optional 4-Bit Split or int8 Rescore.
 *
 * - packed_codes: pre-transposed 16-vector FastScan blocks from fastscan_pack_blocks().
 * - bits_per_dim: 1 (1-bit), 2 (2-bit Lloyd-Max), or 4 (2+2 hierarchical 4-bit Lloyd-Max:
 *     Stage 1 scans packed_codes=hi2 using nested 2-bit centroids, Stage 2 refines with lo2_codes).
 * - basis_u / subspace_q14 / rank: optional rank-r orthogonal subspace (rank=0 if unused).
 * - centroid / proj_mu: optional rank-1 centroid (used when rank == 0).
 * - lo2_codes / f_fine: required when bits_per_dim == 4 for Stage-2 4-bit refinement (row-major).
 * - int8_vecs: optional Stage-2 int8 rescore (overrides Stage-1.5 / 4-bit rescore when non-NULL).
 */
size_t rabitq_search_packed_topk(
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
);

/* v0.3 Multi-Centroid IVF-RaBitQ Pre-Transposed FastScan Search.
 *
 * Searches only the top `nprobe` clusters out of `n_lists` spherical k-means partitions.
 * Each list c stores its vectors contiguously at [list_offsets[c], list_offsets[c+1]) in
 * reordered ID space (`orig_ids`), and its pre-transposed 16-vector FastScan blocks at
 * `packed_codes + list_packed_byte_offsets[c]`.
 *
 * - bits_per_dim: 1, 2, or 4 (4 = 2+2 hierarchical bit-plane split using lo2_codes & f_fine).
 * - int8_vecs: optional reordered int8 vectors (NULL => Stage-1.5 / 4-bit rescore).
 * - out_idx receives ORIGINAL vector IDs mapped via `orig_ids` (or reordered IDs if orig_ids == NULL).
 */
size_t rabitq_ivf_search_topk(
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
