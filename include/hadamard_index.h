#ifndef HADAMARD_INDEX_H
#define HADAMARD_INDEX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HI_DEFAULT_ROTATION_SEED 0x484144414D415244ULL

uint64_t hadamard_set_thread_seed(uint64_t seed);
uint64_t hadamard_get_thread_seed(void);

int hadamard_rotate_f32(const float *in, float *out, size_t dim);

int hadamard_rotate_ex_f32(const float *in, float *out, size_t dim, int mode);

int hadamard_rotate_seeded_f32(const float *in, float *out, size_t dim, int mode, uint64_t seed);

int fastscan_pack_blocks(
    const uint8_t *codes,
    size_t n,
    size_t bytes_per_vec,
    uint8_t *out_packed
);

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

int quantize_int8_rows(
    const float *vecs,
    size_t n,
    size_t dim,
    int8_t *out_i8,
    float *out_scales
);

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

size_t rabitq_search_packed_filtered_topk(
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
);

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
