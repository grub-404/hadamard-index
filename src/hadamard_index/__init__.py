"""hadamard-index: Matryoshka ARM64 NEON Hadamard 1-bit/2-bit RaBitQ + int8 + SQLite FTS5 vector store."""

from hadamard_index._native import load_native_lib, native_scan_available
from hadamard_index.fastscan import fused_search_topk, hamming_search_topk, rabitq_search_topk
from hadamard_index.quantize import (
    HADAMARD_ROTATION_TAG,
    HADAMARD_ROTATION_V2_TAG,
    LLOYD2_LEVELS,
    LLOYD2_THRESH,
    SUPPORTED_DIMS,
    RaBitQEncoded,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    fit_nuisance_subspace,
    fwht256_rotate,
    hadamard_rotate,
    orthogonal_project,
    pack_bits_256,
    quantize_int8,
    quantize_int8_256,
)
from hadamard_index.store import HadamardStore

__all__ = [
    "HADAMARD_ROTATION_TAG",
    "HADAMARD_ROTATION_V2_TAG",
    "LLOYD2_LEVELS",
    "LLOYD2_THRESH",
    "SUPPORTED_DIMS",
    "HadamardStore",
    "RaBitQEncoded",
    "encode_rabitq_1bit",
    "encode_rabitq_2bit",
    "fit_nuisance_subspace",
    "fused_search_topk",
    "fwht256_rotate",
    "hadamard_rotate",
    "hamming_search_topk",
    "load_native_lib",
    "native_scan_available",
    "orthogonal_project",
    "pack_bits_256",
    "quantize_int8",
    "quantize_int8_256",
    "rabitq_search_topk",
]
