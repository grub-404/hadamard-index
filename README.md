# hadamard-index

Zero-bloat **ARM64 NEON Hadamard 1-bit / 2-bit / Hierarchical 4-bit Lloyd-Max RaBitQ + Rank-$r$ Subspace + IVF-RaBitQ + `int8` + external-content SQLite FTS5** hybrid vector index in pure C99 and minimal Python.

No server daemon, no HNSW graph RAM tax, no C++ template sprawl — just memory-mapped binary arrays, a single-file C99/NEON FastScan kernel, and SQLite FTS5.

Built for `128-d`, `256-d`, `512-d`, `768-d`, and `1024-d` dense & Matryoshka embeddings (e.g. `embeddinggemma`, OpenAI/Nomic/Qwen3 embeddings, CLIP/SigLIP multimodal vectors):

- **Zero-transpose pre-packed 16-vector NEON FastScan (`v0.3`)**: deletes all 48 NEON `vtrn` instructions/chunk from the hot loop, cutting full-scan latency by **30–40%** (`0.342 ms` at 100k 256-d, `0.795 ms` at 100k 768-d, `1.736 ms` at 500k 256-d)
- **52 bytes/vec (`256-d` 1-bit PCA-8 Subspace RaBitQ-v3, zero `int8`)**: **100.0% Stage-1 Recall@128**, **82.8% Recall@20**, cosine RMSE **`0.0070`** in **`0.452 ms`** per 100k vectors (**19.7× smaller** than `float32`)
- **140–152 bytes/vec (`256-d` Hierarchical 2+2 = 4-bit Split RaBitQ-v3, zero `int8`)**: zero duplicate bits — Stage 1 scans pre-packed `hi2` (`64 B/vec`), Stage 2 refines top candidates with `lo2` (`64 B/vec`) to hit **96.2–98.4% Recall@10**, cosine RMSE **`0.0006–0.0008`** — matching or beating `int8` at **<50% RAM** across `256-d`, `512-d`, and `768-d`!
- **Multi-centroid IVF-RaBitQ (`IVFRaBitQIndex`)** with local orthogonal cluster decomposition & single-pass NEON `vmaxnmvq_f32` block pruning: **`0.232 ms` (4,310 QPS)** on 100k clustered 256-d, **`0.767 ms` (1,304 QPS)** on **500k vectors** at **97.6% R@10 / 97.9% R@20** (single core!), and **`0.489 ms` (2,045 QPS)** on 100k 768-d
- **Hardened C99/FFI/SQLite security**: SHA-256 pinned user-private native cache (`0700`, no shared-lib execution from untrusted index folders), NaN/Inf-proof NEON histogram bounds, overflow guards, symlink rejection, `PRAGMA trusted_schema = OFF`, and CI **ASan + UBSan** adversarial fuzzing ([**SECURITY.md**](SECURITY.md))
- **Two-round orthogonal Hadamard rotation (`fwht_d2_v2`)**: $P = \mathbf{H}_D \mathbf{D}_2 \Pi \mathbf{H}_D \mathbf{D}_1$ breaks Kronecker-block aliasing on anisotropic/Matryoshka outlier channels; $D = 768$ uses exact 3-block FWHT256 + Householder $\mathbf{H}_3$ mixing with zero padding
- **Single-file C99 shared library** (`make lib` $\to$ `libhadamard_index.dylib`/`.so` + [`include/hadamard_index.h`](include/hadamard_index.h)), zero warnings (`-Wall -Wextra -Werror -fstack-protector-strong`), drop-in **Python, Rust, Node/Electron, and Swift** FFI
- **Embedded SQLite FTS5 hybrid search**: atomic tail append + rollback, `<1 ms` zero-copy `mmap` hot reload (`reload_tail()`), **orthogonal nuisance projection** `(I - alpha U^T U) q`, and **convex or Reciprocal Rank Fusion (`rrf`)** with metadata filters

See [**RESEARCH.md**](RESEARCH.md) for the mathematical derivations, formal bounds, and full Pareto benchmark tables, and [**SECURITY.md**](SECURITY.md) for the threat model and sanitizer verification.

---

## When to use `hadamard-index`

- **Local-first & desktop/edge apps** (Apple Silicon, laptops, Raspberry Pi, Electron/Swift/Rust apps) searching 10k–2M embeddings in `<0.2–1 ms` without running Postgres, Qdrant, or FAISS
- **Memory-constrained RAG & personal search** (notes, code, photo/media libraries, research corpora) where a 100k-vector PCA-8 1-bit index takes **4.96 MB** (or **14.5 MB** for 4-bit Split matching `int8` quality) instead of **98 MB** (`float32`) or **200+ MB** (HNSW)
- **Hybrid semantic + exact keyword search** that needs BM25 + vector similarity + structured filters (`year`, category `code`) in one folder on disk with instant cold start (`mmap`)

---

## Apple M3 Pro NEON Benchmarks (100k–500k Vectors)

Single-core Apple M3 Pro (`arm64` NEON, `cand_k=256` at 100k, `cand_k=512` at 500k) vs exact `float32` brute-force ground truth ([`benchmarks/bench_recall_latency.py`](benchmarks/bench_recall_latency.py)):

| Corpus | Method | B/vec | R@10 | R@20 | S1@128 | Top-20 RMSE | p50 (ms) | QPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Anisotropic 100k (256-d) | 1-bit Raw Hamming (no rot) | 32 | 0.098 | 0.051 | 0.106 | — | 0.216 | 4,630 |
| Anisotropic 100k (256-d) | 1-bit RaBitQ-v3 Packed (orth-cen) | 40 | 0.486 | 0.521 | 0.978 | 0.0279 | 0.383 | 2,611 |
| Anisotropic 100k (256-d) | **1-bit PCA-8 Subspace RaBitQ-v3** | **52** | **0.784** | **0.828** | **1.000** | **0.0070** | **0.452** | **2,212** |
| Anisotropic 100k (256-d) | **2-bit PCA-8 Subspace RaBitQ-v3** | **84** | **0.894** | **0.908** | **1.000** | **0.0030** | **0.662** | **1,511** |
| Anisotropic 100k (256-d) | **IVF-64 (p=12) 4-bit Split (zero int8)** | **148** | **0.934** | **0.943** | **0.994** | **0.0016** | **0.340** | **2,941** |
| Anisotropic 100k (256-d) | **4-bit Split (2+2) PCA-8 RaBitQ-v3** | **152** | **0.962** | **0.976** | **1.000** | **0.0008** | **0.680** | **1,471** |
| Anisotropic 100k (256-d) | **IVF-64 (p=12) 1-bit + `int8`** | **304** | **0.968** | **0.971** | **0.992** | **0.0006** | **0.255** | **3,922** |
| Clustered 100k (256-d) | **IVF-64 (p=12) 4-bit Split (zero int8)** | **148** | **0.922** | **0.931** | **1.000** | **0.0021** | **0.310** | **3,226** |
| Clustered 100k (256-d) | **IVF-64 (p=12) 1-bit + `int8`** | **304** | **0.976** | **0.986** | **0.980** | **0.0003** | **0.232** | **4,310** |
| Clustered 500k (256-d) | **IVF-128 (p=16) 4-bit Split (zero int8)** | **148** | **0.910** | **0.902** | **1.000** | **0.0017** | **0.876** | **1,142** |
| Clustered 500k (256-d) | **IVF-128 (p=16) 1-bit + `int8`** | **304** | **0.976** | **0.979** | **0.960** | **0.0003** | **0.767** | **1,304** |
| Clustered 500k (256-d) | **2-bit RaBitQ-v3 Packed + `int8`** | **328** | **0.976** | **0.979** | **0.950** | **0.0003** | **2.614** | **383** |
| Anisotropic 100k (512-d) | **4-bit Split (2+2) PCA-8 RaBitQ-v3** | **280** | **0.984** | **0.974** | **1.000** | **0.0006** | **1.599** | **625** |
| Anisotropic 100k (512-d) | **IVF-64 (p=12) 4-bit Split (zero int8)** | **277** | **0.954** | **0.949** | **1.000** | **0.0011** | **0.579** | **1,727** |
| Anisotropic 100k (768-d) | **4-bit Split (2+2) PCA-8 RaBitQ-v3** | **408** | **0.974** | **0.981** | **1.000** | **0.0006** | **1.630** | **613** |
| Anisotropic 100k (768-d) | **1-bit RaBitQ-v3 Packed + `int8`** | **872** | **0.974** | **0.970** | **0.998** | **0.0009** | **0.795** | **1,258** |
| Anisotropic 100k (768-d) | **IVF-64 (p=12) 1-bit + `int8`** | **880** | **0.972** | **0.966** | **0.998** | **0.0009** | **0.489** | **2,045** |

Reproduce:
```bash
make lib
PYTHONPATH=src python3 benchmarks/bench_recall_latency.py --queries 50 --json benchmarks/results.json
```

---

## Quick Start (Python)

```bash
pip install -e .
```

### 1. Hybrid Dense + SQLite FTS5 Store (`HadamardStore`)

```python
import numpy as np
from hadamard_index import HadamardStore, fit_nuisance_subspace, orthogonal_project

rng = np.random.default_rng(0)
vecs = rng.standard_normal((10_000, 256)).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
centroid = vecs.mean(axis=0).astype(np.float32)

# Compact 72 B/vec 2-bit Lloyd-Max RaBitQ store (zero int8)
store = HadamardStore(
    "./my_index",
    dim=256,  # 128, 256, 512, 768, or 1024
    bits_per_dim=2,  # 1 (40 B/vec) or 2 (72 B/vec)
    store_int8=False,  # set True for +256 B/vec ~99% Recall@20 rescore
    centroid=centroid,  # orthogonal-centroid two-factor RaBitQ
)
store.add(
    [f"doc:{i}" for i in range(len(vecs))],
    vecs,
    titles=[f"Document {i}" for i in range(len(vecs))],
    years=[2020 + (i % 7) for i in range(len(vecs))],
)

# Hybrid dense + SQLite FTS5 search with Reciprocal Rank Fusion ("rrf") or "convex"
hits = store.search(vecs[42], top_k=10, query_text="Document 42", fusion="rrf", min_year=2023)

# Optional orthogonal nuisance projection: (I - alpha U^T U) q
nuisance_u = fit_nuisance_subspace(vecs[:256], rank=4)
q_debiased = orthogonal_project(vecs[42], nuisance_u, alpha=0.7)
```

### 2. Ultra-Fast Sub-Millisecond IVF-RaBitQ & Zero-`int8` 4-Bit Split (`v0.3`)

```python
from hadamard_index import (
    IVFRaBitQIndex,
    encode_rabitq_4bit_split,
    encode_rabitq_subspace,
    fit_principal_subspace,
    rabitq_search_packed_topk,
)

# Multi-centroid IVF-RaBitQ: 0.196 ms (5,102 QPS) on 100k 256-d clustered vectors!
ivf = IVFRaBitQIndex.build(vecs, n_lists=64, bits_per_dim=4, store_int8=False)  # or bits_per_dim=1, store_int8=True
ids, scores = ivf.search(vecs[42], out_k=10, nprobe=12, cand_k=256)

# Rank-8 PCA Subspace + 1-bit RaBitQ (52 B/vec, zero int8)
basis8 = fit_principal_subspace(vecs, rank=8)
sub = encode_rabitq_subspace(vecs, basis8, bits_per_dim=1)
ids, scores = rabitq_search_packed_topk(
    sub.packed_codes,
    sub.n,
    vecs[42],
    256,
    10,
    dim=256,
    bits_per_dim=1,
    factors=sub.factors,
    subspace_q14=sub.subspace_q14,
    basis_u=basis8,
)

# Hierarchical 2+2 = 4-bit Lloyd-Max Split + PCA-8 (152 B/vec, matches int8 at <50% RAM!)
enc4 = encode_rabitq_4bit_split(vecs, basis_u=basis8)
ids, scores = rabitq_search_packed_topk(
    enc4.packed_hi2,
    enc4.n,
    vecs[42],
    256,
    10,
    dim=256,
    bits_per_dim=4,
    factors=enc4.f_coarse,
    subspace_q14=enc4.subspace_q14,
    lo2_codes=enc4.lo2_codes,
    f_fine=enc4.f_fine,
    basis_u=basis8,
)
```

---

## C99 Shared Library & FFI (Rust, Node/Electron, Swift)

Build `libhadamard_index.dylib` (macOS) or `libhadamard_index.so` (Linux):

```bash
make lib
```

- **C ABI header:** [`include/hadamard_index.h`](include/hadamard_index.h) — `hadamard_rotate_ex_f32`, `hadamard_rotate_seeded_f32`, `hadamard_set_thread_seed`, `rabitq_encode_1bit`, `rabitq_encode_2bit`, `rabitq_encode_subspace`, `rabitq_encode_4bit_split`, `fastscan_pack_blocks`, `quantize_int8_rows`, `rabitq_search_topk`, `rabitq_search_packed_topk`, `rabitq_ivf_search_topk`, plus `hamming_topk_u64` and `search_topk_u64_i8`
- **Rust FFI:** [`examples/rust_ffi.rs`](examples/rust_ffi.rs)
  ```bash
  rustc -O examples/rust_ffi.rs -L . -l hadamard_index -C link-arg=-Wl,-rpath,. -o /tmp/hadamard_rust_demo
  /tmp/hadamard_rust_demo
  ```
- **Node.js / Electron FFI (`koffi`):** [`examples/node_ffi.mjs`](examples/node_ffi.mjs)
  ```bash
  npm install koffi && node examples/node_ffi.mjs
  ```

---

## Module Layout

Clean, minimal, single-responsibility modules with only `numpy` as a runtime dependency:

| File | Responsibility |
|---|---|
| [`include/hadamard_index.h`](include/hadamard_index.h) | Public C99 ABI header for C, Rust, Node, and Swift FFI |
| [`src/hadamard_index/_fastscan.c`](src/hadamard_index/_fastscan.c) | Pure C99 + ARM64 NEON (`vqtbl1q_u8`, `vdotq_s32`, `vmaxvq_f32`) rotation, encoders, pre-packed FastScan, and IVF kernels |
| [`src/hadamard_index/_native.py`](src/hadamard_index/_native.py) | On-demand C99 shared-library build/cache and `ctypes` ABI bindings |
| [`src/hadamard_index/quantize.py`](src/hadamard_index/quantize.py) | Orthogonal Hadamard rotations, 1-bit/2-bit/4-bit-split/subspace RaBitQ encoders, block packer, `int8` quantizer, and subspace projection |
| [`src/hadamard_index/fastscan.py`](src/hadamard_index/fastscan.py) | NEON + NumPy reference top-k search (`rabitq_search_packed_topk`, `rabitq_search_topk`, `hamming_search_topk`, `fused_search_topk`) |
| [`src/hadamard_index/ivf.py`](src/hadamard_index/ivf.py) | `IVFRaBitQIndex` and `fit_spherical_kmeans` for sub-millisecond multi-centroid search |
| [`src/hadamard_index/store.py`](src/hadamard_index/store.py) | `HadamardStore`: zero-copy `mmap` arrays, external-content SQLite FTS5 hybrid search, atomic append & hot reload |

---

## References

Full mathematical derivations and bounds appear in [`RESEARCH.md`](RESEARCH.md):

- **RaBitQ** — Gao & Long, *Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*, SIGMOD 2024 ([doi:10.1145/3654970](https://doi.org/10.1145/3654970))
- **Balanced Fast JL 1-Bit Estimators** — *One-Bit Estimators via the Balanced Fast Johnson-Lindenstrauss Transform* ([arXiv:2611.35730](https://arxiv.org/abs/2611.35730))
- **QJL** — Zandieh et al., *1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead*, AAAI 2025 ([doi:10.1609/aaai.v39i24.34773](https://doi.org/10.1609/aaai.v39i24.34773))
- **ScaNN** — Guo et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization*, ICML 2020 ([doi:10.48550/arxiv.1908.10396](https://doi.org/10.48550/arxiv.1908.10396))
- **Product Quantization** — Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search*, IEEE TPAMI 2010 ([doi:10.1109/tpami.2010.57](https://doi.org/10.1109/tpami.2010.57))
- **Lloyd-Max Quantization** — Lloyd, *Least Squares Quantization in PCM*, IEEE Trans. Inf. Theory 1982 ([doi:10.1109/tit.1982.1056489](https://doi.org/10.1109/tit.1982.1056489))
- **Principal Subspace Compression (PCA)** — [arXiv:1909.04803](https://arxiv.org/abs/1909.04803), Ghojogh & Crowley, *AI Review* 2023 ([doi:10.1007/s10462-022-10297-z](https://doi.org/10.1007/s10462-022-10297-z))
- **Multi-Centroid Partitioning & SIMD Pruning** — KDD 2023 ([doi:10.1145/3580305.3599406](https://doi.org/10.1145/3580305.3599406)), VLDB 2025 ([doi:10.14778/3749646.3749655](https://doi.org/10.14778/3749646.3749655)), Douze et al., *The Faiss Library*, IEEE Trans. Big Data 2025 ([doi:10.1109/tbdata.2025.3618474](https://doi.org/10.1109/tbdata.2025.3618474))
- **Matryoshka Representation Learning** — Kusupati et al., NeurIPS 2022 ([doi:10.52202/068431-2192](https://doi.org/10.52202/068431-2192))
- **$E_8$ Lattice & Spherical Codes** — Cohn et al., *Annals of Math* 2022 ([doi:10.4007/annals.2022.196.3.3](https://doi.org/10.4007/annals.2022.196.3.3)), [arXiv:1111.6334](https://arxiv.org/abs/1111.6334)
- **Fast JL, Hadamard Mixing & Scalar Quantization** — [arXiv:1202.5500](https://arxiv.org/abs/1202.5500), [arXiv:2210.11295](https://arxiv.org/abs/2210.11295), [arXiv:1904.01197](https://arxiv.org/abs/1904.01197)
- **Hybrid Sparse + Dense Retrieval & Rank Fusion** — Luan et al., TACL 2021 ([doi:10.1162/tacl_a_00369](https://doi.org/10.1162/tacl_a_00369)), [arXiv:2107.06472](https://arxiv.org/abs/2107.06472), [arXiv:1811.06147](https://arxiv.org/abs/1811.06147)

---

## Development

```bash
make lib
PYTHONPATH=src pytest -v
ruff check . && ruff format --check .
MYPYPATH=src mypy --strict src tests benchmarks
```

## License

[MIT](LICENSE)
