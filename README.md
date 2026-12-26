# hadamard-index

Zero-bloat **ARM64 NEON Hadamard 1-bit / 2-bit Lloyd-Max RaBitQ + `int8` + external-content SQLite FTS5** hybrid vector index in pure C99 and minimal Python.

No server daemon, no HNSW graph RAM tax, no C++ template sprawl — just memory-mapped binary arrays, a single-file C99/NEON FastScan kernel, and SQLite FTS5.

Built for `128-d`, `256-d`, `512-d`, `768-d`, and `1024-d` dense & Matryoshka embeddings (e.g. `embeddinggemma`, OpenAI/Nomic/Qwen3 embeddings, CLIP/SigLIP multimodal vectors):

- **40 bytes/vec** (`256-d` 1-bit RaBitQ-v2, orthogonal centroid): **98.6% Stage-1 Recall@128** in **`0.40 ms`** per 100k vectors on Apple M3 Pro (zero `int8` needed)
- **72 bytes/vec** (`256-d` 2-bit Lloyd-Max RaBitQ-v2, zero `int8`): **100.0% Stage-1 Recall@128**, cosine RMSE **`0.0104`** in **`0.64 ms`** per 100k vectors (**14.2× smaller** than `float32`)
- **296–328 bytes/vec** (`256-d` RaBitQ-v2 + NEON `vdotq_s32` `int8` rescore): **97.4–99.0% Recall@20**, cosine RMSE **`0.0003–0.0006`** in **`0.41–0.65 ms`** per 100k vectors (**`<3.0 ms`** for **500k vectors** on a single core)
- **Two-round orthogonal Hadamard rotation (`fwht_d2_v2`)**: $P = \mathbf{H}_D \mathbf{D}_2 \Pi \mathbf{H}_D \mathbf{D}_1$ breaks Kronecker-block aliasing on anisotropic/Matryoshka outlier channels; $D = 768$ uses exact 3-block FWHT256 + Householder $\mathbf{H}_3$ mixing with zero padding
- **Single-file C99 shared library** (`make lib` $\to$ `libhadamard_index.dylib`/`.so` + [`include/hadamard_index.h`](include/hadamard_index.h)), zero warnings (`-Wall -Wextra -Werror`), drop-in **Python, Rust, Node/Electron, and Swift** FFI
- **Embedded SQLite FTS5 hybrid search**: atomic tail append + rollback, `<1 ms` zero-copy `mmap` hot reload (`reload_tail()`), **orthogonal nuisance projection** `(I - alpha U^T U) q`, and **convex or Reciprocal Rank Fusion (`rrf`)** with metadata filters

See [**RESEARCH.md**](RESEARCH.md) for the mathematical derivations, formal bounds, and full Pareto benchmark tables.

---

## When to use `hadamard-index`

- **Local-first & desktop/edge apps** (Apple Silicon, laptops, Raspberry Pi, Electron/Swift/Rust apps) searching 10k–2M embeddings in `<1–5 ms` without running Postgres, Qdrant, or FAISS
- **Memory-constrained RAG & personal search** (notes, code, photo/media libraries, research corpora) where a 100k-vector 2-bit index takes **6.9 MB** instead of **98 MB** (`float32`) or **200+ MB** (HNSW)
- **Hybrid semantic + exact keyword search** that needs BM25 + vector similarity + structured filters (`year`, category `code`) in one folder on disk with instant cold start (`mmap`)

---

## Apple M3 Pro NEON Benchmarks (100k–500k Vectors)

Single-core Apple M3 Pro (`arm64` NEON, `cand_k=256` at 100k, `cand_k=512` at 500k) vs exact `float32` brute-force ground truth ([`benchmarks/bench_recall_latency.py`](benchmarks/bench_recall_latency.py)):

| Corpus | Method | B/vec | R@10 | R@20 | S1@128 | Top-20 RMSE | p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Anisotropic 100k (256-d) | 1-bit Raw Hamming (no rot) | 32 | 0.098 | 0.051 | 0.106 | — | 0.182 |
| Anisotropic 100k (256-d) | 1-bit FWHT-v1 Asym LUT | 32 | 0.314 | 0.334 | 0.850 | 0.0794 | 0.371 |
| Anisotropic 100k (256-d) | **1-bit RaBitQ-v2 (orth-centroid)** | **40** | **0.474** | **0.510** | **0.986** | **0.0275** | **0.401** |
| Anisotropic 100k (256-d) | **2-bit Lloyd-Max RaBitQ-v2 (orth-cen)** | **72** | **0.682** | **0.738** | **1.000** | **0.0104** | **0.638** |
| Anisotropic 100k (256-d) | **1-bit RaBitQ-v2 (orth-cen) + `int8`** | **296** | **0.968** | **0.974** | **0.986** | **0.0006** | **0.407** |
| Clustered 100k (256-d) | **2-bit RaBitQ-v2 (orth-cen) + `int8`** | **328** | **0.980** | **0.990** | **0.998** | **0.0003** | **0.648** |
| Clustered 500k (256-d) | **2-bit RaBitQ-v2 (orth-cen) + `int8`** | **328** | **0.976** | **0.978** | **0.970** | **0.0003** | **2.975** |
| Anisotropic 100k (512-d) | **1-bit RaBitQ-v2 (orth-cen) + `int8`** | **584** | **0.976** | **0.974** | **0.998** | **0.0008** | **0.659** |
| Anisotropic 100k (768-d) | **2-bit Lloyd-Max RaBitQ-v2 (orth-cen)** | **200** | **0.794** | **0.824** | **1.000** | **0.0062** | **1.833** |
| Anisotropic 100k (768-d) | **1-bit RaBitQ-v2 (orth-cen) + `int8`** | **872** | **0.974** | **0.970** | **1.000** | **0.0009** | **0.967** |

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

---

## C99 Shared Library & FFI (Rust, Node/Electron, Swift)

Build `libhadamard_index.dylib` (macOS) or `libhadamard_index.so` (Linux):

```bash
make lib
```

- **C ABI header:** [`include/hadamard_index.h`](include/hadamard_index.h) — `hadamard_rotate_ex_f32`, `rabitq_encode_1bit`, `rabitq_encode_2bit`, `quantize_int8_rows`, `rabitq_search_topk`, plus `hamming_topk_u64` and `search_topk_u64_i8`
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
| [`src/hadamard_index/_fastscan.c`](src/hadamard_index/_fastscan.c) | Pure C99 + ARM64 NEON (`vqtbl1q_u8`, `vdotq_s32`) rotation, RaBitQ encoder, and FastScan kernel |
| [`src/hadamard_index/_native.py`](src/hadamard_index/_native.py) | On-demand C99 shared-library build/cache and `ctypes` ABI bindings |
| [`src/hadamard_index/quantize.py`](src/hadamard_index/quantize.py) | Orthogonal Hadamard rotations, 1-bit/2-bit Lloyd-Max RaBitQ encoders, `int8` quantizer, and subspace projection |
| [`src/hadamard_index/fastscan.py`](src/hadamard_index/fastscan.py) | NEON + NumPy reference top-k search (`rabitq_search_topk`, `hamming_search_topk`, `fused_search_topk`) |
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
- **Matryoshka Representation Learning** — Kusupati et al., NeurIPS 2022 ([doi:10.52202/068431-2192](https://doi.org/10.52202/068431-2192))
- **Faiss** — Douze et al., *The Faiss Library*, IEEE Trans. Big Data 2025 ([doi:10.1109/tbdata.2025.3618474](https://doi.org/10.1109/tbdata.2025.3618474))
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
