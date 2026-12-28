# hadamard-index

Local-first **C99 (ARM64 NEON, WebAssembly SIMD128, x86_64 SSSE3)** vector index and **SQLite FTS5** hybrid store: 1-bit, 2-bit, and hierarchical 2+2 4-bit Lloyd-Max RaBitQ, Rank-$r$ PCA Subspace compression, `IVFRaBitQIndex`, general bitmap/bitmask/date filtering, and `int8` rescoring.

- **Single-file C99 SIMD core** ([`src/hadamard_index/_fastscan.c`](src/hadamard_index/_fastscan.c), zero C dependencies): identical 16-vector pre-packed block layout across **ARM64 NEON** (`vqtbl1q_u8`), **WebAssembly SIMD128** (`wasm_i8x16_swizzle`, `52 KB` `.wasm`), and **x86_64 SSSE3** (`_mm_shuffle_epi8`).
- **Python & Node.js / Serverless / Browser packages:**
  - Python: `numpy>=1.26` as the sole runtime dependency, with universal `py3-none-*` prebuilt wheels for macOS `arm64` and Linux `manylinux_2_28_x86_64` (SSSE3).
  - JavaScript ([`js/`](js/)): zero-dependency ESM wrapper + `52 KB` freestanding `hadamard_index.wasm` covering ARM Macs, x86_64 serverless servers, and browsers with one binary.
- **Two complementary Python APIs + general filters:**
  - `HadamardStore` — crash-safe, `mmap`-backed hybrid vector + SQLite FTS5 folder store with pre-packed 16-vector SIMD FastScan (`1`/`2`/`4`-bit split + optional `int8`), `delete()`, `add(..., on_duplicate="skip"|"update"|"error")`, general filters (`allow_bitmap`, 32-bit `type_bits`/`type_mask`, exact `int32` `dates`), `reload_tail()`, and `convex` or Reciprocal Rank Fusion (`rrf`).
  - `IVFRaBitQIndex` — multi-centroid IVF-RaBitQ index with `save()`/`load()` (`mmap`) and local orthogonal cluster decomposition for larger corpora.
- **Supported dimensions:** `128`, `256`, `512`, `768`, `1024` (dense and Matryoshka embeddings).
- **Hardened:** `SIGKILL`-safe commit watermark with automatic open-time file truncation, cross-process `flock`, `O_NOFOLLOW` symlink checks, `PRAGMA trusted_schema = OFF`, and CI ASan + UBSan ([**SECURITY.md**](SECURITY.md)).

---

## Real-Embedding Benchmarks vs. FAISS and `sqlite-vec`

**Dataset:** 99,000 real OpenAI `text-embedding-3-small` DBpedia Wikipedia embeddings + 100 held-out real queries (`Qdrant/dbpedia-entities-openai3-text-embedding-3-small-512-100K`, evaluated at Matryoshka `256-d` and full `512-d`).
**Setup:** Single-core Apple M3 Pro (`faiss.omp_set_num_threads(1)`), `gc.disable()`, 5 warmups, exact `float32` cosine ground truth ([`benchmarks/bench_real_baselines.py`](benchmarks/bench_real_baselines.py), [`benchmarks/results_real.json`](benchmarks/results_real.json)).

### 99k Real Embeddings — `256-d` (Matryoshka)

| Library | Method | B/vec | R@10 | R@20 | p50 (ms) | p95 (ms) | Build |
|---|---|---:|---:|---:|---:|---:|---:|
| **hadamard-index** | `IVF-128 (p=24)` 1-bit + `int8` | 304 | 0.967 | 0.965 | **0.364** | 0.468 | 2.83s |
| **hadamard-index** | `IVF-128 (p=24)` 4-bit Split (zero `int8`) | 149 | 0.915 | 0.927 | **0.456** | 0.558 | 2.74s |
| **hadamard-index** | `HadamardStore` 1-bit + `int8` (+SQLite) | 300 | **0.985** | 0.978 | **0.594** | 1.413 | 0.95s |
| **hadamard-index** | `HadamardStore` 4-bit Split (+SQLite) | 144 | 0.933 | 0.935 | 0.832 | 0.934 | 0.88s |
| **hadamard-index** | Flat 4-bit Split PCA-8 (zero `int8`) | 152 | 0.942 | 0.948 | 0.742 | 0.920 | 0.56s |
| **hadamard-index** | Flat 1-bit PCA-8 (zero `int8`) | 52 | 0.637 | 0.625 | 0.522 | 0.745 | 0.95s |
| FAISS 1.15.1 | `IndexIVFRaBitQFastScan` 1-bit (`p=24`) | 48 | 0.535 | 0.543 | **0.165** | 0.178 | 0.39s |
| FAISS 1.15.1 | `IndexIVFRaBitQFastScan` 4-bit (`p=24`) | 144 | 0.896 | 0.899 | 0.861 | 1.289 | 3.28s |
| FAISS 1.15.1 | `IndexIVFSQ8` (`128` lists, `p=24`) | 264 | 0.960 | 0.967 | 1.006 | 1.136 | 0.22s |
| FAISS 1.15.1 | `IndexFlatIP` (`float32` exact) | 1024 | 1.000 | 1.000 | 2.566 | 3.808 | 0.01s |
| `sqlite-vec` 0.1.9 | `vec0` `int8` | 256 | 0.990 | 0.990 | 28.778 | 28.943 | 0.40s |
| `sqlite-vec` 0.1.9 | `vec0` `float32` exact | 1024 | 1.000 | 1.000 | 30.992 | 31.535 | 0.85s |

### 99k Real Embeddings — `512-d`

| Library | Method | B/vec | R@10 | R@20 | p50 (ms) | p95 (ms) | Build |
|---|---|---:|---:|---:|---:|---:|---:|
| **hadamard-index** | `IVF-128 (p=24)` 1-bit + `int8` | 593 | 0.974 | 0.968 | **0.571** | 0.605 | 5.14s |
| **hadamard-index** | `IVF-128 (p=24)` 4-bit Split (zero `int8`) | 277 | 0.934 | 0.939 | **0.769** | 0.821 | 5.15s |
| **hadamard-index** | `HadamardStore` 1-bit + `int8` (+SQLite) | 588 | **0.998** | 0.996 | **0.800** | 1.070 | 1.47s |
| **hadamard-index** | `HadamardStore` 4-bit Split (+SQLite) | 272 | 0.943 | 0.958 | 1.256 | 1.438 | 1.39s |
| FAISS 1.15.1 | `IndexIVFRaBitQFastScan` 1-bit (`p=24`) | 80 | 0.674 | 0.678 | **0.273** | 0.297 | 0.79s |
| FAISS 1.15.1 | `IndexIVFRaBitQFastScan` 4-bit (`p=24`) | 272 | 0.923 | 0.921 | 1.138 | 1.728 | 6.93s |
| FAISS 1.15.1 | `IndexIVFSQ8` (`128` lists, `p=24`) | 520 | 0.974 | 0.969 | 1.981 | 2.246 | 0.37s |
| FAISS 1.15.1 | `IndexFlatIP` (`float32` exact) | 2048 | 1.000 | 1.000 | 4.401 | 5.183 | 0.03s |
| `sqlite-vec` 0.1.9 | `vec0` `int8` | 512 | 0.995 | 0.993 | 57.808 | 58.146 | 0.52s |

**Trade-offs at a glance:**
- At **high recall (`R@10 = 0.91–0.998`)**, `hadamard-index` is **1.5–1.9× faster** than FAISS `IndexIVFRaBitQFastScan 4-bit` (with slightly higher recall), **2.8–3.5× faster** than FAISS `IndexIVFSQ8`, and **48–72× faster** than `sqlite-vec` `vec0 int8` even when including SQLite metadata lookup in `HadamardStore`.
- **Where FAISS wins:** FAISS `IndexIVFRaBitQFastScan 1-bit` is faster (`0.165 ms` vs `0.456–0.522 ms`) if you only need low-recall (`~0.54–0.67`) 1-bit scans, and FAISS builds IVF indexes faster (`0.22–0.39s` in C++ vs `2.7–5.1s` in Python k-means).

---

## Synthetic Distribution Sensitivity (`100k`, `256-d`)

PCA subspace compression helps most on anisotropic neural spectra and gives almost no gain on isotropic random vectors. Synthetic benchmark (`benchmarks/bench_recall_latency.py`, smooth power-law anisotropic spectrum with no rank-8 spike, 100-cluster clustered set, and isotropic Gaussian; `cand_k=256`, Recall@10):

| Method | B/vec | Anisotropic | Clustered (100c) | Isotropic | p50 (ms) |
|---|---:|---:|---:|---:|---:|
| 1-bit RaBitQ Packed (orth-cen) | 40 | 0.410 | 0.370 | 0.264 | 0.395 |
| 1-bit PCA-8 Subspace RaBitQ | 52 | 0.622 | 0.410 | 0.284 | 0.477 |
| 2-bit PCA-8 Subspace RaBitQ | 84 | 0.806 | 0.636 | 0.532 | 0.657 |
| 4-bit Split (2+2) RaBitQ (orth-cen) | 140 | 0.892 | 0.856 | 0.838 | 0.642 |
| 4-bit Split (2+2) PCA-8 RaBitQ | 152 | 0.930 | 0.876 | 0.836 | 0.712 |
| 1-bit RaBitQ Packed + `int8` | 296 | 0.972 | 0.978 | 0.734 | 0.395 |
| 2-bit RaBitQ Packed + `int8` | 328 | 0.982 | 0.992 | 0.988 | 0.570 |

At **500k synthetic clustered `256-d`** (`100` clusters, `cand_k=512`), `IVF-128 (p=16) 1-bit + int8` (`304 B/vec`) reaches `R@10 = 0.978` in `0.536 ms` (`IVF-128 (p=16) 4-bit Split`, `148 B/vec`: `R@10 = 0.904` in `0.793 ms`). Full tables and derivations are in [**RESEARCH.md**](RESEARCH.md).

---

## Quick Start

```bash
pip install -e .
```

### 1. Crash-Safe Hybrid Vector + SQLite FTS5 Store (`HadamardStore`)

```python
import numpy as np
from hadamard_index import HadamardStore

rng = np.random.default_rng(0)
vecs = rng.standard_normal((10_000, 256)).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
centroid = vecs.mean(axis=0).astype(np.float32)

store = HadamardStore(
    "./my_index",
    dim=256,  # 128, 256, 512, 768, or 1024
    bits_per_dim=4,  # 1, 2, or 4 (hierarchical 2+2 split)
    store_int8=False,  # True adds +dim B/vec for ~0.98-0.998 R@10 rescore
    centroid=centroid,
)
store.add(
    [f"doc:{i}" for i in range(len(vecs))],
    vecs,
    titles=[f"Document {i}" for i in range(len(vecs))],
    years=[2020 + (i % 7) for i in range(len(vecs))],
    on_duplicate="skip",  # "skip" | "update" | "error"
)
hits = store.search(vecs[42], top_k=10, query_text="Document 42", fusion="rrf", min_year=2023)
store.delete(["doc:0"])
store.close()
```

### 2. Persistent Multi-Centroid IVF (`IVFRaBitQIndex`)

```python
from hadamard_index import IVFRaBitQIndex

ivf = IVFRaBitQIndex.build(vecs, n_lists=128, bits_per_dim=1, store_int8=True)
ivf.save("./my_ivf")
ivf.close()

reloaded = IVFRaBitQIndex.load("./my_ivf", mmap=True)
ids, scores = reloaded.search(vecs[42], out_k=10, nprobe=24, cand_k=256)
reloaded.close()
```

### 3. WebAssembly SIMD128 (Node.js / Serverless / Browser)

The 16-vector pre-packed block layout matches the 128-bit WebAssembly SIMD register width (`v128_t`), mapping ARM64 `vqtbl1q_u8` 1-to-1 onto `wasm_i8x16_swizzle`. On **50,239 `768-d` vectors (`top-200`, `candK=1024`)** in Node.js `v24` (M3 Pro), 1-bit packed + `int8` scans in **`0.86 ms` unfiltered / `0.61 ms` bitmask+date filtered** using **`41.6 MB`** (vs `154 MB` `float32`, **73% less memory**) from a **`52 KB`** zero-import `.wasm` binary:

```js
import { loadHadamardWasm, buildAllowBitmap } from "./js/index.mjs";

const hi = await loadHadamardWasm();
const enc = hi.encode1Bit(vectors, n, 768, { hadamard: 2 });
const packed = hi.packBlocks(enc.codes, n, 768 >> 3);
const { int8Vecs } = hi.quantizeInt8(vectors, n, 768);

const index = hi.createIndex({
  packedCodes: packed, n, dim: 768, bitsPerDim: 1,
  factors: enc.factors, int8Vecs, typeBits, dates, hadamard: 2,
});
const { indices, scores } = index.search(query, {
  candK: 512, outK: 200,
  typeMask: (1 << 0) | (1 << 2),
  minDate: 20240101, maxDate: 20251231,
  allowBitmap: buildAllowBitmap(n, allowedRows),
});
index.close();
```

### 4. C99 Shared Library, WASM Build & FFI (Rust, Node/Electron, Swift)

```bash
make lib   # -> libhadamard_index.dylib (macOS) or libhadamard_index.so (Linux)
make wasm  # -> js/hadamard_index.wasm (freestanding wasm32-simd128)
```

- C99 ABI header: [`include/hadamard_index.h`](include/hadamard_index.h)
- Rust FFI (zero crates): [`examples/rust_ffi.rs`](examples/rust_ffi.rs) (`rustc -O examples/rust_ffi.rs -L . -l hadamard_index -C link-arg=-Wl,-rpath,. -o /tmp/demo`)
- Node/Electron FFI (`koffi`): [`examples/node_ffi.mjs`](examples/node_ffi.mjs)

---

## Development & License

```bash
make lib && make wasm
node --test js/test.mjs
PYTHONPATH=src pytest -v
ruff check . && ruff format --check .
MYPYPATH=src mypy --strict src tests benchmarks
```

See [**RESEARCH.md**](RESEARCH.md) (math derivations & verified citations) and [**SECURITY.md**](SECURITY.md) (threat model, crash recovery, and sanitizer CI). Licensed under [MIT](LICENSE).
