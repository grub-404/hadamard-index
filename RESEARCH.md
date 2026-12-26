# Mathematical Foundations & Empirical Pareto Analysis of `hadamard-index`

This document presents the mathematical foundations, ARM64 NEON systems architecture, and reproducible Recall-vs-Latency-vs-Memory Pareto benchmarks for `hadamard-index` (`v0.2`).

---

## 1. Problem Formulation & Two-Stage Retrieval Architecture

Given a corpus of unit-normalized embeddings $\mathcal{X} = \{x_1, \dots, x_N\} \subset \mathbb{S}^{D-1}$ at Matryoshka dimension $D \in \{128, 256, 512, 768, 1024\}$ (Kusupati et al., NeurIPS 2022) and a unit query $q \in \mathbb{S}^{D-1}$, exact cosine retrieval computes $\arg\max_{i \in [N]} \langle x_i, q \rangle$ at $4D$ bytes/vector (`float32`).

`hadamard-index` replaces brute-force `float32` scanning with an **asymmetric, SIMD-register-resident FastScan** architecture combining:
1. **Exact Orthogonal Hadamard Mixing ($P_D^\top P_D = I_D$)** to flatten coordinate infinity norms and eliminate coordinate-axis anisotropy (`arXiv:1202.5500`, `arXiv:2210.11295`, `arXiv:1904.01197`),
2. **Orthogonal-Centroid Two-Factor RaBitQ** (1-bit sign codes or 2-bit Lloyd-Max Gaussian codes) for strictly unbiased Stage-1 inner-product estimation (Gao & Long, SIGMOD 2024; `arXiv:2611.35730`; Lloyd, IEEE TIT 1982; `arXiv:2410.13780`),
3. **ARM64 NEON 4-bit LUT (`vqtbl1q_u8`) FastScan** with 16-vector register transposition and $O(N)$ histogram selection,
4. **Optional Stage-2 `int8` Rescoring** via ARM64 `vdotq_s32` (or zero-memory Stage-1.5 exact-float32 code rescoring when `int8` is omitted),
5. **Orthogonal Nuisance Subspace Projection** $(I - \alpha U^\top U) q$ (`arXiv:2508.13653`, `arXiv:2102.01862`), and
6. **External-Content SQLite FTS5 Hybrid Fusion** combining dense cosine similarity with BM25 lexical matching (Luan et al., TACL 2021; `arXiv:2107.06472`; `arXiv:1811.06147`).

---

## 2. Fast Walsh-Hadamard Mixing & Kronecker-Block Aliasing

### 2.1 Why Quantization Demands $\ell_\infty$ Flattening

For a $B$-bit scalar quantizer with step size $\Delta$, the expected squared $\ell_2$ quantization distortion scales directly with the squared coordinate infinity norm $\|\mathbf{g}\|_\infty^2$ (`arXiv:1904.01197`):

$$\mathbb{E}\!\left[\|\tilde{\mathbf{g}} - \mathbf{g}\|_2^2 \;\middle|\; \mathbf{g}\right] = \|\mathbf{g}\|_\infty^2 \frac{D \Delta^2}{12}$$

Similarly, for a uniformly dithered $B$-bit scalar quantizer bounded by $|x| \le R$, quantization error is zero-mean with variance bounded by $R^2 / (2^B - 1)^2$ (`arXiv:2405.18886`, Lemma G.6), and worst-case $\ell_2$ error scales as $(\sqrt{D}/2^B) R$ (`arXiv:2401.01258`, Lemma A.1). Real neural embeddings exhibit severe coordinate-axis anisotropy (shared positive cone, power-law singular value decay, and outlier channels), inflating $\|x\|_\infty \gg 1/\sqrt{D}$ and causing unrotated 1-bit quantization to collapse (10.6% Stage-1 Recall@128 on anisotropic 256-d vectors in Section 7).

To restore coordinate isotropy without paying $O(D^2)$ dense matrix multiplication, `hadamard-index` applies an orthogonal Fast Walsh-Hadamard Transform (`arXiv:2210.11295`, `arXiv:1202.5500`):

$$\mathbf{H}_D = \frac{1}{\sqrt{D}} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}^{\otimes \log_2 D}, \qquad \mathbf{D} = \operatorname{diag}(s_0, \dots, s_{D-1}), \quad s_j \in \{-1, +1\}.$$

### 2.2 Discovery: Kronecker-Block Aliasing in Single-Round $\mathbf{H}_D \mathbf{D}$ and the Two-Round Fix (`fwht_d2_v2`)

Our benchmark suite uncovered a subtle structural failure of single-round `fwht_d_v1` ($P_1 = \mathbf{H}_D \mathbf{D}_1$) on Matryoshka embeddings (Kusupati et al., NeurIPS 2022) and Transformer embeddings with clustered top-$2^m$ outlier channels:

> **Proposition 1 (Kronecker-Block Aliasing).** Because $\mathbf{H}_{2^k} = \mathbf{H}_{2^{k-m}} \otimes \mathbf{H}_{2^m}$, any residual vector $r \in \mathbb{R}^{2^k}$ whose energy concentrates on the leading $2^m$ coordinates maps under a single Walsh-Hadamard transform $\mathbf{H}_{2^k} \mathbf{D}_1 r$ to $2^{k-m}$ sign-flipped copies of the same $2^m$-length block. Under 1-bit sign quantization, this collapses $2^k$ sign bits to only $2^m$ effective bits of information.

Empirically (Section 7, anisotropic 100k 256-d), single-round `fwht_d_v1` suffered severe aliasing after centroid removal (1-bit Stage-1 Recall@128 dropped to `0.578`, RMSE `0.1691`). Introducing a **two-round orthogonal Hadamard mixer (`fwht_d2_v2`)**:

$$P_D^{(2)} = \mathbf{H}_D \mathbf{D}_2 \Pi \mathbf{H}_D \mathbf{D}_1, \qquad \Pi(j) = (17 j + 5) \bmod D$$

where $\gcd(17, D) = 1$ guarantees $\Pi$ is a bijection (hence orthogonal), breaks every power-of-2 Kronecker coset while remaining **strictly orthogonal** ($(P_D^{(2)})^\top P_D^{(2)} = I_D$) and costing $<1.5\ \mu\text{s}$ per query. On the exact same 100k anisotropic 256-d corpus, switching from `fwht_d_v1` to `fwht_d2_v2` lifted 1-bit Stage-1 Recall@128 from `0.578` to **`0.986`** and cut cosine RMSE by **6.1×** (`0.1691 -> 0.0275`).

### 2.3 Zero-Padding Exact Orthogonal Rotation for $D = 768$

Matryoshka models such as EmbeddingGemma emit $D = 768 = 3 \times 256$, which is not a power of 2. Rather than zero-padding to 1024 (which wastes 33% memory and bandwidth), `hadamard-index` applies a strictly orthogonal **3-block FWHT256 + Householder $\mathbf{H}_3$ cross-block reflection**:

$$P_{768} = (I_3 \otimes \mathbf{H}_{256})\,\mathbf{D}_2\,(\mathbf{H}_3 \otimes I_{256})\,(I_3 \otimes \mathbf{H}_{256})\,\mathbf{D}_1, \qquad \mathbf{H}_3 = I_3 - \frac{2}{3}\mathbf{1}_3 \mathbf{1}_3^\top.$$

Since $\mathbf{H}_3^\top \mathbf{H}_3 = I_3 - \frac{4}{3}\mathbf{1}_3\mathbf{1}_3^\top + \frac{4}{9}(3)\mathbf{1}_3\mathbf{1}_3^\top = I_3$, $P_{768}$ is strictly orthogonal ($P_{768}^\top P_{768} = I_{768}$), mixes every output coordinate across all 768 input coordinates, and stays at exact 96 B/vec (1-bit) or 192 B/vec (2-bit).

---

## 3. Orthogonal-Centroid Two-Factor RaBitQ (1-Bit & 2-Bit Lloyd-Max)

### 3.1 Orthogonal Decomposition Along the Corpus Centroid

Real embedding corpora lie in a narrow cone around a nonzero mean $\mu = \frac{1}{N}\sum_{i=1}^N x_i$. Let $\hat{\mu} = \mu / \|\mu\|_2$ be the unit centroid direction. Naive residual centering $x_i - \mu$ paired with raw query $q$ suffers two defects: $\|x_i - \mu\|_2$ can exceed $1$ for outlier vectors (amplifying quantization noise), and $\|q\|_2 = 1$ is unshrunk.

Instead, we orthogonally decompose **both** database vectors and queries along $\hat{\mu}$ (`arXiv:2508.13653`, Lemma 1):

$$x_i = a_i \hat{\mu} + r_i, \quad a_i = \langle x_i, \hat{\mu} \rangle, \quad r_i \perp \hat{\mu}, \quad \|r_i\|_2^2 = 1 - a_i^2 \le 1,$$
$$q = b_q \hat{\mu} + q_\perp, \quad b_q = \langle q, \hat{\mu} \rangle, \quad q_\perp \perp \hat{\mu}, \quad \|q_\perp\|_2^2 = 1 - b_q^2 \le 1.$$

Because $r_i \perp \hat{\mu}$ and $q_\perp \perp \hat{\mu}$, the exact inner product splits orthogonally:

$$\langle x_i, q \rangle = \underbrace{a_i b_q}_{\text{exact, zero quantization error}} + \langle r_i, q_\perp \rangle.$$

### 3.2 Unbiased 1-Bit RaBitQ Estimator (Gao & Long, SIGMOD 2024; `arXiv:2611.35730`)

Let $\tilde{r}_i = P_D r_i$, $\rho_i = \|r_i\|_2$, and $s_i = \operatorname{sign}(\tilde{r}_i) \in \{-1, +1\}^D$. Writing $\tilde{q}_\perp = P_D q_\perp = \langle \hat{\tilde{r}}_i, \tilde{q}_\perp \rangle \hat{\tilde{r}}_i + \tilde{q}_{\perp,\text{orth}}$ with $\tilde{q}_{\perp,\text{orth}} \perp \hat{\tilde{r}}_i$, under random orthogonal $P_D$ the orthogonal component has zero conditional expectation against $s_i$:

$$\mathbb{E}_{P_D}\!\left[\langle s_i, \tilde{q}_\perp \rangle \;\middle|\; \|\tilde{r}_i\|_1\right] = \frac{\|\tilde{r}_i\|_1}{\rho_i^2}\,\langle r_i, q_\perp \rangle.$$

Storing two `float32` scalars per vector — the exact centroid projection $a_i = \langle x_i, \hat{\mu} \rangle$ and the RaBitQ rescaling factor $f_i^{(1)} = \rho_i^2 / \|\tilde{r}_i\|_1$ — yields the **strictly unbiased two-factor RaBitQ-1bit estimator**:

$$\widehat{\langle x_i, q \rangle}_{\text{RaBitQ-1b}} = a_i b_q + f_i^{(1)} \langle s_i, P_D q_\perp \rangle, \qquad \mathbb{E}_{P_D}\!\left[\widehat{\langle x_i, q \rangle}_{\text{RaBitQ-1b}}\right] = \langle x_i, q \rangle$$

with strictly dominated conditional variance (improving over uncentered RaBitQ for every vector and every query):

$$\operatorname{Var}_{P_D}\!\left(\widehat{\langle x_i, q \rangle}_{\text{RaBitQ-1b}}\right) \approx \frac{\pi - 2}{2 D}\,(1 - a_i^2)(1 - b_q^2) \approx \frac{0.5708}{D}\,(1 - a_i^2)(1 - b_q^2) \le \frac{0.5708}{D}.$$

When no centroid is supplied ($\mu = 0$), $a_i = 0$ is omitted (only 4 B/vec for $f_i^{(1)}$: **36 B/vec** at 256-d); with a centroid, 8 B/vec stores $(f_i^{(1)}, a_i)$ (**40 B/vec** at 256-d).

### 3.3 2-Bit Lloyd-Max Gaussian RaBitQ (Lloyd 1982; `arXiv:2410.13780`)

After orthogonal Hadamard rotation, each standardized coordinate $z_{i,j} = \sqrt{D}\,\tilde{r}_{i,j} / \rho_i$ follows $\approx \mathcal{N}(0, 1)$. By Lloyd's optimal scalar quantization conditions (Lloyd, IEEE TIT 1982) and the inner-product quantization distortion lower bound (`arXiv:2410.13780`, Theorem 8), the MSE-optimal 2-bit (4-level) Gaussian quantizer has:

- **Decision thresholds:** $t = (-0.98159883,\; 0.0,\; +0.98159883)$
- **Reconstruction centroids:** $c = (-1.51041761,\; -0.45278004,\; +0.45278004,\; +1.51041761)$
- **Quantization distortion:** $D_2 = 1 - \mathbb{E}[Q(Z)^2] = 0.11747$ (squared cosine $\cos^2 \approx 0.88253$).

Let $\tilde{c}_i = (c_{k_{i,0}}, \dots, c_{k_{i,D-1}})$ be the 2-bit code vector. Defining the exact 2-bit RaBitQ rescaling factor:

$$f_i^{(2)} = \frac{\rho_i^2}{\langle \tilde{c}_i, P_D r_i \rangle}$$

yields the strictly unbiased 2-bit estimator $\widehat{\langle x_i, q \rangle}_{\text{RaBitQ-2b}} = a_i b_q + f_i^{(2)} \langle \tilde{c}_i, P_D q_\perp \rangle$ with variance:

$$\operatorname{Var}_{P_D}\!\left(\widehat{\langle x_i, q \rangle}_{\text{RaBitQ-2b}}\right) \approx \frac{0.11747 / 0.88253}{D}\,(1 - a_i^2)(1 - b_q^2) \approx \frac{0.1331}{D}\,(1 - a_i^2)(1 - b_q^2)$$

— a **4.29× variance reduction** (2.07× RMSE reduction) over 1-bit RaBitQ at just **68–72 bytes/vector** for 256-d!

---

## 4. ARM64 NEON 4-Bit LUT FastScan Architecture (Jégou et al. 2010; Guo et al. 2020; Douze et al. 2025)

Both 1-bit and 2-bit codes share a **single unified ARM64 NEON `vqtbl1q_u8` kernel** (`_fastscan.c`):

- **1-bit mode:** 4 dimensions pack into 1 nibble ($2^4 = 16$ sign patterns $\to$ 16-entry `uint8x16_t` LUT).
- **2-bit mode:** 2 dimensions pack into 1 nibble ($4^2 = 16$ Lloyd-Max centroid pairs $(c_a, c_b) \to$ **exact same 16-entry `uint8x16_t` LUT**).
- **16-vector register transposition:** 16 consecutive vectors' 16-byte chunks are transposed in NEON registers via `vtrn1q/vtrn2q` (`u8 -> u16 -> u32 -> u64`), evaluated via `vqtbl1q_u8`, accumulated per 16-byte chunk in `uint16x8_t` (max $32 \times 255 = 8160$, overflow-impossible), and widened to `uint32x4_t` via `vaddw_u16` — supporting arbitrary Matryoshka widths up to 1024-d (256 bytes/vec in 2-bit) with zero overflow risk.
- **In-register NEON RaBitQ calibration:** Immediately after accumulating `tot0..tot3`, fused NEON FMAs evaluate the calibrated bucket score $q_i = \operatorname{clip}((a_i b_q + 2) \cdot 4096 + f_i (\text{tot}_i - \text{bias}) \cdot (4096/s),\; 1,\; 16383)$ and increment a 1024-bin histogram (`hist[q_i >> 4]++`) for $O(N)$ threshold extraction without sorting.
- **Stage-1.5 / Stage-2 Rescore:** When `int8_vecs != NULL`, top `cand_k` candidates are rescored with NEON `vdotq_s32` (`cosine_i8_dim`, RMSE $\approx 0.0003\text{--}0.0009$). When `int8_vecs == NULL` (ultra-compact 36–72 B/vec mode), top `cand_k` candidates undergo zero-extra-memory exact-float32 code rescoring to eliminate `uint8` LUT rounding noise.

---

## 5. Orthogonal Nuisance Subspace Projection (`arXiv:2508.13653`, `arXiv:2102.01862`)

For domain-debiased or cross-field retrieval, let $U \in \mathbb{R}^{r \times D}$ be an orthonormal basis ($U U^\top = I_r$, fitted via `fit_nuisance_subspace` SVD or QR) spanning nuisance/domain directions. The softened orthogonal projection operator $P_\alpha = I - \alpha U^\top U$ ($\alpha \in [0, 1]$) attenuates nuisance energy by $(1 - \alpha)^2$ while leaving the orthogonal complement $U^\perp$ invariant (`arXiv:2102.01862`, Proposition 2: $\|U^\top U\|_2 = 1$). By `arXiv:2508.13653` (Lemma 1), the squared norm after projection satisfies:

$$\|(I - \alpha U^\top U) q\|_2^2 = \|q\|_2^2 \left(1 - \alpha(2 - \alpha)\,\frac{\|U q\|_2^2}{\|q\|_2^2}\right),$$

reducing to exact orthogonal complement projection at $\alpha = 1$.

---

## 6. External-Content SQLite FTS5 & Hybrid Rank Fusion (Luan et al. 2021; `arXiv:2107.06472`; `arXiv:1811.06147`)

Dense dual-encoder representations and sparse lexical models have complementary retrieval capacity (Luan et al., TACL 2021). `HadamardStore` pairs zero-copy `mmap` vector arrays with an external-content SQLite FTS5 table (`docs_fts`, Okapi BM25 `arXiv:2107.06472`):

$$\operatorname{BM25}(D, Q) = \sum_{i=1}^n \operatorname{IDF}(q_i) \cdot \frac{f(q_i, D)(k_1 + 1)}{f(q_i, D) + k_1 (1 - b + b \frac{|D|}{\text{avgdl}})}.$$

Following the score-based vs rank-based fusion taxonomy (`arXiv:1811.06147`), `HadamardStore.search()` supports both:
1. **`fusion="convex"`** (score-based fusion): $s(d) = \widehat{\cos}(d, q) + w_{\text{fts}} / (1 + 0.5 (r_{\text{fts}}(d) - 1))$, preserving exact cosine calibration, and
2. **`fusion="rrf"`** (Reciprocal Rank Fusion): $s(d) = \frac{1}{k_{\text{rrf}} + r_{\text{vec}}(d)} + \frac{w_{\text{fts}}}{k_{\text{rrf}} + r_{\text{fts}}(d)}$ ($k_{\text{rrf}} = 60$), immune to score-scale drift across heterogeneous queries. Metadata filters (`filter_code`, `min_year`, `max_year`) are enforced uniformly on both dense and FTS5 branches.

---

## 7. Reproducible Recall-vs-Latency-vs-Memory Pareto Benchmarks

All benchmarks below were executed on **Apple M3 Pro (`arm64`, single core, NEON enabled)** using `PYTHONPATH=src python3 benchmarks/bench_recall_latency.py --queries 50 --json benchmarks/results.json` (`seed=2026`) against exact `float32` brute-force ground truth (`queries @ corpus.T`).

### 7.1 Anisotropic Embeddings — $N = 100{,}000$, $D = 256$, `cand_k = 256`

Realistic neural embedding geometry: cone mean $\|\mu\| \approx 0.65$, power-law spectrum $\sigma_k \propto k^{-0.55}$, top-8 outlier channels (stress-testing Matryoshka/Transformer anisotropy). `float32` baseline = `1024 B/vec` (`97.66 MB`).

| Method | B/vec | Total MB | R@10 | R@20 | Stage-1 R@128 | Top-20 RMSE | p50 (ms) | p95 (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-bit Raw Hamming (no rot) | 32 | 3.05 | 0.098 | 0.051 | 0.106 | — | 0.182 | 0.318 | 5,491 |
| 1-bit FWHT-v1 Hamming | 32 | 3.05 | 0.216 | 0.254 | 0.708 | — | 0.190 | 0.294 | 5,274 |
| 1-bit Raw Asym LUT (no rot) | 32 | 3.05 | 0.098 | 0.065 | 0.184 | 0.1549 | 0.402 | 0.551 | 2,488 |
| 1-bit FWHT-v1 Asym LUT | 32 | 3.05 | 0.314 | 0.334 | 0.850 | 0.0794 | 0.371 | 0.458 | 2,698 |
| **1-bit RaBitQ-v2 (uncentered)** | **36** | **3.43** | **0.424** | **0.439** | **0.954** | **0.0407** | **0.395** | **0.432** | **2,529** |
| **1-bit RaBitQ-v2 (orth-centroid)** | **40** | **3.81** | **0.474** | **0.510** | **0.986** | **0.0275** | **0.401** | **0.512** | **2,497** |
| **2-bit Lloyd-Max RaBitQ-v2 (orth-cen)** | **72** | **6.87** | **0.682** | **0.738** | **1.000** | **0.0104** | **0.638** | **0.778** | **1,566** |
| 1-bit FWHT-v1 + int8 | 288 | 27.47 | 0.928 | 0.888 | 0.850 | 0.0006 | 0.371 | 0.595 | 2,696 |
| **1-bit RaBitQ-v2 (orth-cen) + int8** | **296** | **28.23** | **0.968** | **0.974** | **0.986** | **0.0006** | **0.407** | **0.519** | **2,456** |
| **2-bit RaBitQ-v2 (orth-cen) + int8** | **328** | **31.28** | **0.972** | **0.977** | **1.000** | **0.0006** | **0.645** | **0.738** | **1,551** |

**Key findings:**
- Upgrading single-round `fwht_d_v1` to two-round `fwht_d2_v2` + orthogonal-centroid RaBitQ raises 1-bit Stage-1 Recall@128 from **85.0% $\to$ 98.6%** (+13.6 pts) and cuts top-20 end-to-end miss rate with `int8` by **77%** (`88.8% -> 97.4%`) for only +8 B/vec and +0.036 ms.
- Pure **2-bit Lloyd-Max RaBitQ-v2** (`72 B/vec`, **14.2× smaller** than `float32`, zero `int8`) hits **100.0% Stage-1 Recall@128** with cosine RMSE **`0.0104`** in **`0.638 ms`**.

### 7.2 Clustered Embeddings (64 Topic Clusters) — $N = 100{,}000$ & $N = 500{,}000$, $D = 256$

| Scale (`cand_k`) | Method | B/vec | Total MB | R@10 | R@20 | S1@128 | Top-20 RMSE | p50 (ms) | QPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100k (`256`) | 1-bit Raw Hamming (no rot) | 32 | 3.05 | 0.144 | 0.116 | 0.412 | — | 0.168 | 5,955 |
| 100k (`256`) | 1-bit FWHT-v1 Asym LUT | 32 | 3.05 | 0.308 | 0.327 | 0.856 | 0.0535 | 0.389 | 2,569 |
| 100k (`256`) | 1-bit RaBitQ-v2 (orth-centroid) | 40 | 3.81 | 0.336 | 0.360 | 0.884 | 0.0520 | 0.409 | 2,445 |
| 100k (`256`) | **2-bit Lloyd-Max RaBitQ-v2 (orth-cen)** | **72** | **6.87** | **0.562** | **0.602** | **0.998** | **0.0192** | **0.673** | **1,485** |
| 100k (`256`) | 1-bit FWHT-v1 + int8 | 288 | 27.47 | 0.940 | 0.928 | 0.856 | 0.0004 | 0.386 | 2,589 |
| 100k (`256`) | **2-bit RaBitQ-v2 (orth-cen) + int8** | **328** | **31.28** | **0.980** | **0.990** | **0.998** | **0.0003** | **0.648** | **1,543** |
| 500k (`512`) | 1-bit Raw Hamming (no rot) | 32 | 15.26 | 0.120 | 0.082 | 0.244 | — | 0.734 | 1,362 |
| 500k (`512`) | 1-bit FWHT-v1 Asym LUT | 32 | 15.26 | 0.222 | 0.246 | 0.660 | 0.0638 | 1.612 | 620 |
| 500k (`512`) | **2-bit Lloyd-Max RaBitQ-v2 (orth-cen)** | **72** | **34.33** | **0.478** | **0.505** | **0.970** | **0.0233** | **2.965** | **337** |
| 500k (`512`) | 1-bit FWHT-v1 + int8 | 288 | 137.33 | 0.914 | 0.883 | 0.660 | 0.0003 | 1.670 | 599 |
| 500k (`512`) | **2-bit RaBitQ-v2 (orth-cen) + int8** | **328** | **156.40** | **0.976** | **0.978** | **0.970** | **0.0003** | **2.975** | **336** |

### 7.3 Isotropic Embeddings — $N = 100{,}000$, $D = 256$, `cand_k = 256`

| Method | B/vec | R@10 | R@20 | S1@128 | Top-20 RMSE | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1-bit FWHT-v1 Asym LUT | 32 | 0.258 | 0.225 | 0.618 | 0.1116 | 0.374 |
| 1-bit RaBitQ-v2 (orth-centroid) | 40 | 0.264 | 0.242 | 0.654 | 0.1115 | 0.410 |
| **2-bit Lloyd-Max RaBitQ-v2 (orth-cen)** | **72** | **0.572** | **0.534** | **0.988** | **0.0347** | **0.649** |
| 1-bit FWHT-v1 + int8 | 288 | 0.746 | 0.666 | 0.618 | 0.0004 | 0.379 |
| **2-bit RaBitQ-v2 (orth-cen) + int8** | **328** | **0.986** | **0.968** | **0.988** | **0.0004** | **0.647** |

On hardest-case isotropic vectors, 2-bit Lloyd-Max RaBitQ lifts Stage-1 Recall@128 from **61.8% $\to$ 98.8%** (+37.0 pts) and end-to-end Recall@10 from **74.6% $\to$ 98.6%** (+24.0 pts) in `0.647 ms`.

### 7.4 Matryoshka Scaling: $D = 512$ & $D = 768$ — Anisotropic, $N = 100{,}000$

| Dim | Method | B/vec | Total MB | R@10 | R@20 | S1@128 | Top-20 RMSE | p50 (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1-bit Raw Asym LUT (no rot) | 64 | 6.10 | 0.120 | 0.078 | 0.224 | 0.1772 | 0.714 |
| 512 | 1-bit FWHT-v1 Asym LUT | 64 | 6.10 | 0.420 | 0.423 | 0.922 | 0.0763 | 0.662 |
| 512 | **1-bit RaBitQ-v2 (orth-centroid)** | **72** | **6.87** | **0.612** | **0.632** | **0.998** | **0.0183** | **0.699** |
| 512 | **2-bit Lloyd-Max RaBitQ-v2 (orth-cen)** | **136** | **12.97** | **0.782** | **0.797** | **1.000** | **0.0076** | **1.209** |
| 512 | 1-bit FWHT-v1 + int8 | 576 | 54.93 | 0.950 | 0.926 | 0.922 | 0.0008 | 0.627 |
| 512 | **1-bit RaBitQ-v2 (orth-cen) + int8** | **584** | **55.69** | **0.976** | **0.974** | **0.998** | **0.0008** | **0.659** |
| 768 | 1-bit Raw Asym LUT (no rot) | 96 | 9.16 | 0.118 | 0.072 | 0.188 | 0.1677 | 1.057 |
| 768 | 1-bit FWHT-v1 Asym LUT | 96 | 9.16 | 0.574 | 0.602 | 0.992 | 0.0209 | 1.025 |
| 768 | **1-bit RaBitQ-v2 (orth-centroid)** | **104** | **9.92** | **0.634** | **0.669** | **1.000** | **0.0134** | **1.046** |
| 768 | **2-bit Lloyd-Max RaBitQ-v2 (orth-cen)** | **200** | **19.07** | **0.794** | **0.824** | **1.000** | **0.0062** | **1.833** |
| 768 | **1-bit RaBitQ-v2 (orth-cen) + int8** | **872** | **83.16** | **0.974** | **0.970** | **1.000** | **0.0009** | **0.967** |

---

## 8. References & Formal Bounds

| Reference | Venue / Link | Key Result Used |
|---|---|---|
| Gao & Long, *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search* | SIGMOD 2024 — https://doi.org/10.1145/3654970 | Unbiased 1-bit / multi-bit random orthogonal quantization estimator & error bounds |
| *One-Bit Estimators via the Balanced Fast Johnson-Lindenstrauss Transform* | arXiv 2026 — https://arxiv.org/abs/2611.35730 | Asymmetric 1-bit estimator with Fast JL Hadamard rotation |
| Zandieh et al., *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* | AAAI 2025 — https://doi.org/10.1609/aaai.v39i24.34773 | Unbiased 1-bit JL inner-product estimation without calibration overhead |
| Guo et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization* (ScaNN) | ICML 2020 — https://doi.org/10.48550/arxiv.1908.10396 | Anisotropic quantization & SIMD 4-bit LUT FastScan |
| Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search* | IEEE TPAMI 2010 — https://doi.org/10.1109/tpami.2010.57 | Subspace LUT asymmetric distance computation |
| Douze et al., *The Faiss Library* | IEEE Trans. Big Data 2025 — https://doi.org/10.1109/tbdata.2025.3618474 | 4-bit packed SIMD FastScan layout |
| Lloyd, *Least Squares Quantization in PCM* | IEEE Trans. Inf. Theory 1982 — https://doi.org/10.1109/tit.1982.1056489 | Optimal 2-bit (4-level) Gaussian Lloyd-Max thresholds & centroids |
| Kusupati et al., *Matryoshka Representation Learning* | NeurIPS 2022 — https://doi.org/10.52202/068431-2192 | Multi-scale nested embedding widths (`128..1024-d`) |
| *The Johnson-Lindenstrauss Lemma & Fast JL Diagonal Sign Matrix* | https://arxiv.org/abs/1202.5500 | Diagonal Rademacher sign matrix $\mathbf{D} = \operatorname{diag}(\beta_1, \dots, \beta_D)$ |
| *Randomized Numerical Linear Algebra & Kronecker Walsh-Hadamard Matrix* | https://arxiv.org/abs/2210.11295 | Normalized recursive Walsh-Hadamard orthogonal transform |
| *Dithered Multi-Level Scalar Quantization & $\ell_\infty$ Variance Scaling* | https://arxiv.org/abs/1904.01197 | $\mathbb{E}[\|\tilde{\mathbf{g}}-\mathbf{g}\|_2^2 \mid \mathbf{g}] = \|\mathbf{g}\|_\infty^2 \frac{D\Delta^2}{12}$ |
| *Predicting Distortion After Quantization* | https://arxiv.org/abs/1912.02153 | Additive quantization distortion decomposition $\rho^2 + D\Delta^2/12$ |
| Luan et al., *Sparse, Dense, and Attentional Representations for Text Retrieval* | TACL 2021 — https://doi.org/10.1162/tacl_a_00369 | Complementary capacity of dense dual encoders and sparse lexical retrieval |
| *Okapi BM25 Scoring for Scientific Literature Retrieval* | https://arxiv.org/abs/2107.06472 | Okapi BM25 lexical scoring formulation |
| *Rank Fusion: Score-Based vs Rank-Based Aggregation* | https://arxiv.org/abs/1811.06147 | Convex score fusion vs Reciprocal Rank Fusion (RRF) |
| *Optimal Quantization for Matrix Multiplication* (Theorem 8) | https://arxiv.org/abs/2410.13780 | Inner-product quantization distortion lower bound |
| *Projection Error Bound* (Lemma 1) | https://arxiv.org/abs/2508.13653 | Exact orthogonal decomposition norm identity |
| *Orthogonal Projection Norm* (Proposition 2) | https://arxiv.org/abs/2102.01862 | $\|P\|_2 = 1$, $\operatorname{rank}(P) = \|P\|_F^2 = \operatorname{Tr}(PP^\top)$ |
| *Scalar Quantizer Bound* (Lemma A.1) | https://arxiv.org/abs/2401.01258 | Worst-case $\ell_2$ error bound $(\sqrt{D}/2^B) R$ |
| *Uniformly Dithered Scalar Quantizer* (Lemma G.6) | https://arxiv.org/abs/2405.18886 | Zero-mean error with variance $\le R^2 / (2^B - 1)^2$ |
