# Security & Memory-Safety Hardening

`hadamard-index` combines a pure C99/NEON native kernel (`_fastscan.c`), `ctypes` FFI bindings, memory-mapped binary arrays, and an embedded SQLite FTS5 database. This document outlines the threat model, implemented defenses, and automated sanitizer verification.

---

## Threat Model & Mitigations

### 1. Native Code Execution / Shared-Library Cache Integrity ([`_native.py`](src/hadamard_index/_native.py))
- **Prebuilt wheels & isolated user-private cache:** Platform wheels ship a prebuilt `_libhadamard_index.{dylib,so}` verified as a regular non-symlink non-group/world-writable file. When compiling from source, `HadamardStore` never loads or compiles native shared libraries inside an index data directory (`self.root`).
- **Permission, ownership, locking, and symlink enforcement:** `load_native_lib` rejects symlinked cache directories or library files, refuses group/world-writable directories (`mode & 0o022 != 0`) or non-user-owned files on POSIX, creates the cache directory with mode `0700`, serializes cold-start compilation with `fcntl.flock`, hashes host CPU identity when `-march=native`/`-mcpu=native` is used, and negatively caches failed builds.
- **Atomic compilation + SHA-256 pinning:** Compiled artifacts are written via `mkstemp` (`O_CREAT | O_EXCL`), pinned with a sibling `.sha256` sidecar (`0600`), and verified via full-file SHA-256 before every `ctypes.CDLL()` load; tampered binaries are detected and safely recompiled.
- **Stack protection:** Native builds enable `-fstack-protector-strong` alongside `-Wall -Wextra -Werror -Wshadow -Wformat=2 -fno-strict-overflow`.

### 2. C99 Spatial, Arithmetic, and Floating-Point Safety ([`_fastscan.c`](src/hadamard_index/_fastscan.c))
- **Overflow-free bounds:** All public C99 entrypoints validate `n <= HI_MAX_N` (`(SIZE_MAX - 15) / (1024 * sizeof(float))`), supported dimensions (`{128, 256, 512, 768, 1024}`), rank bounds (`<= 32`), and IVF list lengths (`<= UINT32_MAX`), preventing `size_t` wraparound in buffer indexing and `malloc`.
- **NaN/Inf-proof histogram & heap invariants:**
  - `normalize_vec_f32` rejects `NaN`/`±Inf` and rescales large finite vectors (`> 1e20`) without squaring overflow.
  - Scalar `rabitq_quantize_est` and NEON `rabitq_quantize_vec8_neon` (explicit finite-lane mask `vceqq_f32` + `vcltq_f32(vabsq_f32(x), inf)` + `vrndnq_f32` + `vbslq_u32` mapping any non-finite lane to bin `1`) guarantee every histogram index `bin = acc >> 4` lies strictly in `[0, 1023]` and poisoned rows never rank at the top, even when reading corrupted/bit-flipped `mmap` files.
  - `ivf_heap_push`, NEON block pruning (`vmaxnmvq_f32`), and Stage-2 selection sorts sanitize non-finite scores so `NaN` can never poison heap thresholds or leak into results.
  - Out-of-range filter modes (`< -3` or `>= 256`) return `0` matches cleanly without `(uint8_t)` truncation wraparound.

### 3. Python-to-C FFI Boundary Validation ([`fastscan.py`](src/hadamard_index/fastscan.py), [`ivf.py`](src/hadamard_index/ivf.py))
- Every optional and required buffer (`codes`, `packed_codes`, `factors`, `proj_mu`, `subspace_q14`, `lo2_codes`, `f_fine`, `int8_vecs`, `centroid`, `basis_u`, `filter_codes`, `years`, `q_vec`) is explicitly checked for exact shape / minimum element count and finite query values before passing raw `.ctypes.data` pointers to C.

### 4. Storage, Crash-Consistency, TOCTOU Symlink, and SQLite FTS5 Hardening ([`store.py`](src/hadamard_index/store.py), [`ivf.py`](src/hadamard_index/ivf.py))
- **`SIGKILL`-safe commit watermark & open-time recovery:** Every `add()` appends and `fsync`s all binary files (`bits`, `factors`, `proj_mu`, `lo2`, `f_fine`, `int8`, `codes`, `years`, `deleted`) under a cross-process POSIX `fcntl.flock` before atomically committing `docs`, `docs_fts`, and the authoritative row watermark `store_state.n_rows` in SQLite. On reopen, `_recover_and_sync()` truncates every binary file via `O_NOFOLLOW` + `ftruncate` + `fsync` to `min(sql_n_rows, file_rows...)` and reconciles any partial tombstones, preventing silent row misalignment after hard crashes.
- **Use-after-close & reopen mismatch guards:** `HadamardStore.close()` and `IVFRaBitQIndex.close()` clear live array references before unmapping and raise `RuntimeError` on subsequent calls. Reopening an existing store with conflicting explicit parameters (`dim`, `bits_per_dim`, `seed`, `centroid`) or missing/corrupted `centroid.bin`/`factors.bin` raises `ValueError`.
- **TOCTOU-proof `O_NOFOLLOW` file access:** `HadamardStore` and `IVFRaBitQIndex.save()/load()` reject symlinks on the index root, vector/metadata files, lock files, and SQLite WAL/SHM/journal sidecars (`docs.sqlite-wal`, `docs.sqlite-shm`, `docs.sqlite-journal`), and perform reads, appends, atomic writes (+ parent-directory `fsync`), and rollback truncations through `os.open(..., os.O_NOFOLLOW)` + `fstat` regular-file verification.
- **SQLite & input hardening:** Connections enforce `PRAGMA trusted_schema = OFF` and `PRAGMA cell_size_check = ON`, parameterize all queries, chunk `IN (...)` clauses to `<= 500` items (avoiding `SQLITE_MAX_VARIABLE_NUMBER` DoS), cap `query_text` to 4096 chars before Unicode-aware FTS tokenization, reject `dtype=object` arrays and over-length queries, validate exact integer ranges (`uint8` codes, `int16` years) and finite vectors, and quote sanitized tokens for FTS5 `MATCH`.

### 5. Public Repository & CI Supply-Chain Controls
- **SHA-pinned least-privilege CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) pins every third-party GitHub Action to an immutable 40-character commit SHA, sets `permissions: contents: read`, `persist-credentials: false`, and `timeout-minutes: 15`, and runs ASan + UBSan on both `macos-latest` (ARM64 NEON) and `ubuntu-latest` (x86_64 scalar).
- **Automated SAST & dependency monitoring:** [`.github/workflows/codeql.yml`](.github/workflows/codeql.yml) runs GitHub CodeQL (`security-extended`) for both C/C++ and Python, and [`.github/dependabot.yml`](.github/dependabot.yml) monitors GitHub Actions and Python dependencies weekly.
- **Verifiable releases & OIDC Trusted Publishing:** [`.github/workflows/release.yml`](.github/workflows/release.yml) verifies tag/package version parity, smoke-tests the built wheel, generates `SHA256SUMS.txt` and SLSA build provenance attestations (`actions/attest-build-provenance`), attaches artifacts to immutable `v*` GitHub Releases, and supports tokenless PyPI Trusted Publishing with PEP 740 attestations.
- **Minimal attack surface:** The C99 library has **zero external dependencies** (pure C99 + `libc`/`libm`); the Python package depends only on `numpy` at runtime, with zero `eval`/`pickle`/network calls anywhere.

---

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities. Use GitHub Private Vulnerability Reporting (Security tab -> *Report a vulnerability*) so issues can be triaged, patched, and disclosed responsibly.

---

## Automated Verification & Literature Basis

Every CI push executes:
1. **AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`)** adversarial harness ([`tests/asan_fuzz.c`](tests/asan_fuzz.c)) across all 5 Matryoshka dimensions (`128..1024-d`), edge counts (`n ∈ {1, 15, 16, 37}`), `NULL`/`SIZE_MAX` guards, and `NaN`/`±Inf`/`FLT_MAX`-poisoned inputs on both macOS ARM64 (NEON) and Linux x86_64 (scalar).
2. **Adversarial Python security test suite** ([`tests/test_security.py`](tests/test_security.py)) covering planted `.dylib` hijack attempts, symlink/permission attacks, tampered `meta.json`, FTS5/SQL injection payloads, FFI undersized-buffer rejection, and poisoned `mmap` metadata.

### Verified Security References
- Ladisa et al., *SoK: Taxonomy of Attacks on Open-Source Software Supply Chains*, IEEE S&P 2023 ([doi:10.1109/sp46215.2023.10179304](https://doi.org/10.1109/sp46215.2023.10179304)) — open-source dependency, build pipeline, and CI supply-chain attack taxonomy motivating dependency minimization and SHA-pinned workflows.
- Cowan et al., *StackGuard: Automatic Adaptive Detection and Prevention of Buffer-Overflow Attacks* ([OpenAlex W1655226010](https://openalex.org/W1655226010)) — runtime stack canary defense (`-fstack-protector-strong`).
- Song et al., *SoK: Sanitizing for Security*, IEEE S&P 2019 ([doi:10.1109/sp.2019.00010](https://doi.org/10.1109/sp.2019.00010)) — systematic sanitizer coverage of spatial, temporal, and undefined-behavior memory errors in C/C++.
- Duck & Yap, *EffectiveSan: Type and Memory Error Detection Using Dynamically Typed C/C++*, ACM PLDI 2018 ([doi:10.1145/3192366.3192388](https://doi.org/10.1145/3192366.3192388)) — runtime bounds and type-confusion error classes in C.
- Kostya Serebryany et al., *GWP-ASan: Sampling-Based Detection of Memory-Safety Bugs in Production*, ICSE 2024 ([doi:10.1145/3639477.3640328](https://doi.org/10.1145/3639477.3640328)) — guard-page heap buffer overflow and use-after-free detection.
- Zhou et al., *Fat Pointers for Temporal Memory Safety of C*, PACMPL 2023 ([doi:10.1145/3586038](https://doi.org/10.1145/3586038)) — temporal & spatial safety invariants across C boundaries.
- *Private Projection Preserving Sketch* ([arXiv:2009.02668](https://arxiv.org/abs/2009.02668)) — privacy-preserving subspace projection sketching bounds for vector retrieval.
