from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import json
import platform
import sqlite3
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from hadamard_index import (
    HadamardStore,
    IVFRaBitQIndex,
    encode_rabitq_1bit,
    encode_rabitq_4bit_split,
    encode_rabitq_subspace,
    fastscan_pack_blocks,
    fit_principal_subspace,
    quantize_int8,
    rabitq_search_packed_topk,
)


@dataclass
class BaselineRow:
    dataset: str
    library: str
    method: str
    n: int
    dim: int
    bytes_per_vec: int
    recall_at_10: float
    recall_at_20: float
    p50_ms: float
    p95_ms: float
    serial_qps: float
    build_sec: float


def _cpu_brand() -> str:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return out
    return platform.processor() or platform.machine()


def _recall(pred: SequenceInt, truth: npt.NDArray[np.int64], k: int) -> float:
    return len({int(x) for x in pred[:k]} & {int(x) for x in truth[:k]}) / float(k)


SequenceInt = list[int] | npt.NDArray[np.int64]


def _exact_gt(
    corpus: npt.NDArray[np.float32],
    queries: npt.NDArray[np.float32],
    top_k: int = 20,
) -> npt.NDArray[np.int64]:
    sims = queries @ corpus.T
    part = np.argpartition(-sims, top_k - 1, axis=1)[:, :top_k]
    rows = np.arange(queries.shape[0])[:, None]
    order = np.argsort(-sims[rows, part], axis=1)
    return part[rows, order].astype(np.int64)


def _time_queries(
    fn: Any,
    queries: npt.NDArray[np.float32],
    gt: npt.NDArray[np.int64],
    warmup: int = 5,
) -> tuple[float, float, float, float]:
    for w in range(min(warmup, len(queries))):
        fn(queries[w])
    r10: list[float] = []
    r20: list[float] = []
    lat: list[float] = []
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for qi in range(len(queries)):
            t0 = time.perf_counter()
            pred = fn(queries[qi])
            lat.append((time.perf_counter() - t0) * 1000.0)
            r10.append(_recall(pred, gt[qi], 10))
            r20.append(_recall(pred, gt[qi], 20))
    finally:
        if was_enabled:
            gc.enable()
    p50 = float(np.percentile(lat, 50))
    p95 = float(np.percentile(lat, 95))
    return float(np.mean(r10)), float(np.mean(r20)), p50, p95


def _record(
    rows: list[BaselineRow],
    dataset: str,
    library: str,
    method: str,
    n: int,
    dim: int,
    bpv: int,
    r10: float,
    r20: float,
    p50: float,
    p95: float,
    build_sec: float,
) -> None:
    row = BaselineRow(
        dataset=dataset,
        library=library,
        method=method,
        n=n,
        dim=dim,
        bytes_per_vec=bpv,
        recall_at_10=round(r10, 4),
        recall_at_20=round(r20, 4),
        p50_ms=round(p50, 3),
        p95_ms=round(p95, 3),
        serial_qps=round(1000.0 / max(p50, 1e-6), 1),
        build_sec=round(build_sec, 2),
    )
    rows.append(row)
    print(
        f"  {row.library:14s} | {row.method:36s} | {row.bytes_per_vec:4d} B/v "
        f"| R@10={row.recall_at_10:6.3f} | R@20={row.recall_at_20:6.3f} "
        f"| p50={row.p50_ms:6.3f} ms | p95={row.p95_ms:6.3f} ms | build={row.build_sec:5.2f}s"
    )


def run_dim_suite(
    raw_vecs: npt.NDArray[np.float32],
    dim: int,
    n_queries: int,
    dataset_label: str,
    run_sqlite_vec: bool,
) -> list[BaselineRow]:
    sliced = np.ascontiguousarray(raw_vecs[:, :dim], dtype=np.float32)
    norms = np.maximum(np.linalg.norm(sliced, axis=1, keepdims=True), np.float32(1e-8))
    unit = (sliced / norms).astype(np.float32)

    corpus = np.ascontiguousarray(unit[:-1000], dtype=np.float32)
    queries = np.ascontiguousarray(unit[-1000 : -1000 + n_queries], dtype=np.float32)
    n = int(corpus.shape[0])
    print(f"\n=== Real Embeddings: {dataset_label} | N={n:,} | D={dim} | Q={n_queries} ===")
    gt = _exact_gt(corpus, queries, top_k=20)
    rows: list[BaselineRow] = []

    centroid = corpus.mean(axis=0).astype(np.float32)
    scratch = np.empty(n, dtype=np.uint16)

    t0 = time.perf_counter()
    basis8 = fit_principal_subspace(corpus, rank=8, max_samples=16_384, seed=42)
    sub1 = encode_rabitq_subspace(corpus, basis8, bits_per_dim=1, hadamard=2)
    b_sub1 = time.perf_counter() - t0
    r10, r20, p50, p95 = _time_queries(
        lambda q: rabitq_search_packed_topk(
            sub1.packed_codes,
            n,
            q,
            256,
            20,
            dim=dim,
            bits_per_dim=1,
            factors=sub1.factors,
            subspace_q14=sub1.subspace_q14,
            basis_u=basis8,
            hadamard=2,
            scratch=scratch,
        )[0],
        queries,
        gt,
    )
    bpv_sub1 = round((sub1.packed_codes.nbytes + sub1.factors.nbytes + sub1.subspace_q14.nbytes) / n)
    _record(
        rows,
        dataset_label,
        "hadamard-index",
        "Flat 1-bit PCA-8 (zero int8)",
        n,
        dim,
        bpv_sub1,
        r10,
        r20,
        p50,
        p95,
        b_sub1,
    )

    t0 = time.perf_counter()
    enc4 = encode_rabitq_4bit_split(corpus, basis_u=basis8, hadamard=2)
    b_4b = time.perf_counter() - t0
    r10, r20, p50, p95 = _time_queries(
        lambda q: rabitq_search_packed_topk(
            enc4.packed_hi2,
            n,
            q,
            256,
            20,
            dim=dim,
            bits_per_dim=4,
            factors=enc4.f_coarse,
            subspace_q14=enc4.subspace_q14,
            lo2_codes=enc4.lo2_codes,
            f_fine=enc4.f_fine,
            basis_u=basis8,
            hadamard=2,
            scratch=scratch,
        )[0],
        queries,
        gt,
    )
    assert enc4.subspace_q14 is not None
    bpv_4b = round(
        (
            enc4.packed_hi2.nbytes
            + enc4.lo2_codes.nbytes
            + enc4.f_coarse.nbytes
            + enc4.f_fine.nbytes
            + enc4.subspace_q14.nbytes
        )
        / n
    )
    _record(
        rows,
        dataset_label,
        "hadamard-index",
        "Flat 4-bit Split PCA-8 (zero int8)",
        n,
        dim,
        bpv_4b,
        r10,
        r20,
        p50,
        p95,
        b_4b,
    )

    t0 = time.perf_counter()
    enc1 = encode_rabitq_1bit(corpus, centroid=centroid, hadamard=2)
    pk1 = fastscan_pack_blocks(enc1.codes)
    i8, _ = quantize_int8(corpus)
    b_1i8 = time.perf_counter() - t0
    r10, r20, p50, p95 = _time_queries(
        lambda q: rabitq_search_packed_topk(
            pk1,
            n,
            q,
            256,
            20,
            dim=dim,
            bits_per_dim=1,
            factors=enc1.factors,
            proj_mu=enc1.proj_mu,
            int8_vecs=i8,
            centroid=centroid,
            hadamard=2,
            scratch=scratch,
        )[0],
        queries,
        gt,
    )
    assert enc1.proj_mu is not None
    bpv_1i8 = round((pk1.nbytes + enc1.factors.nbytes + enc1.proj_mu.nbytes + i8.nbytes) / n)
    _record(
        rows, dataset_label, "hadamard-index", "Flat 1-bit Packed + int8", n, dim, bpv_1i8, r10, r20, p50, p95, b_1i8
    )

    t0 = time.perf_counter()
    ivf4 = IVFRaBitQIndex.build(corpus, n_lists=128, bits_per_dim=4, store_int8=False, hadamard=2, seed=42)
    b_ivf4 = time.perf_counter() - t0
    for nprobe in (16, 24):
        r10, r20, p50, p95 = _time_queries(
            lambda q, np_=nprobe: ivf4.search(q, out_k=20, nprobe=np_, cand_k=256)[0],
            queries,
            gt,
        )
        _record(
            rows,
            dataset_label,
            "hadamard-index",
            f"IVF-128 (p={nprobe}) 4-bit Split",
            n,
            dim,
            round(ivf4.bytes_per_vector),
            r10,
            r20,
            p50,
            p95,
            b_ivf4,
        )

    t0 = time.perf_counter()
    ivf1 = IVFRaBitQIndex.build(corpus, n_lists=128, bits_per_dim=1, store_int8=True, hadamard=2, seed=42)
    b_ivf1 = time.perf_counter() - t0
    for nprobe in (16, 24):
        r10, r20, p50, p95 = _time_queries(
            lambda q, np_=nprobe: ivf1.search(q, out_k=20, nprobe=np_, cand_k=256)[0],
            queries,
            gt,
        )
        _record(
            rows,
            dataset_label,
            "hadamard-index",
            f"IVF-128 (p={nprobe}) 1-bit + int8",
            n,
            dim,
            round(ivf1.bytes_per_vector),
            r10,
            r20,
            p50,
            p95,
            b_ivf1,
        )

    with tempfile.TemporaryDirectory(prefix="hi_store_bench_") as td:
        store_dir = Path(td) / "store_1b_i8"
        t0 = time.perf_counter()
        st = HadamardStore(store_dir, dim=dim, bits_per_dim=1, store_int8=True, centroid=centroid)
        try:
            st.add([str(i) for i in range(n)], corpus)
            b_st = time.perf_counter() - t0
            r10, r20, p50, p95 = _time_queries(
                lambda q: [int(h["doc_id"]) for h in st.search(q, top_k=20, cand_k=256)],
                queries,
                gt,
            )
            st_bpv = round(float(st.stats()["bytes_per_vector"]))
            _record(
                rows,
                dataset_label,
                "hadamard-index",
                "HadamardStore 1-bit+int8 (+SQLite)",
                n,
                dim,
                st_bpv,
                r10,
                r20,
                p50,
                p95,
                b_st,
            )
        finally:
            st.close()

        store4_dir = Path(td) / "store_4b"
        t0 = time.perf_counter()
        st4 = HadamardStore(store4_dir, dim=dim, bits_per_dim=4, store_int8=False, centroid=centroid)
        try:
            st4.add([str(i) for i in range(n)], corpus)
            b_st4 = time.perf_counter() - t0
            r10, r20, p50, p95 = _time_queries(
                lambda q: [int(h["doc_id"]) for h in st4.search(q, top_k=20, cand_k=256)],
                queries,
                gt,
            )
            st4_bpv = round(float(st4.stats()["bytes_per_vector"]))
            _record(
                rows,
                dataset_label,
                "hadamard-index",
                "HadamardStore 4-bit Split (+SQLite)",
                n,
                dim,
                st4_bpv,
                r10,
                r20,
                p50,
                p95,
                b_st4,
            )
        finally:
            st4.close()

    try:
        faiss: Any = importlib.import_module("faiss")

        faiss.omp_set_num_threads(1)

        t0 = time.perf_counter()
        idx_flat = faiss.IndexFlatIP(dim)
        idx_flat.add(corpus)
        b_flat = time.perf_counter() - t0
        r10, r20, p50, p95 = _time_queries(lambda q: idx_flat.search(q[None, :], 20)[1][0], queries, gt)
        _record(
            rows,
            dataset_label,
            f"faiss {faiss.__version__}",
            "IndexFlatIP (float32 exact)",
            n,
            dim,
            dim * 4,
            r10,
            r20,
            p50,
            p95,
            b_flat,
        )

        t0 = time.perf_counter()
        idx_sq8 = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
        idx_sq8.train(corpus)
        idx_sq8.add(corpus)
        b_sq8 = time.perf_counter() - t0
        r10, r20, p50, p95 = _time_queries(lambda q: idx_sq8.search(q[None, :], 20)[1][0], queries, gt)
        _record(
            rows,
            dataset_label,
            f"faiss {faiss.__version__}",
            "IndexScalarQuantizer (SQ8 flat)",
            n,
            dim,
            dim,
            r10,
            r20,
            p50,
            p95,
            b_sq8,
        )

        t0 = time.perf_counter()
        q_ivf = faiss.IndexFlatIP(dim)
        idx_ivf_sq8 = faiss.IndexIVFScalarQuantizer(
            q_ivf, dim, 128, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
        idx_ivf_sq8.train(corpus)
        idx_ivf_sq8.add(corpus)
        b_ivf_sq8 = time.perf_counter() - t0
        for nprobe in (16, 24):
            idx_ivf_sq8.nprobe = nprobe
            r10, r20, p50, p95 = _time_queries(lambda q: idx_ivf_sq8.search(q[None, :], 20)[1][0], queries, gt)
            _record(
                rows,
                dataset_label,
                f"faiss {faiss.__version__}",
                f"IndexIVFSQ8 (128 lists, p={nprobe})",
                n,
                dim,
                dim + 8,
                r10,
                r20,
                p50,
                p95,
                b_ivf_sq8,
            )

        if hasattr(faiss, "IndexIVFRaBitQ"):
            for nb in (1, 4):
                t0 = time.perf_counter()
                q_rbq = faiss.IndexFlatIP(dim)
                idx_rbq = faiss.IndexIVFRaBitQ(q_rbq, dim, 128, faiss.METRIC_INNER_PRODUCT, True, nb)
                idx_rbq.train(corpus)
                idx_rbq.add(corpus)
                b_rbq = time.perf_counter() - t0
                params = faiss.IVFRaBitQSearchParameters(nprobe=24, qb=8)
                r10, r20, p50, p95 = _time_queries(
                    lambda q, ix=idx_rbq, sp=params: ix.search(q[None, :], 20, params=sp)[1][0],
                    queries,
                    gt,
                )
                bpv_rbq = round((dim * nb) / 8) + 16
                _record(
                    rows,
                    dataset_label,
                    f"faiss {faiss.__version__}",
                    f"IndexIVFRaBitQ {nb}-bit (128, p=24)",
                    n,
                    dim,
                    bpv_rbq,
                    r10,
                    r20,
                    p50,
                    p95,
                    b_rbq,
                )

        if hasattr(faiss, "IndexIVFRaBitQFastScan"):
            for nb in (1, 4):
                t0 = time.perf_counter()
                q_fs = faiss.IndexFlatIP(dim)
                idx_fs = faiss.IndexIVFRaBitQFastScan(q_fs, dim, 128, faiss.METRIC_INNER_PRODUCT, 32, True, nb)
                idx_fs.train(corpus)
                idx_fs.add(corpus)
                b_fs = time.perf_counter() - t0
                idx_fs.nprobe = 24
                r10, r20, p50, p95 = _time_queries(
                    lambda q, ix=idx_fs: ix.search(q[None, :], 20)[1][0],
                    queries,
                    gt,
                )
                bpv_fs = round((dim * nb) / 8) + 16
                _record(
                    rows,
                    dataset_label,
                    f"faiss {faiss.__version__}",
                    f"IndexIVFRaBitQFastScan {nb}b (p=24)",
                    n,
                    dim,
                    bpv_fs,
                    r10,
                    r20,
                    p50,
                    p95,
                    b_fs,
                )
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        print(f"  [faiss skipped: {exc}]")

    if run_sqlite_vec:
        try:
            sqlite_vec: Any = importlib.import_module("sqlite_vec")

            sv_q = min(20, n_queries)
            conn = sqlite3.connect(":memory:")
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            t0 = time.perf_counter()
            conn.execute(f"CREATE VIRTUAL TABLE vec_f32 USING vec0(emb float[{dim}] distance_metric=cosine)")
            conn.executemany(
                "INSERT INTO vec_f32(rowid, emb) VALUES (?, ?)",
                [(i, corpus[i].tobytes()) for i in range(n)],
            )
            conn.commit()
            b_sv = time.perf_counter() - t0
            r10, r20, p50, p95 = _time_queries(
                lambda q: [
                    int(r[0])
                    for r in conn.execute(
                        "SELECT rowid FROM vec_f32 WHERE emb MATCH ? AND k = 20", (q.tobytes(),)
                    ).fetchall()
                ],
                queries[:sv_q],
                gt[:sv_q],
                warmup=2,
            )
            _record(
                rows,
                dataset_label,
                f"sqlite-vec {sqlite_vec.__version__}",
                "vec0 float32 exact",
                n,
                dim,
                dim * 4,
                r10,
                r20,
                p50,
                p95,
                b_sv,
            )

            t0 = time.perf_counter()
            conn.execute(f"CREATE VIRTUAL TABLE vec_i8 USING vec0(emb int8[{dim}] distance_metric=cosine)")
            conn.executemany(
                "INSERT INTO vec_i8(rowid, emb) VALUES (?, vec_int8(?))",
                [(i, i8[i].tobytes()) for i in range(n)],
            )
            conn.commit()
            b_sv8 = time.perf_counter() - t0
            r10, r20, p50, p95 = _time_queries(
                lambda q: [
                    int(r[0])
                    for r in conn.execute(
                        "SELECT rowid FROM vec_i8 WHERE emb MATCH vec_int8(?) AND k = 20",
                        (quantize_int8(q[None, :])[0][0].tobytes(),),
                    ).fetchall()
                ],
                queries[:sv_q],
                gt[:sv_q],
                warmup=2,
            )
            _record(
                rows,
                dataset_label,
                f"sqlite-vec {sqlite_vec.__version__}",
                "vec0 int8",
                n,
                dim,
                dim,
                r10,
                r20,
                p50,
                p95,
                b_sv8,
            )
            conn.close()
        except (ImportError, sqlite3.Error, RuntimeError, ValueError, OSError) as exc:
            print(f"  [sqlite-vec skipped: {exc}]")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--dims", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--no-sqlite-vec", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    vecs = np.load(args.embeddings).astype(np.float32, copy=False)
    all_rows: list[BaselineRow] = []
    for d in args.dims:
        label = f"DBpedia OpenAI-3-small ({d}-d)"
        all_rows.extend(run_dim_suite(vecs, d, args.queries, label, not args.no_sqlite_vec))

    if args.json is not None:
        payload = {
            "hardware": _cpu_brand(),
            "platform": platform.platform(),
            "dataset_source": "Qdrant/dbpedia-entities-openai3-text-embedding-3-small-512-100K",
            "threads": 1,
            "queries": args.queries,
            "rows": [asdict(r) for r in all_rows],
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {len(all_rows)} rows to {args.json}")


if __name__ == "__main__":
    main()
