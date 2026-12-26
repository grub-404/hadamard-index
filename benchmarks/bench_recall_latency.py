"""Reproducible Recall-vs-Latency-vs-Memory Pareto benchmark suite for hadamard-index.

Measures exact Recall@10, Recall@20, Stage-1 Recall@128, Cosine Estimation RMSE,
Apple Silicon NEON p50/p95 query latency (ms), and memory footprint (bytes/vector)
against exact float32 brute-force ground truth across:
  - Distributions: anisotropic (realistic neural embedding cone + power-law spectrum),
    clustered (64-cluster Gaussian mixture on S^{D-1}), and isotropic.
  - Matryoshka dimensions: 256-d, 512-d, 768-d.
  - Scales: 100k and 500k vectors.

Usage:
  PYTHONPATH=src python3 benchmarks/bench_recall_latency.py --json benchmarks/results.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from hadamard_index import (
    IVFRaBitQIndex,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    encode_rabitq_4bit_split,
    encode_rabitq_subspace,
    fastscan_pack_blocks,
    fit_principal_subspace,
    hamming_search_topk,
    native_scan_available,
    quantize_int8,
    rabitq_search_packed_topk,
    rabitq_search_topk,
)


@dataclass
class BenchRow:
    dataset: str
    n: int
    dim: int
    method: str
    bytes_per_vec: int
    total_mb: float
    cand_k: int
    recall_at_10: float
    recall_at_20: float
    stage1_recall_at_128: float
    cos_rmse_top20: float
    p50_ms: float
    p95_ms: float
    qps: float


def _cpu_brand() -> str:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return out
    return platform.processor() or platform.machine()


def make_dataset(
    kind: str,
    n: int,
    dim: int,
    n_queries: int,
    seed: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Generate reproducible unit-norm corpus (N, D) and realistic queries (Q, D)."""
    rng = np.random.default_rng(seed)

    if kind == "isotropic":
        corpus = rng.standard_normal((n, dim)).astype(np.float32)
        corpus = (corpus / np.linalg.norm(corpus, axis=1, keepdims=True)).astype(np.float32)
        base = corpus[rng.integers(0, n, size=n_queries)]
        noise = rng.standard_normal((n_queries, dim)).astype(np.float32)
        noise = (noise / np.linalg.norm(noise, axis=1, keepdims=True)).astype(np.float32)
        queries = (np.float32(0.72) * base + np.float32(0.69) * noise).astype(np.float32)
        queries = (queries / np.linalg.norm(queries, axis=1, keepdims=True)).astype(np.float32)
        return corpus, queries

    if kind == "anisotropic":
        # Realistic neural embedding geometry (EmbeddingGemma / BERT / OpenAI):
        # 1. Shared positive cone mean (||mu|| ~ 0.65),
        # 2. Power-law singular value decay sigma_k ~ (k + 1)^(-0.55) across coordinate axes,
        # 3. Top-8 outlier coordinates (Matryoshka/Transformer channel spikes).
        mean_dir = rng.standard_normal(dim).astype(np.float32)
        mean_dir = (mean_dir / np.float32(np.linalg.norm(mean_dir))).astype(np.float32)
        spectrum = (np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.55)).astype(np.float32)
        spectrum[:8] *= np.float32(2.5)
        spectrum = (spectrum / np.float32(np.linalg.norm(spectrum))).astype(np.float32)
        raw = (rng.standard_normal((n, dim)).astype(np.float32) * spectrum[None, :]).astype(np.float32)
        corpus = (np.float32(0.68) * mean_dir[None, :] + np.float32(1.05) * raw).astype(np.float32)
        corpus = (corpus / np.linalg.norm(corpus, axis=1, keepdims=True)).astype(np.float32)

        base = corpus[rng.integers(0, n, size=n_queries)]
        q_raw = (rng.standard_normal((n_queries, dim)).astype(np.float32) * spectrum[None, :]).astype(np.float32)
        queries = (base + np.float32(0.35) * q_raw).astype(np.float32)
        queries = (queries / np.linalg.norm(queries, axis=1, keepdims=True)).astype(np.float32)
        return corpus, queries

    if kind == "clustered":
        # 64 semantic topic clusters on S^{D-1} with shared global drift + anisotropic intra-cluster covariance.
        n_clusters = 64
        global_dir = rng.standard_normal(dim).astype(np.float32)
        global_dir = (global_dir / np.float32(np.linalg.norm(global_dir))).astype(np.float32)
        centers = (
            np.float32(0.45) * global_dir[None, :]
            + np.float32(0.9) * rng.standard_normal((n_clusters, dim)).astype(np.float32)
        ).astype(np.float32)
        centers = (centers / np.linalg.norm(centers, axis=1, keepdims=True)).astype(np.float32)

        spectrum = (np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.4)).astype(np.float32)
        spectrum = (spectrum / np.float32(np.linalg.norm(spectrum))).astype(np.float32)
        assign = rng.integers(0, n_clusters, size=n)
        intra = (rng.standard_normal((n, dim)).astype(np.float32) * spectrum[None, :]).astype(np.float32)
        corpus = (centers[assign] + np.float32(0.65) * intra).astype(np.float32)
        corpus = (corpus / np.linalg.norm(corpus, axis=1, keepdims=True)).astype(np.float32)

        q_idx = rng.integers(0, n, size=n_queries)
        q_noise = (rng.standard_normal((n_queries, dim)).astype(np.float32) * spectrum[None, :]).astype(np.float32)
        queries = (corpus[q_idx] + np.float32(0.30) * q_noise).astype(np.float32)
        queries = (queries / np.linalg.norm(queries, axis=1, keepdims=True)).astype(np.float32)
        return corpus, queries

    raise ValueError(f"Unknown dataset kind: {kind}")


def exact_ground_truth(
    corpus: npt.NDArray[np.float32],
    queries: npt.NDArray[np.float32],
    top_k: int = 20,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """Exact float32 brute-force cosine ground truth via BLAS matmul."""
    sims = queries @ corpus.T
    idx_part = np.argpartition(-sims, top_k - 1, axis=1)[:, :top_k]
    rows = np.arange(queries.shape[0])[:, None]
    part_sims = sims[rows, idx_part]
    order = np.argsort(-part_sims, axis=1)
    gt_idx = idx_part[rows, order].astype(np.int64)
    gt_cos = part_sims[rows, order].astype(np.float32)
    return gt_idx, gt_cos


def _recall(pred: npt.NDArray[np.int64], truth: npt.NDArray[np.int64], k: int) -> float:
    return len(set(pred[:k].tolist()) & set(truth[:k].tolist())) / float(k)


def bench_scenario(
    dataset: str,
    n: int,
    dim: int,
    n_queries: int,
    cand_k: int,
    seed: int,
) -> list[BenchRow]:
    print(f"\n=== Scenario: {dataset} | N={n:,} | D={dim} | Q={n_queries} | cand_k={cand_k} ===")
    corpus, queries = make_dataset(dataset, n, dim, n_queries, seed)
    t_gt0 = time.perf_counter()
    gt_idx, _gt_cos = exact_ground_truth(corpus, queries, top_k=20)
    print(f"Exact float32 ground truth computed in {time.perf_counter() - t_gt0:.2f}s")

    centroid = corpus.mean(axis=0).astype(np.float32)
    scratch = np.empty(n, dtype=np.uint16)

    enc_raw = encode_rabitq_1bit(corpus, centroid=None, hadamard=0)
    enc_v1 = encode_rabitq_1bit(corpus, centroid=None, hadamard=1)
    enc_r1_unc = encode_rabitq_1bit(corpus, centroid=None, hadamard=2)
    enc_r1_cen = encode_rabitq_1bit(corpus, centroid=centroid, hadamard=2)
    enc_r2_cen = encode_rabitq_2bit(corpus, centroid=centroid, hadamard=2)
    packed_r1_cen = fastscan_pack_blocks(enc_r1_cen.codes)
    packed_r2_cen = fastscan_pack_blocks(enc_r2_cen.codes)
    basis8 = fit_principal_subspace(corpus, rank=8, max_samples=16_384, seed=seed)
    enc_sub8_1b = encode_rabitq_subspace(corpus, basis8, bits_per_dim=1, hadamard=2)
    enc_sub8_2b = encode_rabitq_subspace(corpus, basis8, bits_per_dim=2, hadamard=2)
    enc_4b_cen = encode_rabitq_4bit_split(corpus, centroid=centroid, hadamard=2)
    enc_4b_sub8 = encode_rabitq_4bit_split(corpus, basis_u=basis8, hadamard=2)
    i8_vecs, _ = quantize_int8(corpus)

    rows: list[BenchRow] = []

    def _record_row(
        name: str,
        bytes_per_vec: int,
        eff_cand_k: int,
        r10_list: list[float],
        r20_list: list[float],
        r128_list: list[float],
        sq_errs: list[float],
        lat_ms: list[float],
    ) -> None:
        p50 = float(np.percentile(lat_ms, 50))
        p95 = float(np.percentile(lat_ms, 95))
        rmse = float(np.sqrt(np.mean(sq_errs))) if sq_errs else float("nan")
        row = BenchRow(
            dataset=dataset,
            n=n,
            dim=dim,
            method=name,
            bytes_per_vec=bytes_per_vec,
            total_mb=round((n * bytes_per_vec) / (1024.0 * 1024.0), 2),
            cand_k=eff_cand_k,
            recall_at_10=round(float(np.mean(r10_list)), 4),
            recall_at_20=round(float(np.mean(r20_list)), 4),
            stage1_recall_at_128=round(float(np.mean(r128_list)), 4),
            cos_rmse_top20=round(rmse, 4) if not np.isnan(rmse) else -1.0,
            p50_ms=round(p50, 3),
            p95_ms=round(p95, 3),
            qps=round(1000.0 / max(p50, 1e-6), 1),
        )
        rows.append(row)
        print(
            f"  {row.method:40s} | {row.bytes_per_vec:4d} B/v | R@10={row.recall_at_10:6.3f} "
            f"| R@20={row.recall_at_20:6.3f} | S1@128={row.stage1_recall_at_128:6.3f} "
            f"| RMSE={row.cos_rmse_top20:6.4f} | p50={row.p50_ms:6.3f} ms"
        )

    def eval_method(
        name: str,
        bytes_per_vec: int,
        codes: npt.NDArray[np.uint8],
        bits_per_dim: int,
        factors: npt.NDArray[np.float32] | None,
        proj_mu: npt.NDArray[np.float32] | None,
        int8_v: npt.NDArray[np.int8] | None,
        cent: npt.NDArray[np.float32] | None,
        hadamard: int,
        use_hamming: bool = False,
        eff_cand_k: int = cand_k,
    ) -> None:
        if use_hamming:
            _ = hamming_search_topk(codes, queries[0], 20, hadamard=hadamard, scratch=scratch)
        else:
            _ = rabitq_search_topk(
                codes,
                queries[0],
                eff_cand_k,
                20,
                dim=dim,
                bits_per_dim=bits_per_dim,
                factors=factors,
                proj_mu=proj_mu,
                int8_vecs=int8_v,
                centroid=cent,
                hadamard=hadamard,
                scratch=scratch,
            )

        lat_ms: list[float] = []
        r10_list: list[float] = []
        r20_list: list[float] = []
        r128_list: list[float] = []
        sq_errs: list[float] = []

        for qi in range(n_queries):
            q = queries[qi]
            t0 = time.perf_counter()
            if use_hamming:
                idx, _d = hamming_search_topk(codes, q, 20, hadamard=hadamard, scratch=scratch)
                sc = np.zeros(len(idx), dtype=np.float32)
            else:
                idx, sc = rabitq_search_topk(
                    codes,
                    q,
                    eff_cand_k,
                    20,
                    dim=dim,
                    bits_per_dim=bits_per_dim,
                    factors=factors,
                    proj_mu=proj_mu,
                    int8_vecs=int8_v,
                    centroid=cent,
                    hadamard=hadamard,
                    scratch=scratch,
                )
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            r10_list.append(_recall(idx, gt_idx[qi], 10))
            r20_list.append(_recall(idx, gt_idx[qi], 20))

            if use_hamming:
                s1_idx, _ = hamming_search_topk(codes, q, 128, hadamard=hadamard, scratch=scratch)
            else:
                s1_idx, _ = rabitq_search_topk(
                    codes,
                    q,
                    128,
                    128,
                    dim=dim,
                    bits_per_dim=bits_per_dim,
                    factors=factors,
                    proj_mu=proj_mu,
                    int8_vecs=None,
                    centroid=cent,
                    hadamard=hadamard,
                    scratch=scratch,
                )
            r128_list.append(len(set(s1_idx.tolist()) & set(gt_idx[qi, :10].tolist())) / 10.0)

            if not use_hamming and len(idx) > 0:
                true_c = corpus[idx] @ q
                sq_errs.append(float(np.mean((sc - true_c) ** 2)))

        _record_row(name, bytes_per_vec, eff_cand_k, r10_list, r20_list, r128_list, sq_errs, lat_ms)

    def eval_packed(
        name: str,
        bytes_per_vec: int,
        packed_codes: npt.NDArray[np.uint8],
        bits_per_dim: int,
        factors: npt.NDArray[np.float32] | None,
        proj_mu: npt.NDArray[np.float32] | None = None,
        subspace_q14: npt.NDArray[np.int16] | None = None,
        basis_u: npt.NDArray[np.float32] | None = None,
        lo2_codes: npt.NDArray[np.uint8] | None = None,
        f_fine: npt.NDArray[np.float32] | None = None,
        int8_v: npt.NDArray[np.int8] | None = None,
        cent: npt.NDArray[np.float32] | None = None,
        hadamard: int = 2,
        eff_cand_k: int = cand_k,
    ) -> None:
        _ = rabitq_search_packed_topk(
            packed_codes,
            n,
            queries[0],
            eff_cand_k,
            20,
            dim=dim,
            bits_per_dim=bits_per_dim,
            factors=factors,
            proj_mu=proj_mu,
            subspace_q14=subspace_q14,
            lo2_codes=lo2_codes,
            f_fine=f_fine,
            int8_vecs=int8_v,
            centroid=cent,
            basis_u=basis_u,
            hadamard=hadamard,
            scratch=scratch,
        )

        lat_ms: list[float] = []
        r10_list: list[float] = []
        r20_list: list[float] = []
        r128_list: list[float] = []
        sq_errs: list[float] = []

        for qi in range(n_queries):
            q = queries[qi]
            t0 = time.perf_counter()
            idx, sc = rabitq_search_packed_topk(
                packed_codes,
                n,
                q,
                eff_cand_k,
                20,
                dim=dim,
                bits_per_dim=bits_per_dim,
                factors=factors,
                proj_mu=proj_mu,
                subspace_q14=subspace_q14,
                lo2_codes=lo2_codes,
                f_fine=f_fine,
                int8_vecs=int8_v,
                centroid=cent,
                basis_u=basis_u,
                hadamard=hadamard,
                scratch=scratch,
            )
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            r10_list.append(_recall(idx, gt_idx[qi], 10))
            r20_list.append(_recall(idx, gt_idx[qi], 20))

            s1_idx, _ = rabitq_search_packed_topk(
                packed_codes,
                n,
                q,
                128,
                128,
                dim=dim,
                bits_per_dim=bits_per_dim,
                factors=factors,
                proj_mu=proj_mu,
                subspace_q14=subspace_q14,
                lo2_codes=None,
                f_fine=None,
                int8_vecs=None,
                centroid=cent,
                basis_u=basis_u,
                hadamard=hadamard,
                scratch=scratch,
            )
            r128_list.append(len(set(s1_idx.tolist()) & set(gt_idx[qi, :10].tolist())) / 10.0)
            if len(idx) > 0:
                true_c = corpus[idx] @ q
                sq_errs.append(float(np.mean((sc - true_c) ** 2)))

        _record_row(name, bytes_per_vec, eff_cand_k, r10_list, r20_list, r128_list, sq_errs, lat_ms)

    def eval_ivf(
        name: str,
        ivf_index: IVFRaBitQIndex,
        nprobe: int,
        eff_cand_k: int = cand_k,
    ) -> None:
        _ = ivf_index.search(queries[0], out_k=20, nprobe=nprobe, cand_k=eff_cand_k)
        lat_ms: list[float] = []
        r10_list: list[float] = []
        r20_list: list[float] = []
        r128_list: list[float] = []
        sq_errs: list[float] = []

        for qi in range(n_queries):
            q = queries[qi]
            t0 = time.perf_counter()
            idx, sc = ivf_index.search(q, out_k=20, nprobe=nprobe, cand_k=eff_cand_k)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            r10_list.append(_recall(idx, gt_idx[qi], 10))
            r20_list.append(_recall(idx, gt_idx[qi], 20))

            s1_idx, _ = ivf_index.search(q, out_k=128, nprobe=nprobe, cand_k=128)
            r128_list.append(len(set(s1_idx.tolist()) & set(gt_idx[qi, :10].tolist())) / 10.0)
            if len(idx) > 0:
                true_c = corpus[idx] @ q
                sq_errs.append(float(np.mean((sc - true_c) ** 2)))

        _record_row(
            name,
            round(ivf_index.bytes_per_vector),
            eff_cand_k,
            r10_list,
            r20_list,
            r128_list,
            sq_errs,
            lat_ms,
        )

    b1 = dim // 8
    b2 = dim // 4
    if dim == 256:
        eval_method(
            "1-bit Raw Hamming (no rot)", b1, enc_raw.codes, 1, None, None, None, None, hadamard=0, use_hamming=True
        )
        eval_method("1-bit FWHT-v1 Hamming", b1, enc_v1.codes, 1, None, None, None, None, hadamard=1, use_hamming=True)
    eval_method("1-bit Raw Asym LUT (no rot)", b1, enc_raw.codes, 1, None, None, None, None, hadamard=0)
    eval_method("1-bit FWHT-v1 Asym LUT (v0.1 S1)", b1, enc_v1.codes, 1, None, None, None, None, hadamard=1)
    eval_method(
        "1-bit RaBitQ-v2 (uncentered)", b1 + 4, enc_r1_unc.codes, 1, enc_r1_unc.factors, None, None, None, hadamard=2
    )
    eval_method(
        "1-bit RaBitQ-v2 (orth-centroid)",
        b1 + 8,
        enc_r1_cen.codes,
        1,
        enc_r1_cen.factors,
        enc_r1_cen.proj_mu,
        None,
        centroid,
        hadamard=2,
    )
    eval_method(
        "2-bit Lloyd-Max RaBitQ-v2 (orth-cen)",
        b2 + 8,
        enc_r2_cen.codes,
        2,
        enc_r2_cen.factors,
        enc_r2_cen.proj_mu,
        None,
        centroid,
        hadamard=2,
    )
    eval_method("1-bit FWHT-v1 + int8 (v0.1)", b1 + dim, enc_v1.codes, 1, None, None, i8_vecs, None, hadamard=1)
    eval_method(
        "1-bit RaBitQ-v2 (orth-cen) + int8",
        b1 + 8 + dim,
        enc_r1_cen.codes,
        1,
        enc_r1_cen.factors,
        enc_r1_cen.proj_mu,
        i8_vecs,
        centroid,
        hadamard=2,
    )
    eval_method(
        "2-bit RaBitQ-v2 (orth-cen) + int8",
        b2 + 8 + dim,
        enc_r2_cen.codes,
        2,
        enc_r2_cen.factors,
        enc_r2_cen.proj_mu,
        i8_vecs,
        centroid,
        hadamard=2,
    )

    # --- v0.3 SOTA Pre-transposed, Rank-8 Subspace, Hierarchical 4-bit Split, and IVF-RaBitQ ---
    eval_packed(
        "1-bit RaBitQ-v3 Packed (orth-cen)",
        b1 + 8,
        packed_r1_cen,
        1,
        enc_r1_cen.factors,
        proj_mu=enc_r1_cen.proj_mu,
        cent=centroid,
    )
    eval_packed(
        "1-bit PCA-8 Subspace RaBitQ-v3",
        b1 + 4 + 16,
        enc_sub8_1b.packed_codes,
        1,
        enc_sub8_1b.factors,
        subspace_q14=enc_sub8_1b.subspace_q14,
        basis_u=basis8,
    )
    eval_packed(
        "2-bit RaBitQ-v3 Packed (orth-cen)",
        b2 + 8,
        packed_r2_cen,
        2,
        enc_r2_cen.factors,
        proj_mu=enc_r2_cen.proj_mu,
        cent=centroid,
    )
    eval_packed(
        "2-bit PCA-8 Subspace RaBitQ-v3",
        b2 + 4 + 16,
        enc_sub8_2b.packed_codes,
        2,
        enc_sub8_2b.factors,
        subspace_q14=enc_sub8_2b.subspace_q14,
        basis_u=basis8,
    )
    eval_packed(
        "4-bit Split (2+2) RaBitQ-v3 (orth)",
        2 * b2 + 12,
        enc_4b_cen.packed_hi2,
        4,
        enc_4b_cen.f_coarse,
        proj_mu=enc_4b_cen.proj_mu,
        lo2_codes=enc_4b_cen.lo2_codes,
        f_fine=enc_4b_cen.f_fine,
        cent=centroid,
    )
    eval_packed(
        "4-bit Split (2+2) PCA-8 RaBitQ-v3",
        2 * b2 + 8 + 16,
        enc_4b_sub8.packed_hi2,
        4,
        enc_4b_sub8.f_coarse,
        subspace_q14=enc_4b_sub8.subspace_q14,
        lo2_codes=enc_4b_sub8.lo2_codes,
        f_fine=enc_4b_sub8.f_fine,
        basis_u=basis8,
    )
    eval_packed(
        "1-bit RaBitQ-v3 Packed + int8",
        b1 + 8 + dim,
        packed_r1_cen,
        1,
        enc_r1_cen.factors,
        proj_mu=enc_r1_cen.proj_mu,
        int8_v=i8_vecs,
        cent=centroid,
    )
    eval_packed(
        "2-bit RaBitQ-v3 Packed + int8",
        b2 + 8 + dim,
        packed_r2_cen,
        2,
        enc_r2_cen.factors,
        proj_mu=enc_r2_cen.proj_mu,
        int8_v=i8_vecs,
        cent=centroid,
    )

    if dataset in ("clustered", "anisotropic"):
        n_lists = 64 if n <= 100_000 else 128
        nprobe = 12 if n <= 100_000 else 16
        ivf_4b = IVFRaBitQIndex.build(corpus, n_lists=n_lists, bits_per_dim=4, store_int8=False, seed=seed)
        eval_ivf(f"IVF-{n_lists} (p={nprobe}) 4-bit Split", ivf_4b, nprobe=nprobe)
        ivf_1b_i8 = IVFRaBitQIndex.build(corpus, n_lists=n_lists, bits_per_dim=1, store_int8=True, seed=seed)
        eval_ivf(f"IVF-{n_lists} (p={nprobe}) 1-bit + int8", ivf_1b_i8, nprobe=nprobe)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="hadamard-index Recall vs Latency vs Memory Pareto benchmark")
    parser.add_argument("--queries", type=int, default=50, help="Number of test queries per scenario")
    parser.add_argument("--cand-k", type=int, default=256, help="Stage-1 candidate pool size")
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed")
    parser.add_argument("--quick", action="store_true", help="Run fast 100k-only subset")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    cpu = _cpu_brand()
    print(f"hadamard-index Pareto Benchmark | CPU: {cpu} ({platform.machine()}) | NEON: {native_scan_available()}")

    scenarios: list[tuple[str, int, int, int]] = [
        ("anisotropic", 100_000, 256, args.cand_k),
        ("clustered", 100_000, 256, args.cand_k),
        ("isotropic", 100_000, 256, args.cand_k),
        ("anisotropic", 100_000, 512, args.cand_k),
        ("anisotropic", 100_000, 768, args.cand_k),
    ]
    if not args.quick:
        scenarios.append(("clustered", 500_000, 256, max(args.cand_k, 512)))

    all_rows: list[BenchRow] = []
    for idx, (kind, n, dim, ck) in enumerate(scenarios):
        all_rows.extend(bench_scenario(kind, n, dim, args.queries, ck, args.seed + idx * 17))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "cpu": cpu,
            "arch": platform.machine(),
            "native_neon": native_scan_available(),
            "queries": args.queries,
            "seed": args.seed,
            "rows": [asdict(r) for r in all_rows],
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON benchmark results to {args.json}")


if __name__ == "__main__":
    main()
