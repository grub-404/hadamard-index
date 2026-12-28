from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from hadamard_index import (
    HadamardStore,
    build_allow_bitmap,
    encode_rabitq_1bit,
    fastscan_pack_blocks,
    quantize_int8,
    rabitq_search_packed_topk,
)


def _unit_vecs(n: int, dim: int, seed: int) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x


def test_packed_general_filters_native_vs_numpy_parity() -> None:
    n = 137
    dim = 256
    vecs = _unit_vecs(n, dim, 42)
    enc = encode_rabitq_1bit(vecs, hadamard=2)
    packed = fastscan_pack_blocks(enc.codes)
    i8, _ = quantize_int8(vecs)

    allowed = [i for i in range(n) if i % 3 != 0]
    bmp = build_allow_bitmap(n, allowed)
    type_bits = np.asarray([(1 << (i % 6)) | (1 << 10 if i % 5 == 0 else 0) for i in range(n)], dtype=np.uint32)
    dates = np.asarray([0 if i % 9 == 0 else 20210101 + i * 17 for i in range(n)], dtype=np.int32)
    codes = np.asarray([i % 8 for i in range(n)], dtype=np.uint8)
    q = vecs[17]

    cases: list[dict[str, Any]] = [
        {"allow_bitmap": bmp},
        {"type_bits": type_bits, "type_mask": (1 << 1) | (1 << 4)},
        {"dates": dates, "min_date": 20210400, "max_date": 20212000},
        {
            "allow_bitmap": bmp,
            "type_bits": type_bits,
            "type_mask": (1 << 0) | (1 << 2) | (1 << 10),
            "dates": dates,
            "min_date": 20210200,
            "max_date": 20212200,
        },
        {
            "filter_codes": codes,
            "filter_mode": -2,
            "type_bits": type_bits,
            "type_mask": (1 << 0) | (1 << 2) | (1 << 4),
            "dates": dates,
            "min_date": 20210101,
        },
    ]

    for kwargs in cases:
        idx_c, sc_c = rabitq_search_packed_topk(
            packed,
            n,
            q,
            cand_k=64,
            out_k=15,
            dim=dim,
            bits_per_dim=1,
            factors=enc.factors,
            int8_vecs=i8,
            hadamard=2,
            use_native=True,
            **kwargs,
        )
        idx_py, sc_py = rabitq_search_packed_topk(
            packed,
            n,
            q,
            cand_k=64,
            out_k=15,
            dim=dim,
            bits_per_dim=1,
            factors=enc.factors,
            int8_vecs=i8,
            hadamard=2,
            use_native=False,
            **kwargs,
        )
        assert len(idx_c) == len(idx_py)
        assert len(idx_c) > 0
        assert len(set(idx_c.tolist()) & set(idx_py.tolist())) >= len(idx_c) - 1
        assert np.all(np.isfinite(sc_c))
        assert np.all(np.isfinite(sc_py))

        for row in idx_c.tolist():
            if "allow_bitmap" in kwargs:
                assert row % 3 != 0
            if "type_mask" in kwargs:
                assert (int(type_bits[row]) & int(kwargs["type_mask"])) != 0
            if "min_date" in kwargs:
                assert int(dates[row]) >= int(kwargs["min_date"])
            if "max_date" in kwargs:
                assert int(dates[row]) <= int(kwargs["max_date"])
            if kwargs.get("filter_mode") == -2:
                assert int(codes[row]) in (0, 6)


def test_store_general_filters_and_lazy_sidecar_backfill(tmp_path: Path) -> None:
    vecs = _unit_vecs(40, 256, 99)
    store = HadamardStore(tmp_path / "idx", dim=256, bits_per_dim=1)
    store.add(
        [f"legacy-{i}" for i in range(15)],
        vecs[:15],
        titles=[f"alpha item {i}" for i in range(15)],
        bodies=["quantum lattice search"] * 15,
    )
    assert store.type_bits is None
    assert store.dates is None
    assert store.search(vecs[0], top_k=5, type_mask=1) == []
    assert store.search(vecs[0], top_k=5, min_date=20240101) == []

    store.add(
        [f"typed-{i}" for i in range(25)],
        vecs[15:],
        titles=[f"typed item {i}" for i in range(25)],
        bodies=["quantum lattice search"] * 25,
        type_bits=[1 << (i % 4) for i in range(25)],
        dates=[20240101 + i * 10 for i in range(25)],
    )
    assert store.type_bits is not None and len(store.type_bits) == 40
    assert store.dates is not None and len(store.dates) == 40
    assert int(store.type_bits[0]) == 0
    assert int(store.dates[0]) == 0

    hits = store.search(
        vecs[20],
        top_k=10,
        query_text="quantum lattice",
        type_mask=(1 << 1) | (1 << 3),
        min_date=20240120,
        max_date=20240300,
    )
    assert len(hits) > 0
    for h in hits:
        assert (h["type_bits"] & ((1 << 1) | (1 << 3))) != 0
        assert 20240120 <= h["date"] <= 20240300

    bmp = build_allow_bitmap(40, [16, 20, 24])
    bmp_hits = store.search(vecs[20], top_k=10, query_text="quantum", allow_bitmap=bmp)
    assert {h["doc_id"] for h in bmp_hits} <= {"typed-1", "typed-5", "typed-9"}
    assert bmp_hits[0]["doc_id"] == "typed-5"

    store.close()
    reopened = HadamardStore(tmp_path / "idx")
    assert reopened.n == 40
    assert reopened.type_bits is not None and len(reopened.type_bits) == 40
    assert reopened.dates is not None and len(reopened.dates) == 40
    re_hits = reopened.search(vecs[20], top_k=5, type_mask=1 << 1, min_date=20240150)
    assert len(re_hits) > 0
    for h in re_hits:
        assert (h["type_bits"] & (1 << 1)) != 0
        assert h["date"] >= 20240150
    reopened.close()


def test_store_general_filters_validation(tmp_path: Path) -> None:
    vecs = _unit_vecs(8, 256, 7)
    store = HadamardStore(tmp_path / "val", dim=256)
    with pytest.raises(ValueError):
        store.add(["a"], vecs[:1], type_bits=[1 << 33])
    with pytest.raises(ValueError):
        store.add(["a"], vecs[:1], dates=[1 << 32])
    store.add(["a", "b"], vecs[:2], type_bits=[1, 2], dates=[20240101, 20240102])
    with pytest.raises(ValueError):
        store.search(vecs[0], allow_bitmap=np.empty(0, dtype=np.uint8))
    store.close()
