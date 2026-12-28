import test from "node:test";
import assert from "node:assert/strict";
import { buildAllowBitmap, loadHadamardWasm } from "./index.mjs";

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeUnitVecs(n, dim, seed) {
  const rng = makeRng(seed);
  const out = new Float32Array(n * dim);
  for (let i = 0; i < n; i++) {
    let nsq = 0;
    const base = i * dim;
    for (let j = 0; j < dim; j++) {
      const u1 = Math.max(rng(), 1e-7);
      const u2 = rng();
      const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      out[base + j] = g;
      nsq += g * g;
    }
    const inv = 1 / Math.sqrt(nsq);
    for (let j = 0; j < dim; j++) {
      out[base + j] *= inv;
    }
  }
  return out;
}

function exactTopK(vecs, n, dim, query, k, pred = null) {
  const pairs = [];
  for (let i = 0; i < n; i++) {
    if (pred && !pred(i)) continue;
    let dot = 0;
    const base = i * dim;
    for (let j = 0; j < dim; j++) {
      dot += vecs[base + j] * query[j];
    }
    pairs.push([dot, i]);
  }
  pairs.sort((a, b) => b[0] - a[0]);
  return pairs.slice(0, k).map((p) => p[1]);
}

test("WASM SIMD128 1-bit + int8, 2-bit, and 4-bit split recall across dims", async () => {
  const hi = await loadHadamardWasm();
  for (const dim of [128, 256, 768]) {
    const n = 517;
    const vecs = makeUnitVecs(n, dim, 100 + dim);
    const q = vecs.subarray(13 * dim, 14 * dim);
    const exact = new Set(exactTopK(vecs, n, dim, q, 10));

    const enc1 = hi.encode1Bit(vecs, n, dim, { hadamard: 2 });
    const packed1 = hi.packBlocks(enc1.codes, n, dim >> 3);
    const { int8Vecs } = hi.quantizeInt8(vecs, n, dim);
    const idx1 = hi.createIndex({
      packedCodes: packed1,
      n,
      dim,
      bitsPerDim: 1,
      factors: enc1.factors,
      int8Vecs,
      hadamard: 2,
    });
    const r1 = idx1.search(q, { candK: 64, outK: 10 });
    assert.equal(r1.indices[0], 13);
    assert.ok(r1.scores[0] > 0.99);
    const hit1 = [...r1.indices].filter((i) => exact.has(i)).length;
    assert.ok(hit1 >= 8, `dim=${dim} 1-bit+int8 recall@10=${hit1}/10`);
    idx1.close();

    const enc4 = hi.encode4BitSplit(vecs, n, dim, { hadamard: 2 });
    const packed4 = hi.packBlocks(enc4.hi2Codes, n, dim >> 2);
    const idx4 = hi.createIndex({
      packedCodes: packed4,
      n,
      dim,
      bitsPerDim: 4,
      factors: enc4.fCoarse,
      lo2Codes: enc4.lo2Codes,
      fFine: enc4.fFine,
      hadamard: 2,
    });
    const r4 = idx4.search(q, { candK: 64, outK: 10 });
    assert.equal(r4.indices[0], 13);
    const hit4 = [...r4.indices].filter((i) => exact.has(i)).length;
    assert.ok(hit4 >= 8, `dim=${dim} 4-bit split recall@10=${hit4}/10`);
    idx4.close();
  }
});

test("WASM SIMD128 general filters: allowBitmap, typeBits/typeMask, and exact int32 dates", async () => {
  const hi = await loadHadamardWasm();
  const dim = 256;
  const n = 253;
  const vecs = makeUnitVecs(n, dim, 777);
  const enc = hi.encode1Bit(vecs, n, dim, { hadamard: 2 });
  const packed = hi.packBlocks(enc.codes, n, dim >> 3);
  const { int8Vecs } = hi.quantizeInt8(vecs, n, dim);

  const typeBits = new Uint32Array(n);
  const dates = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    typeBits[i] = 1 << (i % 5);
    dates[i] = i % 11 === 0 ? 0 : 20200101 + (i % 30) * 100 + (i % 28);
  }

  const idx = hi.createIndex({
    packedCodes: packed,
    n,
    dim,
    bitsPerDim: 1,
    factors: enc.factors,
    int8Vecs,
    typeBits,
    dates,
    hadamard: 2,
  });

  const q = vecs.subarray(42 * dim, 43 * dim);
  const allowed = [];
  for (let i = 0; i < n; i++) {
    if (i % 3 === 0) allowed.push(i);
  }
  const allowSet = new Set(allowed);
  const bmp = buildAllowBitmap(n, allowed);

  const resBmp = idx.search(q, { candK: 64, outK: 15, allowBitmap: bmp });
  assert.equal(resBmp.indices.length, 15);
  for (const id of resBmp.indices) {
    assert.ok(allowSet.has(id), `row ${id} not in allowBitmap`);
  }

  const mask = (1 << 1) | (1 << 4);
  const resType = idx.search(q, { candK: 64, outK: 20, typeMask: mask });
  assert.equal(resType.indices.length, 20);
  for (const id of resType.indices) {
    assert.ok((typeBits[id] & mask) !== 0, `row ${id} failed typeMask`);
  }

  const minDate = 20200501;
  const maxDate = 20201820;
  const resCombined = idx.search(q, {
    candK: 64,
    outK: 10,
    allowBitmap: bmp,
    typeMask: mask,
    minDate,
    maxDate,
  });
  assert.ok(resCombined.indices.length > 0);
  for (const id of resCombined.indices) {
    assert.ok(allowSet.has(id));
    assert.ok((typeBits[id] & mask) !== 0);
    assert.ok(dates[id] >= minDate && dates[id] <= maxDate);
  }

  const resEmpty = idx.search(q, { candK: 32, outK: 10, typeMask: 1 << 30 });
  assert.equal(resEmpty.indices.length, 0);

  const nanQuery = new Float32Array(dim);
  nanQuery[0] = Number.NaN;
  const resNan = idx.search(nanQuery, { candK: 32, outK: 10 });
  assert.equal(resNan.indices.length, 0);

  idx.close();
});

test("WASM SIMD128 edge sizes and custom rotation seeds", async () => {
  const hi = await loadHadamardWasm();
  const dim = 256;
  for (const n of [1, 15, 16, 17, 37]) {
    const vecs = makeUnitVecs(n, dim, 900 + n);
    const seed = 0x123456789abcdef0n;
    const enc = hi.encode2Bit(vecs, n, dim, { hadamard: 2, seed });
    const packed = hi.packBlocks(enc.codes, n, dim >> 2);
    const idx = hi.createIndex({
      packedCodes: packed,
      n,
      dim,
      bitsPerDim: 2,
      factors: enc.factors,
      hadamard: 2,
      seed,
    });
    const r = idx.search(vecs.subarray(0, dim), { candK: Math.min(16, n), outK: Math.min(5, n) });
    assert.equal(r.indices[0], 0);
    idx.close();
  }
});

test("WASM SIMD128 IVF search returns exact top-1", async () => {
  const hi = await loadHadamardWasm();
  const dim = 256;
  const nLists = 4;
  const perList = 35;
  const n = nLists * perList;
  const centroids = makeUnitVecs(nLists, dim, 500);
  const vecs = new Float32Array(n * dim);
  const origIds = new BigInt64Array(n);
  const rng = makeRng(501);
  for (let c = 0; c < nLists; c++) {
    for (let j = 0; j < perList; j++) {
      const idx = c * perList + j;
      origIds[idx] = BigInt(1000 + idx);
      let nsq = 0;
      for (let d = 0; d < dim; d++) {
        const v = centroids[c * dim + d] + (rng() - 0.5) * 0.15;
        vecs[idx * dim + d] = v;
        nsq += v * v;
      }
      const inv = 1 / Math.sqrt(nsq);
      for (let d = 0; d < dim; d++) vecs[idx * dim + d] *= inv;
    }
  }

  const bpv = dim >> 2;
  const listOffsets = new BigUint64Array(nLists + 1);
  const listByteOffsets = new BigUint64Array(nLists + 1);
  const packedChunks = [];
  const allFactors = new Float32Array(n);
  const allProj = new Float32Array(n);
  let byteCursor = 0;
  for (let c = 0; c < nLists; c++) {
    const start = c * perList;
    listOffsets[c] = BigInt(start);
    listByteOffsets[c] = BigInt(byteCursor);
    const sub = vecs.subarray(start * dim, (start + perList) * dim);
    const cen = centroids.subarray(c * dim, (c + 1) * dim);
    const enc = hi.encode2Bit(sub, perList, dim, { centroid: cen, hadamard: 2 });
    const pk = hi.packBlocks(enc.codes, perList, bpv);
    packedChunks.push(pk);
    allFactors.set(enc.factors, start);
    allProj.set(enc.projMu, start);
    byteCursor += pk.byteLength;
  }
  listOffsets[nLists] = BigInt(n);
  listByteOffsets[nLists] = BigInt(byteCursor);
  const packedAll = new Uint8Array(byteCursor);
  let pos = 0;
  for (const ch of packedChunks) {
    packedAll.set(ch, pos);
    pos += ch.byteLength;
  }
  const { int8Vecs } = hi.quantizeInt8(vecs, n, dim);
  const ivf = hi.createIVFIndex({
    centroids,
    nLists,
    listOffsets,
    listPackedByteOffsets: listByteOffsets,
    origIds,
    packedCodes: packedAll,
    factors: allFactors,
    projMu: allProj,
    int8Vecs,
    dim,
    bitsPerDim: 2,
    hadamard: 2,
  });
  const target = 2 * perList + 7;
  const r = ivf.search(vecs.subarray(target * dim, (target + 1) * dim), { nprobe: 2, candK: 32, outK: 5 });
  assert.equal(r.indices[0], 1000 + target);
  ivf.close();
});
