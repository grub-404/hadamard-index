export const DEFAULT_ROTATION_SEED = 0x484144414d415244n;
export const SUPPORTED_DIMS = Object.freeze([128, 256, 512, 768, 1024]);

function resolveSeed(seed) {
  if (seed === undefined || seed === null) {
    return DEFAULT_ROTATION_SEED;
  }
  const v = typeof seed === "bigint" ? seed : BigInt(seed);
  if (v === 0n) {
    return DEFAULT_ROTATION_SEED;
  }
  if (v < 0n || v >= (1n << 64n)) {
    throw new RangeError(`seed must be an unsigned 64-bit integer, got ${v}`);
  }
  return v;
}

function resolveHadamardMode(hadamard) {
  if (typeof hadamard === "boolean") {
    return hadamard ? 1 : 0;
  }
  const m = Number(hadamard);
  if (!Number.isInteger(m) || m < 0 || m > 2) {
    throw new RangeError(`hadamard mode must be 0, 1, or 2, got ${hadamard}`);
  }
  return m;
}

function checkDim(dim) {
  if (!SUPPORTED_DIMS.includes(dim)) {
    throw new RangeError(`Unsupported dimension ${dim}; expected one of ${SUPPORTED_DIMS.join(", ")}`);
  }
}

function asFloat32(arr, name) {
  if (arr instanceof Float32Array) {
    return arr;
  }
  if (ArrayBuffer.isView(arr) || Array.isArray(arr)) {
    return Float32Array.from(arr);
  }
  throw new TypeError(`${name} must be a Float32Array or numeric array`);
}

function asUint8(arr, name) {
  if (arr instanceof Uint8Array) {
    return arr;
  }
  if (ArrayBuffer.isView(arr)) {
    return new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  }
  if (Array.isArray(arr)) {
    return Uint8Array.from(arr);
  }
  throw new TypeError(`${name} must be a Uint8Array or byte array`);
}

function asInt8(arr, name) {
  if (arr instanceof Int8Array) {
    return arr;
  }
  if (ArrayBuffer.isView(arr)) {
    return new Int8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  }
  if (Array.isArray(arr)) {
    return Int8Array.from(arr);
  }
  throw new TypeError(`${name} must be an Int8Array`);
}

function asInt16(arr, name) {
  if (arr instanceof Int16Array) {
    return arr;
  }
  if (ArrayBuffer.isView(arr) || Array.isArray(arr)) {
    return Int16Array.from(arr);
  }
  throw new TypeError(`${name} must be an Int16Array`);
}

function asUint32(arr, name) {
  if (arr instanceof Uint32Array) {
    return arr;
  }
  if (ArrayBuffer.isView(arr) || Array.isArray(arr)) {
    return Uint32Array.from(arr);
  }
  throw new TypeError(`${name} must be a Uint32Array`);
}

function asInt32(arr, name) {
  if (arr instanceof Int32Array) {
    return arr;
  }
  if (ArrayBuffer.isView(arr) || Array.isArray(arr)) {
    return Int32Array.from(arr);
  }
  throw new TypeError(`${name} must be an Int32Array`);
}

function asBigUint64(arr, name) {
  if (arr instanceof BigUint64Array) {
    return arr;
  }
  if (Array.isArray(arr) || ArrayBuffer.isView(arr)) {
    const out = new BigUint64Array(arr.length);
    for (let i = 0; i < arr.length; i++) {
      out[i] = BigInt(arr[i]);
    }
    return out;
  }
  throw new TypeError(`${name} must be a BigUint64Array or integer array`);
}

function asBigInt64(arr, name) {
  if (arr instanceof BigInt64Array) {
    return arr;
  }
  if (Array.isArray(arr) || ArrayBuffer.isView(arr)) {
    const out = new BigInt64Array(arr.length);
    for (let i = 0; i < arr.length; i++) {
      out[i] = BigInt(arr[i]);
    }
    return out;
  }
  throw new TypeError(`${name} must be a BigInt64Array or integer array`);
}

export function buildAllowBitmap(n, allowedIndices) {
  const bitmap = new Uint8Array((n + 7) >> 3);
  for (const idx of allowedIndices) {
    if (idx >= 0 && idx < n) {
      bitmap[idx >> 3] |= 1 << (idx & 7);
    }
  }
  return bitmap;
}

class WasmArena {
  constructor(instance) {
    this.instance = instance;
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    this.base = this.exports.hadamard_wasm_heap_base();
    this.exports.hadamard_wasm_reset(this.base);
  }

  mark() {
    return this.exports.hadamard_wasm_alloc(0);
  }

  reset(mark) {
    this.exports.hadamard_wasm_reset(mark);
  }

  alloc(nbytes) {
    if (nbytes <= 0) {
      return 0;
    }
    const ptr = this.exports.hadamard_wasm_alloc(nbytes);
    if (ptr === 0) {
      throw new RangeError(`WASM arena allocation failed for ${nbytes} bytes`);
    }
    return ptr;
  }

  copyIn(view) {
    if (view === null || view === undefined) {
      return 0;
    }
    const bytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
    const ptr = this.alloc(bytes.byteLength);
    new Uint8Array(this.memory.buffer, ptr, bytes.byteLength).set(bytes);
    return ptr;
  }

  withSeed(seed, fn) {
    const resolved = resolveSeed(seed);
    const prev = this.exports.hadamard_set_thread_seed(resolved);
    try {
      return fn();
    } finally {
      this.exports.hadamard_set_thread_seed(prev);
    }
  }
}

export class PackedWasmIndex {
  constructor(module, opts) {
    const {
      packedCodes,
      n,
      dim = 256,
      bitsPerDim = 1,
      factors = null,
      projMu = null,
      subspaceQ14 = null,
      lo2Codes = null,
      fFine = null,
      int8Vecs = null,
      centroid = null,
      basisU = null,
      rank = 0,
      typeBits = null,
      dates = null,
      hadamard = 2,
      seed = null,
    } = opts;

    checkDim(dim);
    if (bitsPerDim !== 1 && bitsPerDim !== 2 && bitsPerDim !== 4) {
      throw new RangeError(`bitsPerDim must be 1, 2, or 4, got ${bitsPerDim}`);
    }
    if (!Number.isInteger(n) || n < 0) {
      throw new RangeError(`n must be a non-negative integer, got ${n}`);
    }

    const stage1Bits = bitsPerDim === 1 ? 1 : 2;
    const bpv = stage1Bits === 1 ? dim >> 3 : dim >> 2;
    const nBlocks = (n + 15) >> 4;
    const reqPacked = nBlocks * bpv * 16;

    const packedArr = asUint8(packedCodes, "packedCodes");
    if (packedArr.byteLength < reqPacked) {
      throw new RangeError(`packedCodes byteLength ${packedArr.byteLength} < required ${reqPacked}`);
    }
    const facArr = factors ? asFloat32(factors, "factors") : null;
    if (facArr && facArr.length < n) {
      throw new RangeError(`factors length ${facArr.length} < ${n}`);
    }
    const pmArr = projMu ? asFloat32(projMu, "projMu") : null;
    if (pmArr && pmArr.length < n) {
      throw new RangeError(`projMu length ${pmArr.length} < ${n}`);
    }
    const sqArr = subspaceQ14 ? asInt16(subspaceQ14, "subspaceQ14") : null;
    if (sqArr && rank > 0 && sqArr.length < n * rank) {
      throw new RangeError(`subspaceQ14 length ${sqArr.length} < ${n * rank}`);
    }
    const lo2Arr = lo2Codes ? asUint8(lo2Codes, "lo2Codes") : null;
    if (lo2Arr && lo2Arr.byteLength < n * bpv) {
      throw new RangeError(`lo2Codes byteLength ${lo2Arr.byteLength} < ${n * bpv}`);
    }
    const ffArr = fFine ? asFloat32(fFine, "fFine") : null;
    if (ffArr && ffArr.length < n) {
      throw new RangeError(`fFine length ${ffArr.length} < ${n}`);
    }
    const i8Arr = int8Vecs ? asInt8(int8Vecs, "int8Vecs") : null;
    if (i8Arr && i8Arr.length < n * dim) {
      throw new RangeError(`int8Vecs length ${i8Arr.length} < ${n * dim}`);
    }
    const cenArr = centroid ? asFloat32(centroid, "centroid") : null;
    if (cenArr && cenArr.length !== dim) {
      throw new RangeError(`centroid length ${cenArr.length} !== ${dim}`);
    }
    const buArr = basisU ? asFloat32(basisU, "basisU") : null;
    if (buArr && rank > 0 && buArr.length !== rank * dim) {
      throw new RangeError(`basisU length ${buArr.length} !== ${rank * dim}`);
    }
    const tbArr = typeBits ? asUint32(typeBits, "typeBits") : null;
    if (tbArr && tbArr.length < n) {
      throw new RangeError(`typeBits length ${tbArr.length} < ${n}`);
    }
    const dtArr = dates ? asInt32(dates, "dates") : null;
    if (dtArr && dtArr.length < n) {
      throw new RangeError(`dates length ${dtArr.length} < ${n}`);
    }

    const instance = new WebAssembly.Instance(module, {});
    this._arena = new WasmArena(instance);
    this.n = n;
    this.dim = dim;
    this.bitsPerDim = bitsPerDim;
    this.rank = rank;
    this.hadamard = resolveHadamardMode(hadamard);
    this.seed = resolveSeed(seed);
    this._closed = false;

    this._packedPtr = this._arena.copyIn(packedArr.subarray(0, reqPacked));
    this._factorsPtr = facArr ? this._arena.copyIn(facArr.subarray(0, n)) : 0;
    this._projPtr = pmArr ? this._arena.copyIn(pmArr.subarray(0, n)) : 0;
    this._subspacePtr = sqArr && rank > 0 ? this._arena.copyIn(sqArr.subarray(0, n * rank)) : 0;
    this._lo2Ptr = lo2Arr ? this._arena.copyIn(lo2Arr.subarray(0, n * bpv)) : 0;
    this._fFinePtr = ffArr ? this._arena.copyIn(ffArr.subarray(0, n)) : 0;
    this._i8Ptr = i8Arr ? this._arena.copyIn(i8Arr.subarray(0, n * dim)) : 0;
    this._centroidPtr = cenArr ? this._arena.copyIn(cenArr) : 0;
    this._basisPtr = buArr && rank > 0 ? this._arena.copyIn(buArr) : 0;
    this._typeBitsPtr = tbArr ? this._arena.copyIn(tbArr.subarray(0, n)) : 0;
    this._datesPtr = dtArr ? this._arena.copyIn(dtArr.subarray(0, n)) : 0;
    this._scratchPtr = n > 0 ? this._arena.alloc(n * 2) : 0;
    this._queryPtr = this._arena.alloc(dim * 4);
    this._outIdxPtr = this._arena.alloc(4096 * 8);
    this._outScorePtr = this._arena.alloc(4096 * 4);
    this._bitmapBytes = (n + 7) >> 3;
    this._bitmapPtr = this._bitmapBytes > 0 ? this._arena.alloc(this._bitmapBytes) : 0;
  }

  search(query, opts = {}) {
    if (this._closed) {
      throw new Error("PackedWasmIndex is closed");
    }
    const {
      candK = 128,
      outK = 10,
      allowBitmap = null,
      typeMask = 0,
      minDate = 0,
      maxDate = 0,
      hadamard = this.hadamard,
      seed = this.seed,
    } = opts;
    if (this.n === 0 || candK <= 0 || outK <= 0) {
      return { indices: new Int32Array(0), scores: new Float32Array(0) };
    }
    const qArr = asFloat32(query, "query");
    if (qArr.length < this.dim) {
      throw new RangeError(`query length ${qArr.length} < dim ${this.dim}`);
    }
    new Float32Array(this._arena.memory.buffer, this._queryPtr, this.dim).set(qArr.subarray(0, this.dim));

    let bmpPtr = 0;
    if (allowBitmap !== null && allowBitmap !== undefined) {
      const bmp = asUint8(allowBitmap, "allowBitmap");
      if (bmp.byteLength < this._bitmapBytes) {
        throw new RangeError(`allowBitmap byteLength ${bmp.byteLength} < required ${this._bitmapBytes}`);
      }
      new Uint8Array(this._arena.memory.buffer, this._bitmapPtr, this._bitmapBytes).set(
        bmp.subarray(0, this._bitmapBytes),
      );
      bmpPtr = this._bitmapPtr;
    }

    const wantC = Math.min(candK, this.n, 4096);
    const wantOut = Math.min(outK, wantC);
    const hMode = resolveHadamardMode(hadamard);
    const tMask = typeMask >>> 0;
    const dMin = minDate | 0;
    const dMax = maxDate | 0;

    const written = this._arena.withSeed(seed, () =>
      this._arena.exports.rabitq_search_packed_filtered_topk(
        this._packedPtr,
        this._factorsPtr,
        this._projPtr,
        this._subspacePtr,
        this._lo2Ptr,
        this._fFinePtr,
        this._i8Ptr,
        bmpPtr,
        tMask !== 0 ? this._typeBitsPtr : 0,
        dMin !== 0 || dMax !== 0 ? this._datesPtr : 0,
        this.n,
        this.dim,
        this.bitsPerDim,
        this._queryPtr,
        this._centroidPtr,
        this._basisPtr,
        this.rank,
        tMask,
        dMin,
        dMax,
        hMode,
        wantC,
        wantOut,
        this._outIdxPtr,
        this._outScorePtr,
        this._scratchPtr,
      ),
    );

    const rawIdx = new BigInt64Array(this._arena.memory.buffer, this._outIdxPtr, written);
    const rawScore = new Float32Array(this._arena.memory.buffer, this._outScorePtr, written);
    const indices = new Int32Array(written);
    for (let i = 0; i < written; i++) {
      indices[i] = Number(rawIdx[i]);
    }
    const scores = new Float32Array(written);
    scores.set(rawScore);
    return { indices, scores };
  }

  close() {
    this._closed = true;
    this._arena = null;
  }
}

export class IVFWasmIndex {
  constructor(module, opts) {
    const {
      centroids,
      nLists,
      listOffsets,
      listPackedByteOffsets,
      origIds = null,
      packedCodes,
      factors = null,
      projMu = null,
      lo2Codes = null,
      fFine = null,
      int8Vecs = null,
      dim = 256,
      bitsPerDim = 2,
      hadamard = 2,
      seed = null,
    } = opts;

    checkDim(dim);
    if (bitsPerDim !== 1 && bitsPerDim !== 2 && bitsPerDim !== 4) {
      throw new RangeError(`bitsPerDim must be 1, 2, or 4, got ${bitsPerDim}`);
    }

    const cenArr = asFloat32(centroids, "centroids");
    const offArr = asBigUint64(listOffsets, "listOffsets");
    const boffArr = asBigUint64(listPackedByteOffsets, "listPackedByteOffsets");
    const packedArr = asUint8(packedCodes, "packedCodes");
    const nTotal = Number(offArr[nLists]);
    const idArr = origIds ? asBigInt64(origIds, "origIds") : null;
    const facArr = factors ? asFloat32(factors, "factors") : null;
    const pmArr = projMu ? asFloat32(projMu, "projMu") : null;
    const lo2Arr = lo2Codes ? asUint8(lo2Codes, "lo2Codes") : null;
    const ffArr = fFine ? asFloat32(fFine, "fFine") : null;
    const i8Arr = int8Vecs ? asInt8(int8Vecs, "int8Vecs") : null;

    const instance = new WebAssembly.Instance(module, {});
    this._arena = new WasmArena(instance);
    this.nLists = nLists;
    this.n = nTotal;
    this.dim = dim;
    this.bitsPerDim = bitsPerDim;
    this.hadamard = resolveHadamardMode(hadamard);
    this.seed = resolveSeed(seed);
    this._closed = false;

    this._centroidsPtr = this._arena.copyIn(cenArr);
    this._offsetsPtr = this._arena.copyIn(offArr);
    this._byteOffsetsPtr = this._arena.copyIn(boffArr);
    this._origIdsPtr = idArr ? this._arena.copyIn(idArr) : 0;
    this._packedPtr = this._arena.copyIn(packedArr);
    this._factorsPtr = facArr ? this._arena.copyIn(facArr) : 0;
    this._projPtr = pmArr ? this._arena.copyIn(pmArr) : 0;
    this._lo2Ptr = lo2Arr ? this._arena.copyIn(lo2Arr) : 0;
    this._fFinePtr = ffArr ? this._arena.copyIn(ffArr) : 0;
    this._i8Ptr = i8Arr ? this._arena.copyIn(i8Arr) : 0;
    this._queryPtr = this._arena.alloc(dim * 4);
    this._outIdxPtr = this._arena.alloc(4096 * 8);
    this._outScorePtr = this._arena.alloc(4096 * 4);
  }

  search(query, opts = {}) {
    if (this._closed) {
      throw new Error("IVFWasmIndex is closed");
    }
    const {
      nprobe = 8,
      candK = 128,
      outK = 10,
      hadamard = this.hadamard,
      seed = this.seed,
    } = opts;
    if (this.n === 0 || nprobe <= 0 || candK <= 0 || outK <= 0) {
      return { indices: new Int32Array(0), scores: new Float32Array(0) };
    }
    const qArr = asFloat32(query, "query");
    if (qArr.length < this.dim) {
      throw new RangeError(`query length ${qArr.length} < dim ${this.dim}`);
    }
    new Float32Array(this._arena.memory.buffer, this._queryPtr, this.dim).set(qArr.subarray(0, this.dim));

    const wantC = Math.min(candK, this.n, 4096);
    const wantOut = Math.min(outK, wantC);
    const hMode = resolveHadamardMode(hadamard);

    const written = this._arena.withSeed(seed, () =>
      this._arena.exports.rabitq_ivf_search_topk(
        this._centroidsPtr,
        this.nLists,
        this._offsetsPtr,
        this._byteOffsetsPtr,
        this._origIdsPtr,
        this._packedPtr,
        this._factorsPtr,
        this._projPtr,
        this._lo2Ptr,
        this._fFinePtr,
        this._i8Ptr,
        this.dim,
        this.bitsPerDim,
        this._queryPtr,
        Math.min(nprobe, this.nLists),
        hMode,
        wantC,
        wantOut,
        this._outIdxPtr,
        this._outScorePtr,
      ),
    );

    const rawIdx = new BigInt64Array(this._arena.memory.buffer, this._outIdxPtr, written);
    const rawScore = new Float32Array(this._arena.memory.buffer, this._outScorePtr, written);
    const indices = new Int32Array(written);
    for (let i = 0; i < written; i++) {
      indices[i] = Number(rawIdx[i]);
    }
    const scores = new Float32Array(written);
    scores.set(rawScore);
    return { indices, scores };
  }

  close() {
    this._closed = true;
    this._arena = null;
  }
}

export class HadamardWasm {
  constructor(module) {
    this.module = module;
    this._arena = new WasmArena(new WebAssembly.Instance(module, {}));
  }

  rotate(vec, { rounds = 2, seed = null } = {}) {
    const arr = asFloat32(vec, "vec");
    const dim = arr.length;
    checkDim(dim);
    const mode = resolveHadamardMode(rounds);
    const mark = this._arena.mark();
    try {
      const inPtr = this._arena.copyIn(arr);
      const outPtr = this._arena.alloc(dim * 4);
      const rc = this._arena.exports.hadamard_rotate_seeded_f32(inPtr, outPtr, dim, mode, resolveSeed(seed));
      if (rc !== 0) {
        throw new Error(`hadamard_rotate_seeded_f32 failed with code ${rc}`);
      }
      return new Float32Array(this._arena.memory.buffer, outPtr, dim).slice();
    } finally {
      this._arena.reset(mark);
    }
  }

  encode1Bit(vectors, n, dim, { centroid = null, hadamard = 2, seed = null } = {}) {
    checkDim(dim);
    const vecArr = asFloat32(vectors, "vectors");
    if (vecArr.length < n * dim) {
      throw new RangeError(`vectors length ${vecArr.length} < ${n * dim}`);
    }
    const cenArr = centroid ? asFloat32(centroid, "centroid") : null;
    const bpv = dim >> 3;
    const mark = this._arena.mark();
    try {
      const vecPtr = this._arena.copyIn(vecArr.subarray(0, n * dim));
      const cenPtr = cenArr ? this._arena.copyIn(cenArr) : 0;
      const codesPtr = this._arena.alloc(n * bpv);
      const facPtr = this._arena.alloc(n * 4);
      const pmPtr = cenArr ? this._arena.alloc(n * 4) : 0;
      const rc = this._arena.withSeed(seed, () =>
        this._arena.exports.rabitq_encode_1bit(
          vecPtr,
          n,
          dim,
          cenPtr,
          resolveHadamardMode(hadamard),
          codesPtr,
          facPtr,
          pmPtr,
        ),
      );
      if (rc !== 0) {
        throw new Error(`rabitq_encode_1bit failed with code ${rc}`);
      }
      return {
        codes: new Uint8Array(this._arena.memory.buffer, codesPtr, n * bpv).slice(),
        factors: new Float32Array(this._arena.memory.buffer, facPtr, n).slice(),
        projMu: pmPtr ? new Float32Array(this._arena.memory.buffer, pmPtr, n).slice() : null,
      };
    } finally {
      this._arena.reset(mark);
    }
  }

  encode2Bit(vectors, n, dim, { centroid = null, hadamard = 2, seed = null } = {}) {
    checkDim(dim);
    const vecArr = asFloat32(vectors, "vectors");
    if (vecArr.length < n * dim) {
      throw new RangeError(`vectors length ${vecArr.length} < ${n * dim}`);
    }
    const cenArr = centroid ? asFloat32(centroid, "centroid") : null;
    const bpv = dim >> 2;
    const mark = this._arena.mark();
    try {
      const vecPtr = this._arena.copyIn(vecArr.subarray(0, n * dim));
      const cenPtr = cenArr ? this._arena.copyIn(cenArr) : 0;
      const codesPtr = this._arena.alloc(n * bpv);
      const facPtr = this._arena.alloc(n * 4);
      const pmPtr = cenArr ? this._arena.alloc(n * 4) : 0;
      const rc = this._arena.withSeed(seed, () =>
        this._arena.exports.rabitq_encode_2bit(
          vecPtr,
          n,
          dim,
          cenPtr,
          resolveHadamardMode(hadamard),
          codesPtr,
          facPtr,
          pmPtr,
        ),
      );
      if (rc !== 0) {
        throw new Error(`rabitq_encode_2bit failed with code ${rc}`);
      }
      return {
        codes: new Uint8Array(this._arena.memory.buffer, codesPtr, n * bpv).slice(),
        factors: new Float32Array(this._arena.memory.buffer, facPtr, n).slice(),
        projMu: pmPtr ? new Float32Array(this._arena.memory.buffer, pmPtr, n).slice() : null,
      };
    } finally {
      this._arena.reset(mark);
    }
  }

  encode4BitSplit(vectors, n, dim, { centroid = null, basisU = null, rank = 0, hadamard = 2, seed = null } = {}) {
    checkDim(dim);
    const vecArr = asFloat32(vectors, "vectors");
    if (vecArr.length < n * dim) {
      throw new RangeError(`vectors length ${vecArr.length} < ${n * dim}`);
    }
    const cenArr = centroid ? asFloat32(centroid, "centroid") : null;
    const buArr = basisU ? asFloat32(basisU, "basisU") : null;
    const bpv = dim >> 2;
    const mark = this._arena.mark();
    try {
      const vecPtr = this._arena.copyIn(vecArr.subarray(0, n * dim));
      const cenPtr = cenArr ? this._arena.copyIn(cenArr) : 0;
      const buPtr = buArr && rank > 0 ? this._arena.copyIn(buArr) : 0;
      const hi2Ptr = this._arena.alloc(n * bpv);
      const lo2Ptr = this._arena.alloc(n * bpv);
      const fcPtr = this._arena.alloc(n * 4);
      const ffPtr = this._arena.alloc(n * 4);
      const pmPtr = cenArr && rank === 0 ? this._arena.alloc(n * 4) : 0;
      const sqPtr = buArr && rank > 0 ? this._arena.alloc(n * rank * 2) : 0;
      const rc = this._arena.withSeed(seed, () =>
        this._arena.exports.rabitq_encode_4bit_split(
          vecPtr,
          n,
          dim,
          cenPtr,
          buPtr,
          rank,
          resolveHadamardMode(hadamard),
          hi2Ptr,
          lo2Ptr,
          fcPtr,
          ffPtr,
          pmPtr,
          sqPtr,
        ),
      );
      if (rc !== 0) {
        throw new Error(`rabitq_encode_4bit_split failed with code ${rc}`);
      }
      return {
        hi2Codes: new Uint8Array(this._arena.memory.buffer, hi2Ptr, n * bpv).slice(),
        lo2Codes: new Uint8Array(this._arena.memory.buffer, lo2Ptr, n * bpv).slice(),
        fCoarse: new Float32Array(this._arena.memory.buffer, fcPtr, n).slice(),
        fFine: new Float32Array(this._arena.memory.buffer, ffPtr, n).slice(),
        projMu: pmPtr ? new Float32Array(this._arena.memory.buffer, pmPtr, n).slice() : null,
        subspaceQ14: sqPtr ? new Int16Array(this._arena.memory.buffer, sqPtr, n * rank).slice() : null,
      };
    } finally {
      this._arena.reset(mark);
    }
  }

  packBlocks(codes, n, bytesPerVec) {
    const codeArr = asUint8(codes, "codes");
    if (codeArr.byteLength < n * bytesPerVec) {
      throw new RangeError(`codes byteLength ${codeArr.byteLength} < ${n * bytesPerVec}`);
    }
    const nBlocks = (n + 15) >> 4;
    const outBytes = nBlocks * bytesPerVec * 16;
    const mark = this._arena.mark();
    try {
      const inPtr = this._arena.copyIn(codeArr.subarray(0, n * bytesPerVec));
      const outPtr = this._arena.alloc(outBytes);
      const rc = this._arena.exports.fastscan_pack_blocks(inPtr, n, bytesPerVec, outPtr);
      if (rc !== 0) {
        throw new Error(`fastscan_pack_blocks failed with code ${rc}`);
      }
      return new Uint8Array(this._arena.memory.buffer, outPtr, outBytes).slice();
    } finally {
      this._arena.reset(mark);
    }
  }

  quantizeInt8(vectors, n, dim) {
    const vecArr = asFloat32(vectors, "vectors");
    if (vecArr.length < n * dim) {
      throw new RangeError(`vectors length ${vecArr.length} < ${n * dim}`);
    }
    const mark = this._arena.mark();
    try {
      const inPtr = this._arena.copyIn(vecArr.subarray(0, n * dim));
      const outPtr = this._arena.alloc(n * dim);
      const scPtr = this._arena.alloc(n * 4);
      const rc = this._arena.exports.quantize_int8_rows(inPtr, n, dim, outPtr, scPtr);
      if (rc !== 0) {
        throw new Error(`quantize_int8_rows failed with code ${rc}`);
      }
      return {
        int8Vecs: new Int8Array(this._arena.memory.buffer, outPtr, n * dim).slice(),
        scales: new Float32Array(this._arena.memory.buffer, scPtr, n).slice(),
      };
    } finally {
      this._arena.reset(mark);
    }
  }

  createIndex(opts) {
    return new PackedWasmIndex(this.module, opts);
  }

  createIVFIndex(opts) {
    return new IVFWasmIndex(this.module, opts);
  }
}

export async function loadHadamardWasm(source) {
  if (source instanceof WebAssembly.Module) {
    return new HadamardWasm(source);
  }
  let bytes;
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    bytes = source;
  } else {
    const wasmUrl = source ? new URL(source, import.meta.url) : new URL("./hadamard_index.wasm", import.meta.url);
    if (wasmUrl.protocol === "file:") {
      const { readFile } = await import("node:fs/promises");
      bytes = await readFile(wasmUrl);
    } else {
      const resp = await fetch(wasmUrl);
      if (!resp.ok) {
        throw new Error(`Failed to fetch WASM binary: ${resp.status} ${resp.statusText}`);
      }
      bytes = await resp.arrayBuffer();
    }
  }
  const module = await WebAssembly.compile(bytes);
  return new HadamardWasm(module);
}
