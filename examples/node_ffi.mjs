/**
 * Node.js / Electron FFI example for libhadamard_index.dylib (or .so).
 *
 * Build the C99 ARM64 NEON shared library first:
 *   make lib
 *
 * Install koffi (zero-native-compile FFI for Node 18+ & Electron):
 *   npm install koffi
 *
 * Run:
 *   node examples/node_ffi.mjs
 */

import koffi from "koffi";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ext = process.platform === "darwin" ? ".dylib" : ".so";
const libPath = path.resolve(__dirname, "..", `libhadamard_index${ext}`);
const lib = koffi.load(libPath);

const rabitqEncode1Bit = lib.func(
  "int rabitq_encode_1bit(const float *, size_t, size_t, const float *, int, uint8_t *, float *, float *)"
);
const rabitqEncode2Bit = lib.func(
  "int rabitq_encode_2bit(const float *, size_t, size_t, const float *, int, uint8_t *, float *, float *)"
);
const quantizeInt8Rows = lib.func("int quantize_int8_rows(const float *, size_t, size_t, int8_t *, float *)");
const rabitqSearchTopk = lib.func(
  "size_t rabitq_search_topk(const uint8_t *, const float *, const float *, const int8_t *, const uint8_t *, " +
    "const int16_t *, size_t, size_t, int, const float *, const float *, int, int, int, int, size_t, size_t, " +
    "int64_t *, float *, uint16_t *)"
);

// Deterministic xorshift32 unit vectors.
let seed = 0x12345678;
function randf() {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return ((seed >>> 0) / 0xffffffff) * 2 - 1;
}

const N = 10_000;
const DIM = 256;
const vecs = new Float32Array(N * DIM);
for (let i = 0; i < N; i++) {
  let normSq = 0;
  for (let j = 0; j < DIM; j++) {
    const v = randf();
    vecs[i * DIM + j] = v;
    normSq += v * v;
  }
  const inv = 1 / Math.sqrt(normSq);
  for (let j = 0; j < DIM; j++) vecs[i * DIM + j] *= inv;
}

// 1) Pure 2-bit Lloyd-Max RaBitQ (68 B/vec, 2-round Hadamard, zero int8 storage)
const codes2b = new Uint8Array(N * (DIM / 4));
const factors2b = new Float32Array(N);
rabitqEncode2Bit(vecs, N, DIM, null, 2, codes2b, factors2b, null);

// 2) 1-bit RaBitQ + int8 rescore (292 B/vec, 2-round Hadamard)
const codes1b = new Uint8Array(N * (DIM / 8));
const factors1b = new Float32Array(N);
const int8Vecs = new Int8Array(N * DIM);
rabitqEncode1Bit(vecs, N, DIM, null, 2, codes1b, factors1b, null);
quantizeInt8Rows(vecs, N, DIM, int8Vecs, null);

const target = 1337;
const query = vecs.subarray(target * DIM, (target + 1) * DIM);
const outIdx = new BigInt64Array(5);
const outScore = new Float32Array(5);
const scratch = new Uint16Array(N);

const t0 = performance.now();
const found2b = rabitqSearchTopk(
  codes2b, factors2b, null, null, null, null,
  N, DIM, 2, query, null,
  -1, 0, 0, 2, 128, 5,
  outIdx, outScore, scratch
);
const dt2b = performance.now() - t0;
console.log(`2-bit RaBitQ (68 B/vec): top1=${outIdx[0]} score=${outScore[0].toFixed(4)} (${dt2b.toFixed(3)} ms, n=${found2b})`);

const t1 = performance.now();
const found1b = rabitqSearchTopk(
  codes1b, factors1b, null, int8Vecs, null, null,
  N, DIM, 1, query, null,
  -1, 0, 0, 2, 256, 5,
  outIdx, outScore, scratch
);
const dt1b = performance.now() - t1;
console.log(`1-bit RaBitQ + int8 (292 B/vec): top1=${outIdx[0]} score=${outScore[0].toFixed(4)} (${dt1b.toFixed(3)} ms, n=${found1b})`);
