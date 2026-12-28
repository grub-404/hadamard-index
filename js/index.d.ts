export declare const DEFAULT_ROTATION_SEED: bigint;
export declare const SUPPORTED_DIMS: readonly [128, 256, 512, 768, 1024];

export interface SearchResult {
  indices: Int32Array;
  scores: Float32Array;
}

export interface EncodeOptions {
  centroid?: Float32Array | null;
  hadamard?: boolean | 0 | 1 | 2;
  seed?: bigint | number | null;
}

export interface EncodeResult {
  codes: Uint8Array;
  factors: Float32Array;
  projMu: Float32Array | null;
}

export interface Encode4BitSplitOptions extends EncodeOptions {
  basisU?: Float32Array | null;
  rank?: number;
}

export interface Encode4BitSplitResult {
  hi2Codes: Uint8Array;
  lo2Codes: Uint8Array;
  fCoarse: Float32Array;
  fFine: Float32Array;
  projMu: Float32Array | null;
  subspaceQ14: Int16Array | null;
}

export interface PackedIndexOptions {
  packedCodes: Uint8Array;
  n: number;
  dim?: 128 | 256 | 512 | 768 | 1024;
  bitsPerDim?: 1 | 2 | 4;
  factors?: Float32Array | null;
  projMu?: Float32Array | null;
  subspaceQ14?: Int16Array | null;
  lo2Codes?: Uint8Array | null;
  fFine?: Float32Array | null;
  int8Vecs?: Int8Array | null;
  centroid?: Float32Array | null;
  basisU?: Float32Array | null;
  rank?: number;
  typeBits?: Uint32Array | null;
  dates?: Int32Array | null;
  hadamard?: boolean | 0 | 1 | 2;
  seed?: bigint | number | null;
}

export interface PackedSearchOptions {
  candK?: number;
  outK?: number;
  allowBitmap?: Uint8Array | null;
  typeMask?: number;
  minDate?: number;
  maxDate?: number;
  hadamard?: boolean | 0 | 1 | 2;
  seed?: bigint | number | null;
}

export interface IVFIndexOptions {
  centroids: Float32Array;
  nLists: number;
  listOffsets: BigUint64Array | number[];
  listPackedByteOffsets: BigUint64Array | number[];
  origIds?: BigInt64Array | number[] | null;
  packedCodes: Uint8Array;
  factors?: Float32Array | null;
  projMu?: Float32Array | null;
  lo2Codes?: Uint8Array | null;
  fFine?: Float32Array | null;
  int8Vecs?: Int8Array | null;
  dim?: 128 | 256 | 512 | 768 | 1024;
  bitsPerDim?: 1 | 2 | 4;
  hadamard?: boolean | 0 | 1 | 2;
  seed?: bigint | number | null;
}

export interface IVFSearchOptions {
  nprobe?: number;
  candK?: number;
  outK?: number;
  hadamard?: boolean | 0 | 1 | 2;
  seed?: bigint | number | null;
}

export declare function buildAllowBitmap(n: number, allowedIndices: Iterable<number>): Uint8Array;

export declare class PackedWasmIndex {
  readonly n: number;
  readonly dim: number;
  readonly bitsPerDim: number;
  readonly rank: number;
  search(query: Float32Array | ArrayLike<number>, opts?: PackedSearchOptions): SearchResult;
  close(): void;
}

export declare class IVFWasmIndex {
  readonly nLists: number;
  readonly n: number;
  readonly dim: number;
  readonly bitsPerDim: number;
  search(query: Float32Array | ArrayLike<number>, opts?: IVFSearchOptions): SearchResult;
  close(): void;
}

export declare class HadamardWasm {
  readonly module: WebAssembly.Module;
  rotate(vec: Float32Array | ArrayLike<number>, opts?: { rounds?: 0 | 1 | 2; seed?: bigint | number | null }): Float32Array;
  encode1Bit(vectors: Float32Array, n: number, dim: number, opts?: EncodeOptions): EncodeResult;
  encode2Bit(vectors: Float32Array, n: number, dim: number, opts?: EncodeOptions): EncodeResult;
  encode4BitSplit(vectors: Float32Array, n: number, dim: number, opts?: Encode4BitSplitOptions): Encode4BitSplitResult;
  packBlocks(codes: Uint8Array, n: number, bytesPerVec: number): Uint8Array;
  quantizeInt8(vectors: Float32Array, n: number, dim: number): { int8Vecs: Int8Array; scales: Float32Array };
  createIndex(opts: PackedIndexOptions): PackedWasmIndex;
  createIVFIndex(opts: IVFIndexOptions): IVFWasmIndex;
}

export declare function loadHadamardWasm(
  source?: WebAssembly.Module | ArrayBuffer | ArrayBufferView | URL | string,
): Promise<HadamardWasm>;
