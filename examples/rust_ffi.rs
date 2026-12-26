//! Minimal zero-dependency Rust FFI example for libhadamard_index.
//!
//! Build the C99 ARM64 NEON shared library first:
//!   make lib
//!
//! Compile and run (macOS):
//!   rustc -O examples/rust_ffi.rs -L . -l hadamard_index -C link-arg=-Wl,-rpath,. -o /tmp/hadamard_rust_demo
//!   /tmp/hadamard_rust_demo

use std::os::raw::c_int;
use std::ptr;
use std::time::Instant;

#[link(name = "hadamard_index")]
extern "C" {
    fn rabitq_encode_1bit(
        vecs: *const f32,
        n: usize,
        dim: usize,
        centroid: *const f32,
        use_hadamard: c_int,
        out_bits: *mut u8,
        out_factors: *mut f32,
        out_proj_mu: *mut f32,
    ) -> c_int;

    fn rabitq_encode_2bit(
        vecs: *const f32,
        n: usize,
        dim: usize,
        centroid: *const f32,
        use_hadamard: c_int,
        out_codes: *mut u8,
        out_factors: *mut f32,
        out_proj_mu: *mut f32,
    ) -> c_int;

    fn quantize_int8_rows(
        vecs: *const f32,
        n: usize,
        dim: usize,
        out_i8: *mut i8,
        out_scales: *mut f32,
    ) -> c_int;

    fn rabitq_search_topk(
        codes: *const u8,
        factors: *const f32,
        proj_mu: *const f32,
        int8_vecs: *const i8,
        filter_codes: *const u8,
        years: *const i16,
        n: usize,
        dim: usize,
        bits_per_dim: c_int,
        query_f32: *const f32,
        centroid: *const f32,
        filter_mode: c_int,
        min_year: c_int,
        max_year: c_int,
        use_hadamard: c_int,
        cand_k: usize,
        out_k: usize,
        out_idx: *mut i64,
        out_score: *mut f32,
        scratch: *mut u16,
    ) -> usize;
}

fn xorshift32(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0
}

fn main() {
    let n: usize = 50_000;
    let dim: usize = 256;
    let mut state: u32 = 0x1234_5678;
    let mut vecs = vec![0.0f32; n * dim];
    for i in 0..n {
        let mut nsq = 0.0f32;
        for j in 0..dim {
            let v = xorshift32(&mut state);
            vecs[i * dim + j] = v;
            nsq += v * v;
        }
        let inv = 1.0 / nsq.sqrt();
        for j in 0..dim {
            vecs[i * dim + j] *= inv;
        }
    }

    let mut codes_2b = vec![0u8; n * (dim / 4)];
    let mut factors_2b = vec![0.0f32; n];
    let mut codes_1b = vec![0u8; n * (dim / 8)];
    let mut factors_1b = vec![0.0f32; n];
    let mut int8_vecs = vec![0i8; n * dim];
    let mut scratch = vec![0u16; n];

    unsafe {
        assert_eq!(
            rabitq_encode_2bit(
                vecs.as_ptr(), n, dim, ptr::null(), 2,
                codes_2b.as_mut_ptr(), factors_2b.as_mut_ptr(), ptr::null_mut(),
            ),
            0
        );
        assert_eq!(
            rabitq_encode_1bit(
                vecs.as_ptr(), n, dim, ptr::null(), 2,
                codes_1b.as_mut_ptr(), factors_1b.as_mut_ptr(), ptr::null_mut(),
            ),
            0
        );
        assert_eq!(
            quantize_int8_rows(vecs.as_ptr(), n, dim, int8_vecs.as_mut_ptr(), ptr::null_mut()),
            0
        );
    }

    let target = 4242usize;
    let query = &vecs[target * dim..(target + 1) * dim];
    let mut out_idx = [0i64; 5];
    let mut out_score = [0.0f32; 5];

    let t0 = Instant::now();
    let got_2b = unsafe {
        rabitq_search_topk(
            codes_2b.as_ptr(), factors_2b.as_ptr(), ptr::null(), ptr::null(), ptr::null(), ptr::null(),
            n, dim, 2, query.as_ptr(), ptr::null(),
            -1, 0, 0, 2, 128, 5,
            out_idx.as_mut_ptr(), out_score.as_mut_ptr(), scratch.as_mut_ptr(),
        )
    };
    let ms_2b = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(out_idx[0], target as i64);
    println!("2-bit RaBitQ (68 B/vec): top1={} score={:.4} ({:.3} ms, k={})", out_idx[0], out_score[0], ms_2b, got_2b);

    let t1 = Instant::now();
    let got_1b = unsafe {
        rabitq_search_topk(
            codes_1b.as_ptr(), factors_1b.as_ptr(), ptr::null(), int8_vecs.as_ptr(), ptr::null(), ptr::null(),
            n, dim, 1, query.as_ptr(), ptr::null(),
            -1, 0, 0, 2, 256, 5,
            out_idx.as_mut_ptr(), out_score.as_mut_ptr(), scratch.as_mut_ptr(),
        )
    };
    let ms_1b = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(out_idx[0], target as i64);
    println!("1-bit RaBitQ + int8 (292 B/vec): top1={} score={:.4} ({:.3} ms, k={})", out_idx[0], out_score[0], ms_1b, got_1b);
}
