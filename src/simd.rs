/// High-throughput SIMD primitives (AVX2 + FMA on x86_64 with portable scalar fallback).
/// Includes:
/// - Dense FP32 SGEMM via `matrixmultiply::sgemm`
/// - Per-channel symmetric INT8-weight x FP32-activation (W8A32) 4x-tiled AVX2+FMA GEMM
/// - Vectorized SiLU (`x * sigmoid(x)`), bias+SiLU, and numerically stable `log_softmax`

#[inline]
pub fn sgemm_row_major(
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    a: &[f32],
    a_trans: bool,
    b: &[f32],
    b_trans: bool,
    beta: f32,
    c: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if beta == 0.0 {
            c[..m * n].fill(0.0);
        } else if beta != 1.0 {
            for v in &mut c[..m * n] {
                *v *= beta;
            }
        }
        return;
    }
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= k * n);
    debug_assert!(c.len() >= m * n);

    let (rsa, csa) = if a_trans {
        (1isize, m as isize)
    } else {
        (k as isize, 1isize)
    };
    let (rsb, csb) = if b_trans {
        (1isize, k as isize)
    } else {
        (n as isize, 1isize)
    };
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a.as_ptr(),
            rsa,
            csa,
            b.as_ptr(),
            rsb,
            csb,
            beta,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    let z = x.clamp(-20.0, 20.0);
    let inv_ln2 = std::f32::consts::LOG2_E;
    let ln2 = std::f32::consts::LN_2;
    let n = (z * inv_ln2).round();
    let r = z - n * ln2;
    // Degree-5 Horner polynomial on |r| <= ln(2)/2 (~0.3466), max rel error < 2.5e-6
    let p = 1.0
        + r * (1.0
            + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let pow2n = f32::from_bits((((n as i32) + 127) << 23) as u32);
    p * pow2n
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + fast_exp(-x))
}

#[inline(always)]
pub fn silu_grad(x: f32, dy: f32) -> f32 {
    let sig = 1.0 / (1.0 + fast_exp(-x));
    dy * sig * (1.0 + x * (1.0 - sig))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bias_silu_slice_avx2(row: &mut [f32], bias: f32) {
    use std::arch::x86_64::*;
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let vb = _mm256_set1_ps(bias);
    let vmin = _mm256_set1_ps(-20.0);
    let vmax = _mm256_set1_ps(20.0);
    let vinv_ln2 = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let vneg_ln2 = _mm256_set1_ps(-std::f32::consts::LN_2);
    let vone = _mm256_set1_ps(1.0);
    let vc2 = _mm256_set1_ps(0.5);
    let vc3 = _mm256_set1_ps(0.166_666_67);
    let vc4 = _mm256_set1_ps(0.041_666_668);
    let vc5 = _mm256_set1_ps(0.008_333_334);
    let v127 = _mm256_set1_epi32(127);
    let vneg_zero = _mm256_set1_ps(-0.0);

    let mut i = 0usize;
    while i + 8 <= len {
        let x = _mm256_add_ps(_mm256_loadu_ps(ptr.add(i)), vb);
        let nx = _mm256_xor_ps(x, vneg_zero); // -x
        let z = _mm256_min_ps(_mm256_max_ps(nx, vmin), vmax);
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(z, vinv_ln2),
        );
        let r = _mm256_fmadd_ps(n, vneg_ln2, z);

        let mut p = _mm256_fmadd_ps(vc5, r, vc4);
        p = _mm256_fmadd_ps(p, r, vc3);
        p = _mm256_fmadd_ps(p, r, vc2);
        p = _mm256_fmadd_ps(p, r, vone);
        p = _mm256_fmadd_ps(p, r, vone);

        let ni = _mm256_cvtps_epi32(n);
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(ni, v127)));
        let exp_nx = _mm256_mul_ps(p, pow2);
        let denom = _mm256_add_ps(vone, exp_nx);
        let out = _mm256_div_ps(x, denom);
        _mm256_storeu_ps(ptr.add(i), out);
        i += 8;
    }
    while i < len {
        let xv = *ptr.add(i) + bias;
        *ptr.add(i) = silu(xv);
        i += 1;
    }
}

pub fn silu_inplace(buf: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { bias_silu_slice_avx2(buf, 0.0) };
            return;
        }
    }
    for v in buf.iter_mut() {
        *v = silu(*v);
    }
}

/// Add per-channel bias to `(C, Spatial)` row-major buffer and optionally apply AVX2 SiLU in-place.
pub fn add_channel_bias_act(buf: &mut [f32], c: usize, spatial: usize, bias: &[f32], apply_silu: bool) {
    debug_assert_eq!(buf.len(), c * spatial);
    debug_assert_eq!(bias.len(), c);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = apply_silu && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    for ch in 0..c {
        let b = bias[ch];
        let row = &mut buf[ch * spatial..(ch + 1) * spatial];
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                bias_silu_slice_avx2(row, b);
            }
        } else if apply_silu {
            for v in row.iter_mut() {
                *v = silu(*v + b);
            }
        } else {
            for v in row.iter_mut() {
                *v += b;
            }
        }
    }
}

/// Numerically stable row-wise log_softmax with optional boolean class whitelist mask.
pub fn log_softmax_row(logits: &[f32], mask: Option<&[bool]>, out: &mut [f32]) {
    debug_assert_eq!(logits.len(), out.len());
    let mut max_v = f32::NEG_INFINITY;
    if let Some(m) = mask {
        for (i, &v) in logits.iter().enumerate() {
            let mv = if m[i] { v } else { -1.0e30 };
            out[i] = mv;
            if mv > max_v {
                max_v = mv;
            }
        }
    } else {
        for (i, &v) in logits.iter().enumerate() {
            out[i] = v;
            if v > max_v {
                max_v = v;
            }
        }
    }
    let mut sum_exp = 0.0f32;
    for v in out.iter() {
        sum_exp += (*v - max_v).exp();
    }
    let log_denom = max_v + sum_exp.ln();
    for v in out.iter_mut() {
        *v -= log_denom;
    }
}

/// Scalar reference dot product between `i8` weights and `f32` activations.
#[inline]
pub fn dot_i8_f32_scalar(w: &[i8], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = 0.0f32;
    for (&wi, &xi) in w.iter().zip(x.iter()) {
        acc += (wi as f32) * xi;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_f32_avx2(w: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = w.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= len {
        let raw16 = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let lo_i32 = _mm256_cvtepi8_epi32(raw16);
        let hi_128 = _mm_srli_si128::<8>(raw16);
        let hi_i32 = _mm256_cvtepi8_epi32(hi_128);

        let wf0 = _mm256_cvtepi32_ps(lo_i32);
        let wf1 = _mm256_cvtepi32_ps(hi_i32);

        let xf0 = _mm256_loadu_ps(xp.add(i));
        let xf1 = _mm256_loadu_ps(xp.add(i + 8));

        acc0 = _mm256_fmadd_ps(wf0, xf0, acc0);
        acc1 = _mm256_fmadd_ps(wf1, xf1, acc1);
        i += 16;
    }

    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi128 = _mm256_extractf128_ps::<1>(sum256);
    let lo128 = _mm256_castps256_ps128(sum256);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    while i < len {
        total += (*wp.add(i) as f32) * (*xp.add(i));
        i += 1;
    }
    total
}

/// 4-column tiled AVX2+FMA dot product: computes `w . x0..x3` simultaneously,
/// amortizing `i8 -> f32` SIMD unpacking across 4 spatial/temporal vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_i8_f32_avx2(
    w: &[i8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let len = w.len();
    let wp = w.as_ptr();
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let p3 = x3.as_ptr();

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= len {
        let raw16 = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw16));
        let wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(raw16)));

        a0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(p0.add(i)), a0);
        a1 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(p1.add(i)), a1);
        a2 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(p2.add(i)), a2);
        a3 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(p3.add(i)), a3);

        a0 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(p0.add(i + 8)), a0);
        a1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(p1.add(i + 8)), a1);
        a2 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(p2.add(i + 8)), a2);
        a3 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(p3.add(i + 8)), a3);

        i += 16;
    }

    #[inline(always)]
    unsafe fn hsum(v: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s2 = _mm_add_ps(s, sh);
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
    }

    let mut r0 = hsum(a0);
    let mut r1 = hsum(a1);
    let mut r2 = hsum(a2);
    let mut r3 = hsum(a3);

    while i < len {
        let wv = *wp.add(i) as f32;
        r0 += wv * (*p0.add(i));
        r1 += wv * (*p1.add(i));
        r2 += wv * (*p2.add(i));
        r3 += wv * (*p3.add(i));
        i += 1;
    }
    [r0, r1, r2, r3]
}

#[inline]
pub fn dot_i8_f32(w: &[i8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_i8_f32_avx2(w, x) };
        }
    }
    dot_i8_f32_scalar(w, x)
}

/// Fused INT8 Conv GEMM:
/// - `w_q`: `(M, K)` row-major (`M = C_out`, `K = C_in * kH * kW`)
/// - `w_scale`: `[M]`, `bias`: `[M]`
/// - `col_t`: `(N, K)` row-major (`N = H_out * W_out`, transposed im2col so `K` is contiguous)
/// - `out`: `(M, N)` row-major (`C_out, H_out * W_out`), with optional fused SiLU.
pub fn int8_conv_gemm(
    m: usize,
    n: usize,
    k: usize,
    w_q: &[i8],
    w_scale: &[f32],
    bias: &[f32],
    col_t: &[f32],
    apply_silu: bool,
    out: &mut [f32],
) {
    debug_assert_eq!(w_q.len(), m * k);
    debug_assert_eq!(col_t.len(), n * k);
    debug_assert!(out.len() >= m * n);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    for row in 0..m {
        let w_row = &w_q[row * k..(row + 1) * k];
        let scale = w_scale[row];
        let b = bias[row];
        let out_row = &mut out[row * n..(row + 1) * n];

        let mut col = 0usize;
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            while col + 4 <= n {
                let x0 = &col_t[col * k..(col + 1) * k];
                let x1 = &col_t[(col + 1) * k..(col + 2) * k];
                let x2 = &col_t[(col + 2) * k..(col + 3) * k];
                let x3 = &col_t[(col + 3) * k..(col + 4) * k];
                let dots = unsafe { dot4_i8_f32_avx2(w_row, x0, x1, x2, x3) };
                for j in 0..4 {
                    let v = b + scale * dots[j];
                    out_row[col + j] = if apply_silu { silu(v) } else { v };
                }
                col += 4;
            }
        }
        while col < n {
            let x_slice = &col_t[col * k..(col + 1) * k];
            let v = b + scale * dot_i8_f32(w_row, x_slice);
            out_row[col] = if apply_silu { silu(v) } else { v };
            col += 1;
        }
    }
}

/// Fused INT8 Linear GEMM for sequences:
/// - `x`: `(N, K)` row-major (`N = T`, `K = D_in`)
/// - `w_q`: `(M, K)` row-major (`M = D_out`, `K = D_in`)
/// - `out`: `(N, M)` row-major (`T, D_out`), with `beta` accumulation (`0.0` overwrite or `1.0` residual add) and optional SiLU.
pub fn int8_linear_gemm(
    n: usize,
    m: usize,
    k: usize,
    x: &[f32],
    w_q: &[i8],
    w_scale: &[f32],
    bias: &[f32],
    apply_silu: bool,
    residual_add: bool,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), n * k);
    debug_assert_eq!(w_q.len(), m * k);
    debug_assert!(out.len() >= n * m);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    for o in 0..m {
        let w_row = &w_q[o * k..(o + 1) * k];
        let scale = w_scale[o];
        let b = bias[o];

        let mut t = 0usize;
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            while t + 4 <= n {
                let x0 = &x[t * k..(t + 1) * k];
                let x1 = &x[(t + 1) * k..(t + 2) * k];
                let x2 = &x[(t + 2) * k..(t + 3) * k];
                let x3 = &x[(t + 3) * k..(t + 4) * k];
                let dots = unsafe { dot4_i8_f32_avx2(w_row, x0, x1, x2, x3) };
                for j in 0..4 {
                    let mut v = b + scale * dots[j];
                    if apply_silu {
                        v = silu(v);
                    }
                    let idx = (t + j) * m + o;
                    if residual_add {
                        out[idx] += v;
                    } else {
                        out[idx] = v;
                    }
                }
                t += 4;
            }
        }
        while t < n {
            let x_row = &x[t * k..(t + 1) * k];
            let mut v = b + scale * dot_i8_f32(w_row, x_row);
            if apply_silu {
                v = silu(v);
            }
            let idx = t * m + o;
            if residual_add {
                out[idx] += v;
            } else {
                out[idx] = v;
            }
            t += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_avx2_int8_dot_and_gemm_parity() {
        let k = 73; // intentionally non-multiple of 16 to test tail handling
        let w: Vec<i8> = (0..k).map(|i| ((i as isize * 7 - 120) % 127) as i8).collect();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.13) - 2.5).collect();
        let s_ref = dot_i8_f32_scalar(&w, &x);
        let s_fast = dot_i8_f32(&w, &x);
        let tol = 1e-5 * s_ref.abs().max(1.0);
        assert!((s_ref - s_fast).abs() <= tol, "ref={s_ref}, fast={s_fast}");

        let m = 7;
        let n = 11;
        let w_mat: Vec<i8> = (0..m * k).map(|i| ((i as isize * 11 - 90) % 127) as i8).collect();
        let col_t: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.031).sin()).collect();
        let scales: Vec<f32> = (0..m).map(|i| 0.01 + i as f32 * 0.003).collect();
        let bias: Vec<f32> = (0..m).map(|i| -0.2 + i as f32 * 0.1).collect();

        let mut out = vec![0.0f32; m * n];
        int8_conv_gemm(m, n, k, &w_mat, &scales, &bias, &col_t, true, &mut out);

        for r in 0..m {
            for c in 0..n {
                let expected = silu(
                    bias[r]
                        + scales[r]
                            * dot_i8_f32_scalar(
                                &w_mat[r * k..(r + 1) * k],
                                &col_t[c * k..(c + 1) * k],
                            ),
                );
                assert!(
                    (out[r * n + c] - expected).abs() < 1e-4,
                    "mismatch at ({r},{c}): got {}, expected {expected}",
                    out[r * n + c]
                );
            }
        }
    }
}
