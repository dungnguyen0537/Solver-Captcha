use crate::simd::{sgemm_row_major, silu, silu_grad};
use rand::Rng;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Trainable parameter tensor with gradient buffer and weight-decay eligibility flag.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Param {
    pub data: Vec<f32>,
    #[serde(skip)]
    pub grad: Vec<f32>,
    pub decay: bool,
}

impl Param {
    pub fn zeros(len: usize, decay: bool) -> Self {
        Self {
            data: vec![0.0; len],
            grad: vec![0.0; len],
            decay,
        }
    }

    pub fn ones(len: usize, decay: bool) -> Self {
        Self {
            data: vec![1.0; len],
            grad: vec![0.0; len],
            decay,
        }
    }

    pub fn kaiming_normal(len: usize, fan_in: usize, rng: &mut impl Rng, decay: bool) -> Self {
        let std = (2.0 / (fan_in.max(1) as f32)).sqrt();
        let dist = Normal::new(0.0f32, std).unwrap();
        let data: Vec<f32> = (0..len).map(|_| dist.sample(rng)).collect();
        Self {
            data,
            grad: vec![0.0; len],
            decay,
        }
    }

    pub fn xavier_normal(
        len: usize,
        fan_in: usize,
        fan_out: usize,
        rng: &mut impl Rng,
        decay: bool,
    ) -> Self {
        let std = (2.0 / ((fan_in + fan_out).max(1) as f32)).sqrt();
        let dist = Normal::new(0.0f32, std).unwrap();
        let data: Vec<f32> = (0..len).map(|_| dist.sample(rng)).collect();
        Self {
            data,
            grad: vec![0.0; len],
            decay,
        }
    }

    pub fn ensure_grad(&mut self) {
        if self.grad.len() != self.data.len() {
            self.grad.resize(self.data.len(), 0.0);
        }
    }

    pub fn zero_grad(&mut self) {
        self.ensure_grad();
        self.grad.fill(0.0);
    }
}

/// Decoupled AdamW optimizer with global L2 gradient clipping.
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    step_t: u64,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(weight_decay: f32, max_grad_norm: f32) -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            max_grad_norm,
            step_t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn zero_grad(params: &mut [&mut Param]) {
        for p in params.iter_mut() {
            p.zero_grad();
        }
    }

    pub fn step(&mut self, params: &mut [&mut Param], lr: f32) -> f32 {
        if self.m.len() != params.len() {
            self.m = params.iter().map(|p| vec![0.0; p.data.len()]).collect();
            self.v = params.iter().map(|p| vec![0.0; p.data.len()]).collect();
        }

        let mut sq_norm = 0.0f64;
        for p in params.iter_mut() {
            p.ensure_grad();
            for &g in &p.grad {
                if g.is_finite() {
                    sq_norm += (g as f64) * (g as f64);
                }
            }
        }
        let grad_norm = (sq_norm.sqrt()) as f32;
        let clip_scale = if self.max_grad_norm > 0.0 && grad_norm > self.max_grad_norm {
            self.max_grad_norm / (grad_norm + 1e-12)
        } else {
            1.0
        };

        self.step_t += 1;
        let t = self.step_t as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);
        let step_size = lr / bc1;

        for ((p, m_vec), v_vec) in params.iter_mut().zip(self.m.iter_mut()).zip(self.v.iter_mut()) {
            let wd = if p.decay { self.weight_decay } else { 0.0 };
            for i in 0..p.data.len() {
                let raw_g = p.grad[i];
                let g = if raw_g.is_finite() {
                    raw_g * clip_scale
                } else {
                    0.0
                };
                if wd > 0.0 {
                    p.data[i] -= lr * wd * p.data[i];
                }
                m_vec[i] = self.beta1 * m_vec[i] + (1.0 - self.beta1) * g;
                v_vec[i] = self.beta2 * v_vec[i] + (1.0 - self.beta2) * g * g;
                let denom = (v_vec[i] / bc2).sqrt() + self.eps;
                p.data[i] -= step_size * m_vec[i] / denom;
            }
        }
        grad_norm
    }
}

/// Extract `(K = c_in * kh * kw, H_out * W_out)` im2col matrix for a single sample `(c_in, h, w)`.
/// Includes a unit-stride (`sh == 1 && sw == 1`) contiguous row-memcpy fast path.
#[allow(clippy::too_many_arguments)]
pub fn im2col_single(
    img: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    h_out: usize,
    w_out: usize,
    col: &mut [f32],
) {
    let spatial_out = h_out * w_out;
    debug_assert!(col.len() >= c_in * kh * kw * spatial_out);

    if sh == 1 && sw == 1 {
        let mut row_idx = 0usize;
        for c in 0..c_in {
            let img_c = &img[c * h * w..(c + 1) * h * w];
            for ky in 0..kh {
                for kx in 0..kw {
                    let col_row = &mut col[row_idx * spatial_out..(row_idx + 1) * spatial_out];
                    let x_shift = (kx as isize) - (pw as isize);
                    let dst_start = (-x_shift).max(0) as usize;
                    let src_start = x_shift.max(0) as usize;
                    let copy_len = w_out
                        .saturating_sub(dst_start)
                        .min(w.saturating_sub(src_start));

                    for oy in 0..h_out {
                        let iy = (oy + ky) as isize - (ph as isize);
                        let dst_row = &mut col_row[oy * w_out..(oy + 1) * w_out];
                        if iy < 0 || iy >= h as isize || copy_len == 0 {
                            dst_row.fill(0.0);
                        } else {
                            if dst_start > 0 {
                                dst_row[..dst_start].fill(0.0);
                            }
                            let src_row = &img_c[(iy as usize) * w..(iy as usize + 1) * w];
                            dst_row[dst_start..dst_start + copy_len]
                                .copy_from_slice(&src_row[src_start..src_start + copy_len]);
                            if dst_start + copy_len < w_out {
                                dst_row[dst_start + copy_len..].fill(0.0);
                            }
                        }
                    }
                    row_idx += 1;
                }
            }
        }
        return;
    }

    let mut row_idx = 0usize;
    for c in 0..c_in {
        let img_c = &img[c * h * w..(c + 1) * h * w];
        for ky in 0..kh {
            for kx in 0..kw {
                let col_row = &mut col[row_idx * spatial_out..(row_idx + 1) * spatial_out];
                for oy in 0..h_out {
                    let iy = (oy * sh + ky) as isize - (ph as isize);
                    let row_out_base = oy * w_out;
                    if iy < 0 || iy >= h as isize {
                        col_row[row_out_base..row_out_base + w_out].fill(0.0);
                    } else {
                        let iy_u = iy as usize * w;
                        for ox in 0..w_out {
                            let ix = (ox * sw + kx) as isize - (pw as isize);
                            col_row[row_out_base + ox] = if ix < 0 || ix >= w as isize {
                                0.0
                            } else {
                                img_c[iy_u + ix as usize]
                            };
                        }
                    }
                }
                row_idx += 1;
            }
        }
    }
}

/// Transposed `im2col`: writes `(H_out * W_out, K = c_in * kh * kw)` row-major directly into `col_t`
/// with zero intermediate buffer, enabling unit-stride SIMD dot products in inference.
pub fn im2col_transposed_single(
    img: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    h_out: usize,
    w_out: usize,
    col_t: &mut [f32],
) {
    let k = c_in * kh * kw;
    debug_assert!(col_t.len() >= h_out * w_out * k);

    for oy in 0..h_out {
        for ox in 0..w_out {
            let dst = &mut col_t[(oy * w_out + ox) * k..(oy * w_out + ox + 1) * k];
            let mut idx = 0usize;
            for c in 0..c_in {
                let c_base = c * h * w;
                for ky in 0..kh {
                    let iy = (oy * sh + ky) as isize - (ph as isize);
                    if iy < 0 || iy >= h as isize {
                        for _ in 0..kw {
                            dst[idx] = 0.0;
                            idx += 1;
                        }
                    } else {
                        let row_base = c_base + (iy as usize) * w;
                        for kx in 0..kw {
                            let ix = (ox * sw + kx) as isize - (pw as isize);
                            dst[idx] = if ix < 0 || ix >= w as isize {
                                0.0
                            } else {
                                img[row_base + ix as usize]
                            };
                            idx += 1;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn col2im_single(
    col: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    h_out: usize,
    w_out: usize,
    d_img: &mut [f32],
) {
    d_img[..c_in * h * w].fill(0.0);
    let spatial_out = h_out * w_out;

    if sh == 1 && sw == 1 {
        let mut row_idx = 0usize;
        for c in 0..c_in {
            let d_img_c = &mut d_img[c * h * w..(c + 1) * h * w];
            for ky in 0..kh {
                for kx in 0..kw {
                    let col_row = &col[row_idx * spatial_out..(row_idx + 1) * spatial_out];
                    let x_shift = (kx as isize) - (pw as isize);
                    let col_start = (-x_shift).max(0) as usize;
                    let img_start = x_shift.max(0) as usize;
                    let copy_len = w_out
                        .saturating_sub(col_start)
                        .min(w.saturating_sub(img_start));

                    if copy_len > 0 {
                        for oy in 0..h_out {
                            let iy = (oy + ky) as isize - (ph as isize);
                            if iy >= 0 && iy < h as isize {
                                let dst = &mut d_img_c
                                    [(iy as usize) * w + img_start..(iy as usize) * w + img_start + copy_len];
                                let src = &col_row
                                    [oy * w_out + col_start..oy * w_out + col_start + copy_len];
                                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                    *d += s;
                                }
                            }
                        }
                    }
                    row_idx += 1;
                }
            }
        }
        return;
    }

    let mut row_idx = 0usize;
    for c in 0..c_in {
        let d_img_c = &mut d_img[c * h * w..(c + 1) * h * w];
        for ky in 0..kh {
            for kx in 0..kw {
                let col_row = &col[row_idx * spatial_out..(row_idx + 1) * spatial_out];
                for oy in 0..h_out {
                    let iy = (oy * sh + ky) as isize - (ph as isize);
                    if iy >= 0 && iy < h as isize {
                        let iy_u = iy as usize * w;
                        let row_out_base = oy * w_out;
                        for ox in 0..w_out {
                            let ix = (ox * sw + kx) as isize - (pw as isize);
                            if ix >= 0 && ix < w as isize {
                                d_img_c[iy_u + ix as usize] += col_row[row_out_base + ox];
                            }
                        }
                    }
                }
                row_idx += 1;
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conv2d {
    pub c_in: usize,
    pub c_out: usize,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub ph: usize,
    pub pw: usize,
    pub weight: Param,
    pub bias: Option<Param>,
}

pub struct Conv2dCache {
    pub x: Vec<f32>,
    pub b: usize,
    pub h: usize,
    pub w: usize,
    pub h_out: usize,
    pub w_out: usize,
}

impl Conv2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        c_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        has_bias: bool,
        rng: &mut impl Rng,
    ) -> Self {
        let fan_in = c_in * kh * kw;
        let weight = Param::kaiming_normal(c_out * fan_in, fan_in, rng, true);
        let bias = if has_bias {
            Some(Param::zeros(c_out, false))
        } else {
            None
        };
        Self {
            c_in,
            c_out,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            weight,
            bias,
        }
    }

    #[inline]
    pub fn out_dims(&self, h: usize, w: usize) -> (usize, usize) {
        let h_out = (h + 2 * self.ph - self.kh) / self.sh + 1;
        let w_out = (w + 2 * self.pw - self.kw) / self.sw + 1;
        (h_out, w_out)
    }

    pub fn forward(&self, x: &[f32], b: usize, h: usize, w: usize) -> (Vec<f32>, Conv2dCache) {
        debug_assert_eq!(x.len(), b * self.c_in * h * w);
        let (h_out, w_out) = self.out_dims(h, w);
        let in_sample = self.c_in * h * w;
        let out_sample = self.c_out * h_out * w_out;
        let spatial_out = h_out * w_out;
        let k = self.c_in * self.kh * self.kw;
        let is_1x1 = self.kh == 1 && self.kw == 1 && self.sh == 1 && self.sw == 1 && self.ph == 0 && self.pw == 0;

        let mut out = vec![0.0f32; b * out_sample];
        out.par_chunks_mut(out_sample)
            .enumerate()
            .for_each(|(bi, out_b)| {
                let x_b = &x[bi * in_sample..(bi + 1) * in_sample];
                if is_1x1 {
                    sgemm_row_major(
                        self.c_out,
                        k,
                        spatial_out,
                        1.0,
                        &self.weight.data,
                        false,
                        x_b,
                        false,
                        0.0,
                        out_b,
                    );
                } else {
                    let mut col = vec![0.0f32; k * spatial_out];
                    im2col_single(
                        x_b,
                        self.c_in,
                        h,
                        w,
                        self.kh,
                        self.kw,
                        self.sh,
                        self.sw,
                        self.ph,
                        self.pw,
                        h_out,
                        w_out,
                        &mut col,
                    );
                    sgemm_row_major(
                        self.c_out,
                        k,
                        spatial_out,
                        1.0,
                        &self.weight.data,
                        false,
                        &col,
                        false,
                        0.0,
                        out_b,
                    );
                }
                if let Some(ref bias) = self.bias {
                    for c in 0..self.c_out {
                        let bv = bias.data[c];
                        for v in &mut out_b[c * spatial_out..(c + 1) * spatial_out] {
                            *v += bv;
                        }
                    }
                }
            });

        (
            out,
            Conv2dCache {
                x: x.to_vec(),
                b,
                h,
                w,
                h_out,
                w_out,
            },
        )
    }

    pub fn backward(&mut self, dout: &[f32], cache: &Conv2dCache) -> Vec<f32> {
        self.weight.ensure_grad();
        if let Some(ref mut bias) = self.bias {
            bias.ensure_grad();
        }
        let b = cache.b;
        let (h, w, h_out, w_out) = (cache.h, cache.w, cache.h_out, cache.w_out);
        let in_sample = self.c_in * h * w;
        let out_sample = self.c_out * h_out * w_out;
        let spatial_out = h_out * w_out;
        let k = self.c_in * self.kh * self.kw;
        let is_1x1 = self.kh == 1 && self.kw == 1 && self.sh == 1 && self.sw == 1 && self.ph == 0 && self.pw == 0;

        let mut dx = vec![0.0f32; b * in_sample];
        let w_data = &self.weight.data;

        let dw_per_sample: Vec<Vec<f32>> = dx
            .par_chunks_mut(in_sample)
            .enumerate()
            .map(|(bi, dx_b)| {
                let x_b = &cache.x[bi * in_sample..(bi + 1) * in_sample];
                let dout_b = &dout[bi * out_sample..(bi + 1) * out_sample];
                let mut dw_local = vec![0.0f32; self.c_out * k];

                if is_1x1 {
                    sgemm_row_major(
                        self.c_out,
                        spatial_out,
                        k,
                        1.0,
                        dout_b,
                        false,
                        x_b,
                        true,
                        0.0,
                        &mut dw_local,
                    );
                    sgemm_row_major(
                        k,
                        self.c_out,
                        spatial_out,
                        1.0,
                        w_data,
                        true,
                        dout_b,
                        false,
                        0.0,
                        dx_b,
                    );
                } else {
                    let mut col = vec![0.0f32; k * spatial_out];
                    im2col_single(
                        x_b,
                        self.c_in,
                        h,
                        w,
                        self.kh,
                        self.kw,
                        self.sh,
                        self.sw,
                        self.ph,
                        self.pw,
                        h_out,
                        w_out,
                        &mut col,
                    );
                    sgemm_row_major(
                        self.c_out,
                        spatial_out,
                        k,
                        1.0,
                        dout_b,
                        false,
                        &col,
                        true,
                        0.0,
                        &mut dw_local,
                    );
                    let mut dcol = vec![0.0f32; k * spatial_out];
                    sgemm_row_major(
                        k,
                        self.c_out,
                        spatial_out,
                        1.0,
                        w_data,
                        true,
                        dout_b,
                        false,
                        0.0,
                        &mut dcol,
                    );
                    col2im_single(
                        &dcol,
                        self.c_in,
                        h,
                        w,
                        self.kh,
                        self.kw,
                        self.sh,
                        self.sw,
                        self.ph,
                        self.pw,
                        h_out,
                        w_out,
                        dx_b,
                    );
                }
                dw_local
            })
            .collect();

        for dw_b in dw_per_sample {
            for (g, d) in self.weight.grad.iter_mut().zip(dw_b.iter()) {
                *g += *d;
            }
        }

        if let Some(ref mut bias) = self.bias {
            for bi in 0..b {
                let dout_b = &dout[bi * out_sample..(bi + 1) * out_sample];
                for c in 0..self.c_out {
                    let sum_c: f32 = dout_b[c * spatial_out..(c + 1) * spatial_out].iter().sum();
                    bias.grad[c] += sum_c;
                }
            }
        }

        dx
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.weight);
        if let Some(ref mut b) = self.bias {
            out.push(b);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchNorm2d {
    pub channels: usize,
    pub eps: f32,
    pub momentum: f32,
    pub gamma: Param,
    pub beta: Param,
    pub running_mean: Vec<f32>,
    pub running_var: Vec<f32>,
}

pub struct BatchNorm2dCache {
    pub x_hat: Vec<f32>,
    pub inv_std: Vec<f32>,
    pub b: usize,
    pub spatial: usize,
}

impl BatchNorm2d {
    pub fn new(channels: usize) -> Self {
        Self {
            channels,
            eps: 1e-5,
            momentum: 0.1,
            gamma: Param::ones(channels, false),
            beta: Param::zeros(channels, false),
            running_mean: vec![0.0; channels],
            running_var: vec![1.0; channels],
        }
    }

    pub fn forward(
        &mut self,
        x: &[f32],
        b: usize,
        spatial: usize,
        train: bool,
    ) -> (Vec<f32>, BatchNorm2dCache) {
        let c = self.channels;
        debug_assert_eq!(x.len(), b * c * spatial);
        let n = (b * spatial) as f32;
        let mut out = vec![0.0f32; x.len()];
        let mut x_hat = vec![0.0f32; x.len()];
        let mut inv_std = vec![0.0f32; c];

        for ch in 0..c {
            let (mean, var) = if train && (b * spatial) > 1 {
                let mut sum = 0.0f64;
                for bi in 0..b {
                    let base = (bi * c + ch) * spatial;
                    for &v in &x[base..base + spatial] {
                        sum += v as f64;
                    }
                }
                let mean = (sum / (n as f64)) as f32;
                let mut vsum = 0.0f64;
                for bi in 0..b {
                    let base = (bi * c + ch) * spatial;
                    for &v in &x[base..base + spatial] {
                        let d = (v - mean) as f64;
                        vsum += d * d;
                    }
                }
                let var = (vsum / (n as f64)) as f32;
                let unbiased_var = (vsum / ((n as f64 - 1.0).max(1.0))) as f32;
                self.running_mean[ch] =
                    (1.0 - self.momentum) * self.running_mean[ch] + self.momentum * mean;
                self.running_var[ch] =
                    (1.0 - self.momentum) * self.running_var[ch] + self.momentum * unbiased_var;
                (mean, var)
            } else {
                (self.running_mean[ch], self.running_var[ch])
            };

            let istd = 1.0 / (var + self.eps).sqrt();
            inv_std[ch] = istd;
            let g = self.gamma.data[ch];
            let bt = self.beta.data[ch];

            for bi in 0..b {
                let base = (bi * c + ch) * spatial;
                for i in 0..spatial {
                    let xh = (x[base + i] - mean) * istd;
                    x_hat[base + i] = xh;
                    out[base + i] = g * xh + bt;
                }
            }
        }

        (
            out,
            BatchNorm2dCache {
                x_hat,
                inv_std,
                b,
                spatial,
            },
        )
    }

    pub fn backward(&mut self, dout: &[f32], cache: &BatchNorm2dCache) -> Vec<f32> {
        self.gamma.ensure_grad();
        self.beta.ensure_grad();
        let c = self.channels;
        let b = cache.b;
        let spatial = cache.spatial;
        let n = (b * spatial) as f32;
        let mut dx = vec![0.0f32; dout.len()];

        for ch in 0..c {
            let mut sum_dy = 0.0f64;
            let mut sum_dy_xhat = 0.0f64;
            for bi in 0..b {
                let base = (bi * c + ch) * spatial;
                for i in 0..spatial {
                    let dy = dout[base + i] as f64;
                    let xh = cache.x_hat[base + i] as f64;
                    sum_dy += dy;
                    sum_dy_xhat += dy * xh;
                }
            }
            self.gamma.grad[ch] += sum_dy_xhat as f32;
            self.beta.grad[ch] += sum_dy as f32;

            let scale = (self.gamma.data[ch] * cache.inv_std[ch]) / n;
            let s_dy = sum_dy as f32;
            let s_dy_xh = sum_dy_xhat as f32;
            for bi in 0..b {
                let base = (bi * c + ch) * spatial;
                for i in 0..spatial {
                    dx[base + i] = scale * (n * dout[base + i] - s_dy - cache.x_hat[base + i] * s_dy_xh);
                }
            }
        }
        dx
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.gamma);
        out.push(&mut self.beta);
    }
}

/// Algebraically fuse a `Conv2d` + `BatchNorm2d` pair into `(fused_weight, fused_bias)`.
pub fn fuse_conv_bn(conv: &Conv2d, bn: &BatchNorm2d) -> (Vec<f32>, Vec<f32>) {
    let c_out = conv.c_out;
    let kernel_elems = conv.c_in * conv.kh * conv.kw;
    let mut fused_w = vec![0.0f32; c_out * kernel_elems];
    let mut fused_b = vec![0.0f32; c_out];

    for o in 0..c_out {
        let scale = bn.gamma.data[o] / (bn.running_var[o] + bn.eps).sqrt();
        let conv_b = conv.bias.as_ref().map(|b| b.data[o]).unwrap_or(0.0);
        fused_b[o] = (conv_b - bn.running_mean[o]) * scale + bn.beta.data[o];
        let src = &conv.weight.data[o * kernel_elems..(o + 1) * kernel_elems];
        let dst = &mut fused_w[o * kernel_elems..(o + 1) * kernel_elems];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * scale;
        }
    }
    (fused_w, fused_b)
}

/// Structural Re-parameterization Block (`RepConv2d` inspired by RepVGG & PP-LCNet):
/// - Training: `Conv3x3 + BN` + `Conv1x1 + BN` (+ `Identity + BN` if `c_in == c_out`) -> `SiLU`.
/// - Inference (`fuse()`): Algebraically collapses into ONE single `Conv3x3 + bias` + `SiLU`!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepConv2d {
    pub c_in: usize,
    pub c_out: usize,
    pub conv3x3: Conv2d,
    pub bn3x3: BatchNorm2d,
    pub conv1x1: Conv2d,
    pub bn1x1: BatchNorm2d,
    pub bn_id: Option<BatchNorm2d>,
}

pub struct RepConv2dCache {
    pub c3: Conv2dCache,
    pub b3: BatchNorm2dCache,
    pub c1: Conv2dCache,
    pub b1: BatchNorm2dCache,
    pub bid: Option<BatchNorm2dCache>,
    pub pre_act: Vec<f32>,
}

impl RepConv2d {
    pub fn new(c_in: usize, c_out: usize, rng: &mut impl Rng) -> Self {
        let conv3x3 = Conv2d::new(c_in, c_out, 3, 3, 1, 1, 1, 1, false, rng);
        let bn3x3 = BatchNorm2d::new(c_out);
        let conv1x1 = Conv2d::new(c_in, c_out, 1, 1, 1, 1, 0, 0, false, rng);
        let bn1x1 = BatchNorm2d::new(c_out);
        let bn_id = if c_in == c_out {
            Some(BatchNorm2d::new(c_out))
        } else {
            None
        };
        Self {
            c_in,
            c_out,
            conv3x3,
            bn3x3,
            conv1x1,
            bn1x1,
            bn_id,
        }
    }

    pub fn forward(
        &mut self,
        x: &[f32],
        b: usize,
        h: usize,
        w: usize,
        train: bool,
    ) -> (Vec<f32>, RepConv2dCache) {
        let spatial = h * w;
        let (o3, c3) = self.conv3x3.forward(x, b, h, w);
        let (y3, b3) = self.bn3x3.forward(&o3, b, spatial, train);

        let (o1, c1) = self.conv1x1.forward(x, b, h, w);
        let (y1, b1) = self.bn1x1.forward(&o1, b, spatial, train);

        let mut pre_act = y3;
        for (dst, &v) in pre_act.iter_mut().zip(y1.iter()) {
            *dst += v;
        }

        let bid = if let Some(ref mut bn_id) = self.bn_id {
            let (yid, cid) = bn_id.forward(x, b, spatial, train);
            for (dst, &v) in pre_act.iter_mut().zip(yid.iter()) {
                *dst += v;
            }
            Some(cid)
        } else {
            None
        };

        let out: Vec<f32> = pre_act.iter().map(|&v| silu(v)).collect();
        (
            out,
            RepConv2dCache {
                c3,
                b3,
                c1,
                b1,
                bid,
                pre_act,
            },
        )
    }

    pub fn backward(&mut self, dout: &[f32], cache: &RepConv2dCache) -> Vec<f32> {
        let dpre: Vec<f32> = cache
            .pre_act
            .iter()
            .zip(dout.iter())
            .map(|(&x, &dy)| silu_grad(x, dy))
            .collect();

        let db3 = self.bn3x3.backward(&dpre, &cache.b3);
        let mut dx = self.conv3x3.backward(&db3, &cache.c3);

        let db1 = self.bn1x1.backward(&dpre, &cache.b1);
        let dx1 = self.conv1x1.backward(&db1, &cache.c1);
        for (a, &b) in dx.iter_mut().zip(dx1.iter()) {
            *a += b;
        }

        if let (Some(ref mut bn_id), Some(ref cid)) = (&mut self.bn_id, &cache.bid) {
            let dx_id = bn_id.backward(&dpre, cid);
            for (a, &b) in dx.iter_mut().zip(dx_id.iter()) {
                *a += b;
            }
        }
        dx
    }

    /// Collapse all 2 or 3 branches + BatchNorms into a single `(c_out, c_in, 3, 3)` kernel + `(c_out)` bias.
    pub fn fuse_to_3x3(&self) -> (Vec<f32>, Vec<f32>) {
        let (mut w3, mut b3) = fuse_conv_bn(&self.conv3x3, &self.bn3x3);
        let (w1, b1) = fuse_conv_bn(&self.conv1x1, &self.bn1x1);

        // Add 1x1 fused weights into center cell (ky=1, kx=1 -> offset 4 in 3x3)
        for o in 0..self.c_out {
            b3[o] += b1[o];
            for i in 0..self.c_in {
                w3[(o * self.c_in + i) * 9 + 4] += w1[o * self.c_in + i];
            }
        }

        // Add identity branch Dirac delta at center cell (o == i, offset 4)
        if let Some(ref bn_id) = self.bn_id {
            for o in 0..self.c_out {
                let scale = bn_id.gamma.data[o] / (bn_id.running_var[o] + bn_id.eps).sqrt();
                b3[o] += -bn_id.running_mean[o] * scale + bn_id.beta.data[o];
                w3[(o * self.c_in + o) * 9 + 4] += scale;
            }
        }
        (w3, b3)
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        self.conv3x3.collect_params(out);
        self.bn3x3.collect_params(out);
        self.conv1x1.collect_params(out);
        self.bn1x1.collect_params(out);
        if let Some(ref mut bn_id) = self.bn_id {
            bn_id.collect_params(out);
        }
    }
}

/// 2D MaxPooling supporting both symmetric `(2, 2)` and asymmetric `(2, 1)` vertical collapse.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MaxPool2d {
    pub kh: usize,
    pub kw: usize,
}

pub struct MaxPool2dCache {
    pub argmax: Vec<usize>,
    pub in_len: usize,
}

impl MaxPool2d {
    pub fn new(kh: usize, kw: usize) -> Self {
        Self { kh, kw }
    }

    pub fn forward(&self, x: &[f32], b: usize, c: usize, h: usize, w: usize) -> (Vec<f32>, MaxPool2dCache) {
        let h_out = h / self.kh;
        let w_out = w / self.kw;
        let bc = b * c;
        let mut out = vec![0.0f32; bc * h_out * w_out];
        let mut argmax = vec![0usize; bc * h_out * w_out];

        for plane in 0..bc {
            let in_base = plane * h * w;
            let out_base = plane * h_out * w_out;
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let mut best_val = f32::NEG_INFINITY;
                    let mut best_idx = in_base;
                    for ky in 0..self.kh {
                        let iy = oy * self.kh + ky;
                        for kx in 0..self.kw {
                            let ix = ox * self.kw + kx;
                            let idx = in_base + iy * w + ix;
                            let v = x[idx];
                            if v > best_val {
                                best_val = v;
                                best_idx = idx;
                            }
                        }
                    }
                    out[out_base + oy * w_out + ox] = best_val;
                    argmax[out_base + oy * w_out + ox] = best_idx;
                }
            }
        }
        (
            out,
            MaxPool2dCache {
                argmax,
                in_len: x.len(),
            },
        )
    }

    pub fn backward(&self, dout: &[f32], cache: &MaxPool2dCache) -> Vec<f32> {
        let mut dx = vec![0.0f32; cache.in_len];
        for (&idx, &g) in cache.argmax.iter().zip(dout.iter()) {
            dx[idx] += g;
        }
        dx
    }
}

/// 1D Depthwise Convolution over `(B, T, D)` along time dimension `T` for SVTR local character-stroke mixing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthwiseConv1d {
    pub dim: usize,
    pub kernel: usize,
    pub pad: usize,
    pub weight: Param, // (dim, kernel)
    pub bias: Param,   // (dim)
}

pub struct DepthwiseConv1dCache {
    pub x: Vec<f32>,
    pub b: usize,
    pub t: usize,
}

impl DepthwiseConv1d {
    pub fn new(dim: usize, kernel: usize, rng: &mut impl Rng) -> Self {
        let pad = kernel / 2;
        Self {
            dim,
            kernel,
            pad,
            weight: Param::kaiming_normal(dim * kernel, kernel, rng, true),
            bias: Param::zeros(dim, false),
        }
    }

    pub fn forward(&self, x: &[f32], b: usize, t: usize) -> (Vec<f32>, DepthwiseConv1dCache) {
        let d = self.dim;
        debug_assert_eq!(x.len(), b * t * d);
        let mut out = vec![0.0f32; x.len()];
        let k = self.kernel;
        let pad = self.pad as isize;

        for bi in 0..b {
            let base = bi * t * d;
            for ti in 0..t {
                let dst = &mut out[base + ti * d..base + (ti + 1) * d];
                dst.copy_from_slice(&self.bias.data);
                for ki in 0..k {
                    let src_t = (ti + ki) as isize - pad;
                    if src_t >= 0 && src_t < t as isize {
                        let src = &x[base + (src_t as usize) * d..base + (src_t as usize + 1) * d];
                        for ch in 0..d {
                            dst[ch] += src[ch] * self.weight.data[ch * k + ki];
                        }
                    }
                }
            }
        }
        (out, DepthwiseConv1dCache { x: x.to_vec(), b, t })
    }

    pub fn backward(&mut self, dout: &[f32], cache: &DepthwiseConv1dCache) -> Vec<f32> {
        self.weight.ensure_grad();
        self.bias.ensure_grad();
        let (b, t, d, k) = (cache.b, cache.t, self.dim, self.kernel);
        let pad = self.pad as isize;
        let mut dx = vec![0.0f32; cache.x.len()];

        for bi in 0..b {
            let base = bi * t * d;
            for ti in 0..t {
                let dy = &dout[base + ti * d..base + (ti + 1) * d];
                for ch in 0..d {
                    self.bias.grad[ch] += dy[ch];
                }
                for ki in 0..k {
                    let src_t = (ti + ki) as isize - pad;
                    if src_t >= 0 && src_t < t as isize {
                        let st = src_t as usize;
                        for ch in 0..d {
                            let g = dy[ch];
                            self.weight.grad[ch * k + ki] += cache.x[base + st * d + ch] * g;
                            dx[base + st * d + ch] += self.weight.data[ch * k + ki] * g;
                        }
                    }
                }
            }
        }
        dx
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.weight);
        out.push(&mut self.bias);
    }
}

/// Token-wise LayerNorm across last dimension `dim` on `(N, dim)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerNorm {
    pub dim: usize,
    pub eps: f32,
    pub gamma: Param,
    pub beta: Param,
}

pub struct LayerNormCache {
    pub x_hat: Vec<f32>,
    pub inv_std: Vec<f32>,
}

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            eps: 1e-5,
            gamma: Param::ones(dim, false),
            beta: Param::zeros(dim, false),
        }
    }

    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, LayerNormCache) {
        let d = self.dim;
        let rows = x.len() / d;
        let mut out = vec![0.0f32; x.len()];
        let mut x_hat = vec![0.0f32; x.len()];
        let mut inv_std = vec![0.0f32; rows];
        let inv_d = 1.0 / (d as f32);

        for r in 0..rows {
            let row = &x[r * d..(r + 1) * d];
            let mean: f32 = row.iter().sum::<f32>() * inv_d;
            let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
            let istd = 1.0 / (var + self.eps).sqrt();
            inv_std[r] = istd;
            for i in 0..d {
                let xh = (row[i] - mean) * istd;
                x_hat[r * d + i] = xh;
                out[r * d + i] = self.gamma.data[i] * xh + self.beta.data[i];
            }
        }
        (out, LayerNormCache { x_hat, inv_std })
    }

    pub fn backward(&mut self, dout: &[f32], cache: &LayerNormCache) -> Vec<f32> {
        self.gamma.ensure_grad();
        self.beta.ensure_grad();
        let d = self.dim;
        let rows = dout.len() / d;
        let df = d as f32;
        let mut dx = vec![0.0f32; dout.len()];

        for r in 0..rows {
            let dy_row = &dout[r * d..(r + 1) * d];
            let xh_row = &cache.x_hat[r * d..(r + 1) * d];
            let mut sum_dy_g = 0.0f32;
            let mut sum_dy_g_xh = 0.0f32;
            for i in 0..d {
                self.gamma.grad[i] += dy_row[i] * xh_row[i];
                self.beta.grad[i] += dy_row[i];
                let dyg = dy_row[i] * self.gamma.data[i];
                sum_dy_g += dyg;
                sum_dy_g_xh += dyg * xh_row[i];
            }
            let scale = cache.inv_std[r] / df;
            for i in 0..d {
                let dyg = dy_row[i] * self.gamma.data[i];
                dx[r * d + i] = scale * (df * dyg - sum_dy_g - xh_row[i] * sum_dy_g_xh);
            }
        }
        dx
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.gamma);
        out.push(&mut self.beta);
    }
}

/// Dense Linear layer `y = x W^T + b` where `W` has shape `(d_out, d_in)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Linear {
    pub d_in: usize,
    pub d_out: usize,
    pub weight: Param, // (d_out, d_in)
    pub bias: Param,   // (d_out)
}

pub struct LinearCache {
    pub x: Vec<f32>,
    pub rows: usize,
}

impl Linear {
    pub fn new(d_in: usize, d_out: usize, rng: &mut impl Rng) -> Self {
        Self {
            d_in,
            d_out,
            weight: Param::xavier_normal(d_out * d_in, d_in, d_out, rng, true),
            bias: Param::zeros(d_out, false),
        }
    }

    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, LinearCache) {
        let rows = x.len() / self.d_in;
        debug_assert_eq!(x.len(), rows * self.d_in);
        let mut out = vec![0.0f32; rows * self.d_out];
        sgemm_row_major(
            rows,
            self.d_in,
            self.d_out,
            1.0,
            x,
            false,
            &self.weight.data,
            true,
            0.0,
            &mut out,
        );
        for r in 0..rows {
            let dst = &mut out[r * self.d_out..(r + 1) * self.d_out];
            for (v, &b) in dst.iter_mut().zip(self.bias.data.iter()) {
                *v += b;
            }
        }
        (out, LinearCache { x: x.to_vec(), rows })
    }

    pub fn backward(&mut self, dout: &[f32], cache: &LinearCache) -> Vec<f32> {
        self.weight.ensure_grad();
        self.bias.ensure_grad();
        let rows = cache.rows;
        debug_assert_eq!(dout.len(), rows * self.d_out);

        // dW += dout^T * x  -> (d_out, rows) * (rows, d_in)
        sgemm_row_major(
            self.d_out,
            rows,
            self.d_in,
            1.0,
            dout,
            true,
            &cache.x,
            false,
            1.0,
            &mut self.weight.grad,
        );

        for r in 0..rows {
            let dy = &dout[r * self.d_out..(r + 1) * self.d_out];
            for (bg, &g) in self.bias.grad.iter_mut().zip(dy.iter()) {
                *bg += g;
            }
        }

        // dx = dout * W -> (rows, d_out) * (d_out, d_in)
        let mut dx = vec![0.0f32; rows * self.d_in];
        sgemm_row_major(
            rows,
            self.d_out,
            self.d_in,
            1.0,
            dout,
            false,
            &self.weight.data,
            false,
            0.0,
            &mut dx,
        );
        dx
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.weight);
        out.push(&mut self.bias);
    }
}

/// Multi-Head Self-Attention over `(B, T, D)` for SVTR global sequence context mixing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiHeadSelfAttention {
    pub dim: usize,
    pub num_heads: usize,
    pub qkv: Linear,
    pub proj: Linear,
}

pub struct MhsaCache {
    pub qkv_cache: LinearCache,
    pub proj_cache: LinearCache,
    pub q: Vec<f32>,    // (B * H, T, dh)
    pub k: Vec<f32>,    // (B * H, T, dh)
    pub v: Vec<f32>,    // (B * H, T, dh)
    pub attn: Vec<f32>, // (B * H, T, T)
    pub b: usize,
    pub t: usize,
}

impl MultiHeadSelfAttention {
    pub fn new(dim: usize, num_heads: usize, rng: &mut impl Rng) -> Self {
        assert_eq!(dim % num_heads, 0);
        Self {
            dim,
            num_heads,
            qkv: Linear::new(dim, 3 * dim, rng),
            proj: Linear::new(dim, dim, rng),
        }
    }

    pub fn forward(&self, x: &[f32], b: usize, t: usize) -> (Vec<f32>, MhsaCache) {
        let d = self.dim;
        let h = self.num_heads;
        let dh = d / h;
        let scale = 1.0 / (dh as f32).sqrt();

        let (qkv_out, qkv_cache) = self.qkv.forward(x);
        let bh = b * h;
        let mut q = vec![0.0f32; bh * t * dh];
        let mut k = vec![0.0f32; bh * t * dh];
        let mut v = vec![0.0f32; bh * t * dh];

        for bi in 0..b {
            for ti in 0..t {
                let src = &qkv_out[(bi * t + ti) * 3 * d..(bi * t + ti + 1) * 3 * d];
                for hi in 0..h {
                    let dst_base = ((bi * h + hi) * t + ti) * dh;
                    q[dst_base..dst_base + dh].copy_from_slice(&src[hi * dh..(hi + 1) * dh]);
                    k[dst_base..dst_base + dh]
                        .copy_from_slice(&src[d + hi * dh..d + (hi + 1) * dh]);
                    v[dst_base..dst_base + dh]
                        .copy_from_slice(&src[2 * d + hi * dh..2 * d + (hi + 1) * dh]);
                }
            }
        }

        let mut attn = vec![0.0f32; bh * t * t];
        let mut ctx_bh = vec![0.0f32; bh * t * dh];

        for bhi in 0..bh {
            let q_s = &q[bhi * t * dh..(bhi + 1) * t * dh];
            let k_s = &k[bhi * t * dh..(bhi + 1) * t * dh];
            let v_s = &v[bhi * t * dh..(bhi + 1) * t * dh];
            let a_s = &mut attn[bhi * t * t..(bhi + 1) * t * t];
            let c_s = &mut ctx_bh[bhi * t * dh..(bhi + 1) * t * dh];

            sgemm_row_major(t, dh, t, scale, q_s, false, k_s, true, 0.0, a_s);
            for row in a_s.chunks_exact_mut(t) {
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for val in row.iter_mut() {
                    *val = (*val - max_v).exp();
                    sum += *val;
                }
                let inv = 1.0 / sum;
                for val in row.iter_mut() {
                    *val *= inv;
                }
            }
            sgemm_row_major(t, t, dh, 1.0, a_s, false, v_s, false, 0.0, c_s);
        }

        let mut merged = vec![0.0f32; b * t * d];
        for bi in 0..b {
            for ti in 0..t {
                let dst = &mut merged[(bi * t + ti) * d..(bi * t + ti + 1) * d];
                for hi in 0..h {
                    let src_base = ((bi * h + hi) * t + ti) * dh;
                    dst[hi * dh..(hi + 1) * dh].copy_from_slice(&ctx_bh[src_base..src_base + dh]);
                }
            }
        }

        let (out, proj_cache) = self.proj.forward(&merged);
        (
            out,
            MhsaCache {
                qkv_cache,
                proj_cache,
                q,
                k,
                v,
                attn,
                b,
                t,
            },
        )
    }

    pub fn backward(&mut self, dout: &[f32], cache: &MhsaCache) -> Vec<f32> {
        let d = self.dim;
        let h = self.num_heads;
        let dh = d / h;
        let (b, t) = (cache.b, cache.t);
        let bh = b * h;
        let scale = 1.0 / (dh as f32).sqrt();

        let dmerged = self.proj.backward(dout, &cache.proj_cache);
        let mut dctx_bh = vec![0.0f32; bh * t * dh];
        for bi in 0..b {
            for ti in 0..t {
                let src = &dmerged[(bi * t + ti) * d..(bi * t + ti + 1) * d];
                for hi in 0..h {
                    let dst_base = ((bi * h + hi) * t + ti) * dh;
                    dctx_bh[dst_base..dst_base + dh].copy_from_slice(&src[hi * dh..(hi + 1) * dh]);
                }
            }
        }

        let mut dq = vec![0.0f32; bh * t * dh];
        let mut dk = vec![0.0f32; bh * t * dh];
        let mut dv = vec![0.0f32; bh * t * dh];
        let mut dscores = vec![0.0f32; t * t];

        for bhi in 0..bh {
            let q_s = &cache.q[bhi * t * dh..(bhi + 1) * t * dh];
            let k_s = &cache.k[bhi * t * dh..(bhi + 1) * t * dh];
            let v_s = &cache.v[bhi * t * dh..(bhi + 1) * t * dh];
            let a_s = &cache.attn[bhi * t * t..(bhi + 1) * t * t];
            let dc_s = &dctx_bh[bhi * t * dh..(bhi + 1) * t * dh];

            let dq_s = &mut dq[bhi * t * dh..(bhi + 1) * t * dh];
            let dk_s = &mut dk[bhi * t * dh..(bhi + 1) * t * dh];
            let dv_s = &mut dv[bhi * t * dh..(bhi + 1) * t * dh];

            // dV = A^T * dC
            sgemm_row_major(t, t, dh, 1.0, a_s, true, dc_s, false, 0.0, dv_s);
            // dA = dC * V^T
            sgemm_row_major(t, dh, t, 1.0, dc_s, false, v_s, true, 0.0, &mut dscores);

            // Softmax backward row-by-row: dS_j = A_j * (dA_j - sum_k A_k * dA_k)
            for (a_row, ds_row) in a_s.chunks_exact(t).zip(dscores.chunks_exact_mut(t)) {
                let dot: f32 = a_row.iter().zip(ds_row.iter()).map(|(&a, &da)| a * da).sum();
                for (ds, &a) in ds_row.iter_mut().zip(a_row.iter()) {
                    *ds = a * (*ds - dot);
                }
            }

            // dQ = scale * dS * K
            sgemm_row_major(t, t, dh, scale, &dscores, false, k_s, false, 0.0, dq_s);
            // dK = scale * dS^T * Q
            sgemm_row_major(t, t, dh, scale, &dscores, true, q_s, false, 0.0, dk_s);
        }

        let mut dqkv = vec![0.0f32; b * t * 3 * d];
        for bi in 0..b {
            for ti in 0..t {
                let dst = &mut dqkv[(bi * t + ti) * 3 * d..(bi * t + ti + 1) * 3 * d];
                for hi in 0..h {
                    let src_base = ((bi * h + hi) * t + ti) * dh;
                    dst[hi * dh..(hi + 1) * dh].copy_from_slice(&dq[src_base..src_base + dh]);
                    dst[d + hi * dh..d + (hi + 1) * dh]
                        .copy_from_slice(&dk[src_base..src_base + dh]);
                    dst[2 * d + hi * dh..2 * d + (hi + 1) * dh]
                        .copy_from_slice(&dv[src_base..src_base + dh]);
                }
            }
        }

        self.qkv.backward(&dqkv, &cache.qkv_cache)
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        self.qkv.collect_params(out);
        self.proj.collect_params(out);
    }
}

/// Hybrid SVTRv2-Lite Sequence Block:
/// 1) Local character-stroke mixer: `x + Linear_pw(SiLU(DWConv1d_k5(LN1(x))))`
/// 2) Global context mixer: `x + MHSA(LN2(x))`
/// 3) Channel FFN: `x + FFN2(SiLU(FFN1(LN3(x))))`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SvtrBlock {
    pub dim: usize,
    pub ln1: LayerNorm,
    pub dw_conv: DepthwiseConv1d,
    pub pw_proj: Linear,
    pub ln2: LayerNorm,
    pub mhsa: MultiHeadSelfAttention,
    pub ln3: LayerNorm,
    pub ffn1: Linear,
    pub ffn2: Linear,
}

pub struct SvtrBlockCache {
    pub ln1_c: LayerNormCache,
    pub dw_c: DepthwiseConv1dCache,
    pub dw_pre_act: Vec<f32>,
    pub pw_c: LinearCache,
    pub ln2_c: LayerNormCache,
    pub mhsa_c: MhsaCache,
    pub ln3_c: LayerNormCache,
    pub ffn1_c: LinearCache,
    pub ffn1_pre_act: Vec<f32>,
    pub ffn2_c: LinearCache,
}

impl SvtrBlock {
    pub fn new(dim: usize, num_heads: usize, mlp_ratio: usize, rng: &mut impl Rng) -> Self {
        let hidden = dim * mlp_ratio;
        Self {
            dim,
            ln1: LayerNorm::new(dim),
            dw_conv: DepthwiseConv1d::new(dim, 5, rng),
            pw_proj: Linear::new(dim, dim, rng),
            ln2: LayerNorm::new(dim),
            mhsa: MultiHeadSelfAttention::new(dim, num_heads, rng),
            ln3: LayerNorm::new(dim),
            ffn1: Linear::new(dim, hidden, rng),
            ffn2: Linear::new(hidden, dim, rng),
        }
    }

    pub fn forward(&self, x: &[f32], b: usize, t: usize) -> (Vec<f32>, SvtrBlockCache) {
        // 1. Local stroke mixer
        let (n1, ln1_c) = self.ln1.forward(x);
        let (dw_pre_act, dw_c) = self.dw_conv.forward(&n1, b, t);
        let dw_act: Vec<f32> = dw_pre_act.iter().map(|&v| silu(v)).collect();
        let (pw_out, pw_c) = self.pw_proj.forward(&dw_act);
        let r1: Vec<f32> = x.iter().zip(pw_out.iter()).map(|(&a, &b)| a + b).collect();

        // 2. Global MHSA mixer
        let (n2, ln2_c) = self.ln2.forward(&r1);
        let (attn_out, mhsa_c) = self.mhsa.forward(&n2, b, t);
        let r2: Vec<f32> = r1.iter().zip(attn_out.iter()).map(|(&a, &b)| a + b).collect();

        // 3. FFN
        let (n3, ln3_c) = self.ln3.forward(&r2);
        let (ffn1_pre_act, ffn1_c) = self.ffn1.forward(&n3);
        let ffn1_act: Vec<f32> = ffn1_pre_act.iter().map(|&v| silu(v)).collect();
        let (ffn2_out, ffn2_c) = self.ffn2.forward(&ffn1_act);
        let out: Vec<f32> = r2.iter().zip(ffn2_out.iter()).map(|(&a, &b)| a + b).collect();

        (
            out,
            SvtrBlockCache {
                ln1_c,
                dw_c,
                dw_pre_act,
                pw_c,
                ln2_c,
                mhsa_c,
                ln3_c,
                ffn1_c,
                ffn1_pre_act,
                ffn2_c,
            },
        )
    }

    pub fn backward(&mut self, dout: &[f32], cache: &SvtrBlockCache) -> Vec<f32> {
        // Backprop FFN residual
        let dffn1_act = self.ffn2.backward(dout, &cache.ffn2_c);
        let dffn1_pre: Vec<f32> = cache
            .ffn1_pre_act
            .iter()
            .zip(dffn1_act.iter())
            .map(|(&x, &dy)| silu_grad(x, dy))
            .collect();
        let dn3 = self.ffn1.backward(&dffn1_pre, &cache.ffn1_c);
        let dln3 = self.ln3.backward(&dn3, &cache.ln3_c);
        let dr2: Vec<f32> = dout.iter().zip(dln3.iter()).map(|(&a, &b)| a + b).collect();

        // Backprop MHSA residual
        let dn2 = self.mhsa.backward(&dr2, &cache.mhsa_c);
        let dln2 = self.ln2.backward(&dn2, &cache.ln2_c);
        let dr1: Vec<f32> = dr2.iter().zip(dln2.iter()).map(|(&a, &b)| a + b).collect();

        // Backprop Local stroke mixer residual
        let ddw_act = self.pw_proj.backward(&dr1, &cache.pw_c);
        let ddw_pre: Vec<f32> = cache
            .dw_pre_act
            .iter()
            .zip(ddw_act.iter())
            .map(|(&x, &dy)| silu_grad(x, dy))
            .collect();
        let dn1 = self.dw_conv.backward(&ddw_pre, &cache.dw_c);
        let dln1 = self.ln1.backward(&dn1, &cache.ln1_c);

        dr1.iter().zip(dln1.iter()).map(|(&a, &b)| a + b).collect()
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        self.ln1.collect_params(out);
        self.dw_conv.collect_params(out);
        self.pw_proj.collect_params(out);
        self.ln2.collect_params(out);
        self.mhsa.collect_params(out);
        self.ln3.collect_params(out);
        self.ffn1.collect_params(out);
        self.ffn2.collect_params(out);
    }
}

/// GTC (Guided Training of CTC) Auxiliary Position-Query Cross-Attention Head (PP-OCRv3/v4 & SVTRv2).
/// Provides sharp direct character gradients into the shared visual+SVTR features from Epoch 1,
/// breaking CTC's initial blank plateau, and is 100% dropped at inference export (0 runtime cost).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GtcAuxHead {
    pub dim: usize,
    pub max_len: usize,
    pub num_classes: usize,
    pub pos_queries: Param, // (max_len, dim)
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub classifier: Linear,
}

pub struct GtcAuxCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>, // (B, max_len, T)
    pub ctx_pre_act: Vec<f32>,
    pub k_c: LinearCache,
    pub v_c: LinearCache,
    pub cls_c: LinearCache,
    pub b: usize,
    pub t: usize,
}

impl GtcAuxHead {
    pub fn new(dim: usize, max_len: usize, num_classes: usize, rng: &mut impl Rng) -> Self {
        Self {
            dim,
            max_len,
            num_classes,
            pos_queries: Param::xavier_normal(max_len * dim, dim, dim, rng, false),
            k_proj: Linear::new(dim, dim, rng),
            v_proj: Linear::new(dim, dim, rng),
            classifier: Linear::new(dim, num_classes, rng),
        }
    }

    pub fn forward(&self, seq: &[f32], b: usize, t: usize) -> (Vec<f32>, GtcAuxCache) {
        let d = self.dim;
        let l = self.max_len;
        let scale = 1.0 / (d as f32).sqrt();

        let (k, k_c) = self.k_proj.forward(seq);
        let (v, v_c) = self.v_proj.forward(seq);

        let mut attn = vec![0.0f32; b * l * t];
        let mut ctx_pre_act = vec![0.0f32; b * l * d];

        for bi in 0..b {
            let k_b = &k[bi * t * d..(bi + 1) * t * d];
            let v_b = &v[bi * t * d..(bi + 1) * t * d];
            let a_b = &mut attn[bi * l * t..(bi + 1) * l * t];
            let c_b = &mut ctx_pre_act[bi * l * d..(bi + 1) * l * d];

            sgemm_row_major(l, d, t, scale, &self.pos_queries.data, false, k_b, true, 0.0, a_b);
            for row in a_b.chunks_exact_mut(t) {
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for val in row.iter_mut() {
                    *val = (*val - max_v).exp();
                    sum += *val;
                }
                let inv = 1.0 / sum;
                for val in row.iter_mut() {
                    *val *= inv;
                }
            }
            sgemm_row_major(l, t, d, 1.0, a_b, false, v_b, false, 0.0, c_b);
        }

        let ctx_act: Vec<f32> = ctx_pre_act.iter().map(|&x| silu(x)).collect();
        let (logits, cls_c) = self.classifier.forward(&ctx_act);
        (
            logits,
            GtcAuxCache {
                k,
                v,
                attn,
                ctx_pre_act,
                k_c,
                v_c,
                cls_c,
                b,
                t,
            },
        )
    }

    pub fn backward(&mut self, dlogits: &[f32], cache: &GtcAuxCache) -> Vec<f32> {
        self.pos_queries.ensure_grad();
        let d = self.dim;
        let l = self.max_len;
        let (b, t) = (cache.b, cache.t);
        let scale = 1.0 / (d as f32).sqrt();

        let dctx_act = self.classifier.backward(dlogits, &cache.cls_c);
        let dctx: Vec<f32> = cache
            .ctx_pre_act
            .iter()
            .zip(dctx_act.iter())
            .map(|(&x, &dy)| silu_grad(x, dy))
            .collect();

        let mut dk = vec![0.0f32; b * t * d];
        let mut dv = vec![0.0f32; b * t * d];
        let mut dscores = vec![0.0f32; l * t];

        for bi in 0..b {
            let k_b = &cache.k[bi * t * d..(bi + 1) * t * d];
            let v_b = &cache.v[bi * t * d..(bi + 1) * t * d];
            let a_b = &cache.attn[bi * l * t..(bi + 1) * l * t];
            let dc_b = &dctx[bi * l * d..(bi + 1) * l * d];
            let dk_b = &mut dk[bi * t * d..(bi + 1) * t * d];
            let dv_b = &mut dv[bi * t * d..(bi + 1) * t * d];

            // dV = A^T * dCtx
            sgemm_row_major(t, l, d, 1.0, a_b, true, dc_b, false, 0.0, dv_b);
            // dA = dCtx * V^T
            sgemm_row_major(l, d, t, 1.0, dc_b, false, v_b, true, 0.0, &mut dscores);

            for (a_row, ds_row) in a_b.chunks_exact(t).zip(dscores.chunks_exact_mut(t)) {
                let dot: f32 = a_row.iter().zip(ds_row.iter()).map(|(&a, &da)| a * da).sum();
                for (ds, &a) in ds_row.iter_mut().zip(a_row.iter()) {
                    *ds = a * (*ds - dot);
                }
            }

            // dPosQueries += scale * dS * K
            sgemm_row_major(
                l,
                t,
                d,
                scale,
                &dscores,
                false,
                k_b,
                false,
                1.0,
                &mut self.pos_queries.grad,
            );
            // dK = scale * dS^T * PosQueries
            sgemm_row_major(
                t,
                l,
                d,
                scale,
                &dscores,
                true,
                &self.pos_queries.data,
                false,
                0.0,
                dk_b,
            );
        }

        let dseq_k = self.k_proj.backward(&dk, &cache.k_c);
        let dseq_v = self.v_proj.backward(&dv, &cache.v_c);
        dseq_k
            .iter()
            .zip(dseq_v.iter())
            .map(|(&a, &b)| a + b)
            .collect()
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.pos_queries);
        self.k_proj.collect_params(out);
        self.v_proj.collect_params(out);
        self.classifier.collect_params(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_repconv_algebraic_fusion_exactness() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut rep = RepConv2d::new(4, 4, &mut rng);

        // Run a training forward pass to populate non-trivial running_mean/running_var
        // and set distinct gamma/beta values across all 3 branches.
        for i in 0..4 {
            rep.bn3x3.gamma.data[i] = 0.7 + 0.2 * (i as f32);
            rep.bn3x3.beta.data[i] = -0.15 + 0.1 * (i as f32);
            rep.bn1x1.gamma.data[i] = 1.2 - 0.1 * (i as f32);
            rep.bn1x1.beta.data[i] = 0.05 * (i as f32);
            if let Some(ref mut bn_id) = rep.bn_id {
                bn_id.gamma.data[i] = 0.5 + 0.1 * (i as f32);
                bn_id.beta.data[i] = -0.08 + 0.03 * (i as f32);
            }
        }
        let x_train: Vec<f32> = (0..2 * 4 * 6 * 8).map(|i| ((i as f32) * 0.17).sin()).collect();
        let _ = rep.forward(&x_train, 2, 6, 8, true);

        // Eval output from unfused 3-branch RepConv2d
        let x_test: Vec<f32> = (0..1 * 4 * 6 * 8).map(|i| ((i as f32) * 0.31).cos()).collect();
        let (y_unfused, _) = rep.forward(&x_test, 1, 6, 8, false);

        // Eval output from single fused 3x3 Conv + SiLU
        let (fw, fb) = rep.fuse_to_3x3();
        let mut fused_conv = Conv2d::new(4, 4, 3, 3, 1, 1, 1, 1, true, &mut rng);
        fused_conv.weight.data = fw;
        fused_conv.bias.as_mut().unwrap().data = fb;
        let (mut y_fused, _) = fused_conv.forward(&x_test, 1, 6, 8);
        for v in y_fused.iter_mut() {
            *v = silu(*v);
        }

        for (i, (&a, &b)) in y_unfused.iter().zip(y_fused.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "RepConv fusion mismatch at {i}: unfused={a}, fused={b}"
            );
        }
    }

    #[test]
    fn test_svtr_block_finite_difference_grad() {
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let mut blk = SvtrBlock::new(8, 2, 2, &mut rng);
        let (b, t, d) = (2, 5, 8);
        let mut x: Vec<f32> = (0..b * t * d).map(|i| ((i as f32) * 0.23).sin() * 0.5).collect();
        let target_grad: Vec<f32> = (0..b * t * d).map(|i| ((i as f32) * 0.41).cos() * 0.3).collect();

        let (_, cache) = blk.forward(&x, b, t);
        let dx = blk.backward(&target_grad, &cache);

        let eps = 1e-3f32;
        for idx in [0, 7, 19, 43, 79] {
            let orig = x[idx];
            x[idx] = orig + eps;
            let (yp, _) = blk.forward(&x, b, t);
            let lp: f32 = yp.iter().zip(target_grad.iter()).map(|(&a, &b)| a * b).sum();

            x[idx] = orig - eps;
            let (ym, _) = blk.forward(&x, b, t);
            let lm: f32 = ym.iter().zip(target_grad.iter()).map(|(&a, &b)| a * b).sum();
            x[idx] = orig;

            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (dx[idx] - num).abs() < 2e-3,
                "SVTR dx mismatch at {idx}: analytical={}, numerical={num}",
                dx[idx]
            );
        }
    }
}
