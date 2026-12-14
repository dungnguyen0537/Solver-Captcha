use crate::ctc::{decode_greedy_into, decode_prefix_beam_search};
use crate::model::OcrTrainModel;
use crate::nn::{fuse_conv_bn, im2col_single};
use crate::preprocess::{
    load_gray_base64, load_gray_bytes, load_gray_file, preprocess_gray_into, GrayFrame,
    PreprocessConfig,
};
use crate::simd::{add_channel_bias_act, sgemm_row_major, silu, silu_inplace};
use crate::vocab::Vocab;
use rayon::prelude::*;
use std::path::Path;

const MAGIC: &[u8; 4] = b"CI2T";
const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Int8 = 0,
    Fp32 = 1,
}

#[derive(Debug, Clone, Copy)]
pub enum DecodeMode {
    Greedy,
    BeamSearch { beam_width: usize },
}

#[derive(Debug, Clone)]
pub struct Prediction {
    pub text: String,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
enum WeightStorage {
    Int8 { q: Vec<i8>, scales: Vec<f32> },
    Fp32 { w: Vec<f32> },
}

#[derive(Debug, Clone)]
struct FusedMatrix {
    rows: usize, // C_out or D_out
    cols: usize, // K or D_in
    storage: WeightStorage,
    w_gemm: Vec<f32>,
    bias: Vec<f32>,
}

fn unpack_weight_storage(rows: usize, cols: usize, storage: &WeightStorage) -> Vec<f32> {
    match storage {
        WeightStorage::Fp32 { w } => w.clone(),
        WeightStorage::Int8 { q, scales } => {
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let s = scales[r];
                let qr = &q[r * cols..(r + 1) * cols];
                let dr = &mut out[r * cols..(r + 1) * cols];
                for (d, &qi) in dr.iter_mut().zip(qr.iter()) {
                    *d = (qi as f32) * s;
                }
            }
            out
        }
    }
}

impl FusedMatrix {
    fn from_fp32(rows: usize, cols: usize, w: &[f32], bias: &[f32], mode: QuantMode) -> Self {
        assert_eq!(w.len(), rows * cols);
        assert_eq!(bias.len(), rows);
        let storage = match mode {
            QuantMode::Fp32 => WeightStorage::Fp32 { w: w.to_vec() },
            QuantMode::Int8 => {
                let mut q = vec![0i8; rows * cols];
                let mut scales = vec![0.0f32; rows];
                for r in 0..rows {
                    let row = &w[r * cols..(r + 1) * cols];
                    let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let scale = if max_abs > 1e-12 {
                        max_abs / 127.0
                    } else {
                        1.0
                    };
                    scales[r] = scale;
                    let inv = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
                    let dst = &mut q[r * cols..(r + 1) * cols];
                    for (d, &v) in dst.iter_mut().zip(row.iter()) {
                        *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
                WeightStorage::Int8 { q, scales }
            }
        };
        let w_gemm = unpack_weight_storage(rows, cols, &storage);
        Self {
            rows,
            cols,
            storage,
            w_gemm,
            bias: bias.to_vec(),
        }
    }

    #[inline]
    fn conv_forward(&self, spatial_out: usize, col: &[f32], apply_silu: bool, out: &mut [f32]) {
        // w_gemm: (rows, cols), col: (cols, spatial_out) -> out: (rows, spatial_out)
        sgemm_row_major(
            self.rows,
            self.cols,
            spatial_out,
            1.0,
            &self.w_gemm,
            false,
            col,
            false,
            0.0,
            &mut out[..self.rows * spatial_out],
        );
        add_channel_bias_act(
            &mut out[..self.rows * spatial_out],
            self.rows,
            spatial_out,
            &self.bias,
            apply_silu,
        );
    }

    #[inline]
    fn linear_forward(
        &self,
        n_tokens: usize,
        x: &[f32],
        apply_silu: bool,
        residual_add: bool,
        out: &mut [f32],
    ) {
        debug_assert!(!(residual_add && apply_silu));
        let beta = if residual_add { 1.0 } else { 0.0 };
        let out_slice = &mut out[..n_tokens * self.rows];
        sgemm_row_major(
            n_tokens,
            self.cols,
            self.rows,
            1.0,
            x,
            false,
            &self.w_gemm,
            true,
            beta,
            out_slice,
        );
        for t in 0..n_tokens {
            let row = &mut out_slice[t * self.rows..(t + 1) * self.rows];
            for (v, &b) in row.iter_mut().zip(self.bias.iter()) {
                *v += b;
            }
        }
        if apply_silu {
            silu_inplace(out_slice);
        }
    }

    fn param_count(&self) -> usize {
        self.rows * self.cols + self.bias.len()
    }
}

#[derive(Debug, Clone)]
struct FusedSvtrBlock {
    ln1_g: Vec<f32>,
    ln1_b: Vec<f32>,
    dw_w: Vec<f32>, // (D, 5)
    dw_b: Vec<f32>, // (D)
    pw_proj: FusedMatrix,
    ln2_g: Vec<f32>,
    ln2_b: Vec<f32>,
    qkv: FusedMatrix,
    proj: FusedMatrix,
    ln3_g: Vec<f32>,
    ln3_b: Vec<f32>,
    ffn1: FusedMatrix,
    ffn2: FusedMatrix,
}

/// Stripped, fused, cache-resident inference recognizer (0 BatchNorms, 0 GTC auxiliary weights).
#[derive(Debug, Clone)]
pub struct Recognizer {
    pub quant_mode: QuantMode,
    pub preprocess: PreprocessConfig,
    pub vocab: Vocab,
    pub channels: [usize; 5],
    pub num_heads: usize,
    pub mlp_ratio: usize,

    conv1: FusedMatrix,
    conv2: FusedMatrix,
    conv3: FusedMatrix,
    conv4a: FusedMatrix,
    conv4b: FusedMatrix,
    conv5: FusedMatrix,

    pos_embed: Vec<f32>,
    svtr_blocks: Vec<FusedSvtrBlock>,
    final_ln_g: Vec<f32>,
    final_ln_b: Vec<f32>,
    ctc_head: FusedMatrix,
}

/// Pre-allocated scratchpad memory arena guaranteeing **zero heap allocations** inside the inference hot loop.
pub struct ScratchArena {
    work_u8: Vec<u8>,
    input_f32: Vec<f32>,
    feat_a: Vec<f32>,
    feat_b: Vec<f32>,
    col_t: Vec<f32>,
    seq_cur: Vec<f32>,
    seq_norm: Vec<f32>,
    seq_tmp: Vec<f32>,
    qkv_buf: Vec<f32>,
    q_bh: Vec<f32>,
    k_bh: Vec<f32>,
    v_bh: Vec<f32>,
    attn_buf: Vec<f32>,
    ctx_bh: Vec<f32>,
    ffn_buf: Vec<f32>,
    logits_buf: Vec<f32>,
    lp_scratch: Vec<f32>,
    tokens_scratch: Vec<usize>,
}

impl ScratchArena {
    pub fn new(rec: &Recognizer) -> Self {
        let h0 = rec.preprocess.img_h;
        let w0 = rec.preprocess.img_w;
        let ch = rec.channels;
        let t = w0 / 4;
        let d = ch[4];
        let num_classes = rec.vocab.num_classes();

        let max_feat = [
            ch[0] * h0 * w0,
            ch[1] * (h0 / 2) * (w0 / 2),
            ch[2] * (h0 / 4) * (w0 / 4),
            ch[3] * (h0 / 8) * (w0 / 4),
            ch[4] * t,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);

        let max_col_t = [
            (h0 * w0) * 9,
            ((h0 / 2) * (w0 / 2)) * (ch[0] * 9),
            ((h0 / 4) * (w0 / 4)) * (ch[1] * 9),
            ((h0 / 8) * (w0 / 4)) * (ch[2] * 9),
            ((h0 / 8) * (w0 / 4)) * (ch[3] * 9),
            t * (ch[3] * 6),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);

        Self {
            work_u8: Vec::new(),
            input_f32: vec![0.0; h0 * w0],
            feat_a: vec![0.0; max_feat],
            feat_b: vec![0.0; max_feat],
            col_t: vec![0.0; max_col_t],
            seq_cur: vec![0.0; t * d],
            seq_norm: vec![0.0; t * d],
            seq_tmp: vec![0.0; t * d],
            qkv_buf: vec![0.0; t * 3 * d],
            q_bh: vec![0.0; t * d],
            k_bh: vec![0.0; t * d],
            v_bh: vec![0.0; t * d],
            attn_buf: vec![0.0; rec.num_heads * t * t],
            ctx_bh: vec![0.0; t * d],
            ffn_buf: vec![0.0; t * d * rec.mlp_ratio],
            logits_buf: vec![0.0; t * num_classes],
            lp_scratch: vec![0.0; num_classes],
            tokens_scratch: vec![0; t],
        }
    }

    /// Total pre-allocated scratchpad memory in bytes.
    pub fn allocated_bytes(&self) -> usize {
        self.work_u8.capacity()
            + (self.input_f32.capacity()
                + self.feat_a.capacity()
                + self.feat_b.capacity()
                + self.col_t.capacity()
                + self.seq_cur.capacity()
                + self.seq_norm.capacity()
                + self.seq_tmp.capacity()
                + self.qkv_buf.capacity()
                + self.q_bh.capacity()
                + self.k_bh.capacity()
                + self.v_bh.capacity()
                + self.attn_buf.capacity()
                + self.ctx_bh.capacity()
                + self.ffn_buf.capacity()
                + self.logits_buf.capacity()
                + self.lp_scratch.capacity())
                * 4
            + self.tokens_scratch.capacity() * std::mem::size_of::<usize>()
    }
}

#[inline]
fn maxpool_single_into(src: &[f32], c: usize, h: usize, w: usize, kh: usize, kw: usize, dst: &mut [f32]) {
    let h_out = h / kh;
    let w_out = w / kw;
    for ch in 0..c {
        let in_base = ch * h * w;
        let out_base = ch * h_out * w_out;
        for oy in 0..h_out {
            for ox in 0..w_out {
                let mut best = f32::NEG_INFINITY;
                for ky in 0..kh {
                    let row = in_base + (oy * kh + ky) * w;
                    for kx in 0..kw {
                        let v = src[row + ox * kw + kx];
                        if v > best {
                            best = v;
                        }
                    }
                }
                dst[out_base + oy * w_out + ox] = best;
            }
        }
    }
}

#[inline]
fn layernorm_into(src: &[f32], t: usize, d: usize, gamma: &[f32], beta: &[f32], dst: &mut [f32]) {
    let inv_d = 1.0 / (d as f32);
    for ti in 0..t {
        let r_in = &src[ti * d..(ti + 1) * d];
        let r_out = &mut dst[ti * d..(ti + 1) * d];
        let mean: f32 = r_in.iter().sum::<f32>() * inv_d;
        let var: f32 = r_in.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
        let istd = 1.0 / (var + 1e-5).sqrt();
        for i in 0..d {
            r_out[i] = (r_in[i] - mean) * istd * gamma[i] + beta[i];
        }
    }
}

#[inline]
fn dwconv1d_k5_silu_into(src: &[f32], t: usize, d: usize, w: &[f32], bias: &[f32], dst: &mut [f32]) {
    for ti in 0..t {
        let out_row = &mut dst[ti * d..(ti + 1) * d];
        out_row.copy_from_slice(bias);
        for ki in 0..5usize {
            let st = (ti + ki) as isize - 2;
            if st >= 0 && st < t as isize {
                let in_row = &src[(st as usize) * d..(st as usize + 1) * d];
                for ch in 0..d {
                    out_row[ch] += in_row[ch] * w[ch * 5 + ki];
                }
            }
        }
        for v in out_row.iter_mut() {
            *v = silu(*v);
        }
    }
}

impl Recognizer {
    /// Algebraically fuse all `RepConv2d` + `BatchNorm2d` blocks, strip the `GTC` auxiliary head,
    /// and optionally quantize all Conv/Linear matrices to symmetric per-channel INT8.
    pub fn from_trained(model: &OcrTrainModel, mode: QuantMode) -> Self {
        let ch = model.channels;
        let d = ch[4];
        let num_classes = model.vocab.num_classes();

        let (w1, b1) = model.rep1.fuse_to_3x3();
        let (w2, b2) = model.rep2.fuse_to_3x3();
        let (w3, b3) = model.rep3.fuse_to_3x3();
        let (w4a, b4a) = model.rep4a.fuse_to_3x3();
        let (w4b, b4b) = model.rep4b.fuse_to_3x3();
        let (w5, b5) = fuse_conv_bn(&model.conv5, &model.bn5);

        let conv1 = FusedMatrix::from_fp32(ch[0], 9, &w1, &b1, mode);
        let conv2 = FusedMatrix::from_fp32(ch[1], ch[0] * 9, &w2, &b2, mode);
        let conv3 = FusedMatrix::from_fp32(ch[2], ch[1] * 9, &w3, &b3, mode);
        let conv4a = FusedMatrix::from_fp32(ch[3], ch[2] * 9, &w4a, &b4a, mode);
        let conv4b = FusedMatrix::from_fp32(ch[3], ch[3] * 9, &w4b, &b4b, mode);
        let conv5 = FusedMatrix::from_fp32(d, ch[3] * 6, &w5, &b5, mode);

        let svtr_blocks = model
            .svtr_blocks
            .iter()
            .map(|blk| {
                let hidden = d * model.mlp_ratio;
                FusedSvtrBlock {
                    ln1_g: blk.ln1.gamma.data.clone(),
                    ln1_b: blk.ln1.beta.data.clone(),
                    dw_w: blk.dw_conv.weight.data.clone(),
                    dw_b: blk.dw_conv.bias.data.clone(),
                    pw_proj: FusedMatrix::from_fp32(
                        d,
                        d,
                        &blk.pw_proj.weight.data,
                        &blk.pw_proj.bias.data,
                        mode,
                    ),
                    ln2_g: blk.ln2.gamma.data.clone(),
                    ln2_b: blk.ln2.beta.data.clone(),
                    qkv: FusedMatrix::from_fp32(
                        3 * d,
                        d,
                        &blk.mhsa.qkv.weight.data,
                        &blk.mhsa.qkv.bias.data,
                        mode,
                    ),
                    proj: FusedMatrix::from_fp32(
                        d,
                        d,
                        &blk.mhsa.proj.weight.data,
                        &blk.mhsa.proj.bias.data,
                        mode,
                    ),
                    ln3_g: blk.ln3.gamma.data.clone(),
                    ln3_b: blk.ln3.beta.data.clone(),
                    ffn1: FusedMatrix::from_fp32(
                        hidden,
                        d,
                        &blk.ffn1.weight.data,
                        &blk.ffn1.bias.data,
                        mode,
                    ),
                    ffn2: FusedMatrix::from_fp32(
                        d,
                        hidden,
                        &blk.ffn2.weight.data,
                        &blk.ffn2.bias.data,
                        mode,
                    ),
                }
            })
            .collect();

        let ctc_head = FusedMatrix::from_fp32(
            num_classes,
            d,
            &model.ctc_head.weight.data,
            &model.ctc_head.bias.data,
            mode,
        );

        let mut vocab = model.vocab.clone();
        vocab.rebuild_lut();

        Self {
            quant_mode: mode,
            preprocess: model.preprocess,
            vocab,
            channels: ch,
            num_heads: model.num_heads,
            mlp_ratio: model.mlp_ratio,
            conv1,
            conv2,
            conv3,
            conv4a,
            conv4b,
            conv5,
            pos_embed: model.pos_embed.data.clone(),
            svtr_blocks,
            final_ln_g: model.final_norm.gamma.data.clone(),
            final_ln_b: model.final_norm.beta.data.clone(),
            ctc_head,
        }
    }

    pub fn new_arena(&self) -> ScratchArena {
        ScratchArena::new(self)
    }

    pub fn fused_param_count(&self) -> usize {
        let mut total = self.conv1.param_count()
            + self.conv2.param_count()
            + self.conv3.param_count()
            + self.conv4a.param_count()
            + self.conv4b.param_count()
            + self.conv5.param_count()
            + self.pos_embed.len()
            + self.final_ln_g.len()
            + self.final_ln_b.len()
            + self.ctc_head.param_count();
        for b in &self.svtr_blocks {
            total += b.ln1_g.len() * 2
                + b.dw_w.len()
                + b.dw_b.len()
                + b.pw_proj.param_count()
                + b.ln2_g.len() * 2
                + b.qkv.param_count()
                + b.proj.param_count()
                + b.ln3_g.len() * 2
                + b.ffn1.param_count()
                + b.ffn2.param_count();
        }
        total
    }

    /// Execute fused forward pass writing `(T, num_classes)` logits into `arena.logits_buf` with **zero heap allocations**.
    pub fn forward_gray_into(&self, pixels: &[u8], src_w: usize, src_h: usize, arena: &mut ScratchArena) {
        preprocess_gray_into(
            pixels,
            src_w,
            src_h,
            &self.preprocess,
            &mut arena.work_u8,
            &mut arena.input_f32,
        );
        self.forward_preprocessed_into(arena);
    }

    pub fn forward_preprocessed_into(&self, arena: &mut ScratchArena) {
        let h0 = self.preprocess.img_h;
        let w0 = self.preprocess.img_w;
        let ch = self.channels;

        // Stage 1: (1, 32, 128) -> conv1 -> feat_a -> pool(2,2) -> feat_b (C0, 16, 64)
        im2col_single(&arena.input_f32, 1, h0, w0, 3, 3, 1, 1, 1, 1, h0, w0, &mut arena.col_t);
        self.conv1.conv_forward(h0 * w0, &arena.col_t[..h0 * w0 * 9], true, &mut arena.feat_a);
        maxpool_single_into(&arena.feat_a, ch[0], h0, w0, 2, 2, &mut arena.feat_b);
        let (h1, w1) = (h0 / 2, w0 / 2);

        // Stage 2: feat_b (C0, 16, 64) -> conv2 -> feat_a -> pool(2,2) -> feat_b (C1, 8, 32)
        im2col_single(&arena.feat_b, ch[0], h1, w1, 3, 3, 1, 1, 1, 1, h1, w1, &mut arena.col_t);
        self.conv2.conv_forward(
            h1 * w1,
            &arena.col_t[..h1 * w1 * ch[0] * 9],
            true,
            &mut arena.feat_a,
        );
        maxpool_single_into(&arena.feat_a, ch[1], h1, w1, 2, 2, &mut arena.feat_b);
        let (h2, w2) = (h1 / 2, w1 / 2);

        // Stage 3: feat_b (C1, 8, 32) -> conv3 -> feat_a -> pool(2,1) -> feat_b (C2, 4, 32)
        im2col_single(&arena.feat_b, ch[1], h2, w2, 3, 3, 1, 1, 1, 1, h2, w2, &mut arena.col_t);
        self.conv3.conv_forward(
            h2 * w2,
            &arena.col_t[..h2 * w2 * ch[1] * 9],
            true,
            &mut arena.feat_a,
        );
        maxpool_single_into(&arena.feat_a, ch[2], h2, w2, 2, 1, &mut arena.feat_b);
        let (h3, w3) = (h2 / 2, w2);

        // Stage 4a + 4b + pool(2,1) -> feat_a (C3, 2, 32)
        im2col_single(&arena.feat_b, ch[2], h3, w3, 3, 3, 1, 1, 1, 1, h3, w3, &mut arena.col_t);
        self.conv4a.conv_forward(
            h3 * w3,
            &arena.col_t[..h3 * w3 * ch[2] * 9],
            true,
            &mut arena.feat_a,
        );
        im2col_single(&arena.feat_a, ch[3], h3, w3, 3, 3, 1, 1, 1, 1, h3, w3, &mut arena.col_t);
        self.conv4b.conv_forward(
            h3 * w3,
            &arena.col_t[..h3 * w3 * ch[3] * 9],
            true,
            &mut arena.feat_b,
        );
        maxpool_single_into(&arena.feat_b, ch[3], h3, w3, 2, 1, &mut arena.feat_a);
        let (h4, w4) = (h3 / 2, w3); // (2, T)

        // Stage 5: (C3, 2, T) -> conv(2x3, pad=(0,1)) -> feat_b (D, 1, T)
        let t = w4;
        let d = ch[4];
        im2col_single(&arena.feat_a, ch[3], h4, w4, 2, 3, 1, 1, 0, 1, 1, t, &mut arena.col_t);
        self.conv5
            .conv_forward(t, &arena.col_t[..t * ch[3] * 6], true, &mut arena.feat_b);

        // Rearrange (D, T) -> (T, D) + pos_embed into arena.seq_cur
        for ti in 0..t {
            let pe = &self.pos_embed[ti * d..(ti + 1) * d];
            let dst = &mut arena.seq_cur[ti * d..(ti + 1) * d];
            for di in 0..d {
                dst[di] = arena.feat_b[di * t + ti] + pe[di];
            }
        }

        // SVTR-Lite sequence mixer blocks
        let h_heads = self.num_heads;
        let dh = d / h_heads;
        let scale = 1.0 / (dh as f32).sqrt();
        let hidden = d * self.mlp_ratio;

        for blk in &self.svtr_blocks {
            // 1. Local stroke mixer: LN1 -> DWConv1d(k=5)+SiLU -> PW Linear (+ residual into seq_cur)
            layernorm_into(&arena.seq_cur, t, d, &blk.ln1_g, &blk.ln1_b, &mut arena.seq_norm);
            dwconv1d_k5_silu_into(&arena.seq_norm, t, d, &blk.dw_w, &blk.dw_b, &mut arena.seq_tmp);
            blk.pw_proj
                .linear_forward(t, &arena.seq_tmp, false, true, &mut arena.seq_cur);

            // 2. Global MHSA mixer: LN2 -> QKV -> Attention -> Proj (+ residual into seq_cur)
            layernorm_into(&arena.seq_cur, t, d, &blk.ln2_g, &blk.ln2_b, &mut arena.seq_norm);
            blk.qkv
                .linear_forward(t, &arena.seq_norm, false, false, &mut arena.qkv_buf);

            for ti in 0..t {
                let src = &arena.qkv_buf[ti * 3 * d..(ti + 1) * 3 * d];
                for hi in 0..h_heads {
                    let dst_base = (hi * t + ti) * dh;
                    arena.q_bh[dst_base..dst_base + dh]
                        .copy_from_slice(&src[hi * dh..(hi + 1) * dh]);
                    arena.k_bh[dst_base..dst_base + dh]
                        .copy_from_slice(&src[d + hi * dh..d + (hi + 1) * dh]);
                    arena.v_bh[dst_base..dst_base + dh]
                        .copy_from_slice(&src[2 * d + hi * dh..2 * d + (hi + 1) * dh]);
                }
            }

            for hi in 0..h_heads {
                let q_s = &arena.q_bh[hi * t * dh..(hi + 1) * t * dh];
                let k_s = &arena.k_bh[hi * t * dh..(hi + 1) * t * dh];
                let v_s = &arena.v_bh[hi * t * dh..(hi + 1) * t * dh];
                let a_s = &mut arena.attn_buf[hi * t * t..(hi + 1) * t * t];
                let c_s = &mut arena.ctx_bh[hi * t * dh..(hi + 1) * t * dh];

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

            for ti in 0..t {
                let dst = &mut arena.seq_tmp[ti * d..(ti + 1) * d];
                for hi in 0..h_heads {
                    let src_base = (hi * t + ti) * dh;
                    dst[hi * dh..(hi + 1) * dh]
                        .copy_from_slice(&arena.ctx_bh[src_base..src_base + dh]);
                }
            }
            blk.proj
                .linear_forward(t, &arena.seq_tmp, false, true, &mut arena.seq_cur);

            // 3. Channel FFN: LN3 -> FFN1+SiLU -> FFN2 (+ residual into seq_cur)
            layernorm_into(&arena.seq_cur, t, d, &blk.ln3_g, &blk.ln3_b, &mut arena.seq_norm);
            blk.ffn1
                .linear_forward(t, &arena.seq_norm, true, false, &mut arena.ffn_buf[..t * hidden]);
            blk.ffn2
                .linear_forward(t, &arena.ffn_buf[..t * hidden], false, true, &mut arena.seq_cur);
        }

        // Final LayerNorm + CTC Head -> arena.logits_buf
        layernorm_into(
            &arena.seq_cur,
            t,
            d,
            &self.final_ln_g,
            &self.final_ln_b,
            &mut arena.seq_norm,
        );
        self.ctc_head
            .linear_forward(t, &arena.seq_norm, false, false, &mut arena.logits_buf);
    }

    pub fn predict_frame(
        &self,
        frame: &GrayFrame,
        arena: &mut ScratchArena,
        decode: DecodeMode,
        whitelist_mask: Option<&[bool]>,
    ) -> Prediction {
        self.forward_gray_into(&frame.pixels, frame.width, frame.height, arena);
        let t = self.preprocess.img_w / 4;
        let c = self.vocab.num_classes();

        match decode {
            DecodeMode::Greedy => {
                let (len, conf) = decode_greedy_into(
                    &arena.logits_buf[..t * c],
                    t,
                    c,
                    whitelist_mask,
                    &mut arena.lp_scratch,
                    &mut arena.tokens_scratch,
                );
                Prediction {
                    text: self.vocab.decode(&arena.tokens_scratch[..len]),
                    confidence: conf,
                }
            }
            DecodeMode::BeamSearch { beam_width } => {
                let (tokens, conf) = decode_prefix_beam_search(
                    &arena.logits_buf[..t * c],
                    t,
                    c,
                    beam_width,
                    whitelist_mask,
                );
                Prediction {
                    text: self.vocab.decode(&tokens),
                    confidence: conf,
                }
            }
        }
    }

    pub fn predict_file(
        &self,
        path: &Path,
        arena: &mut ScratchArena,
        decode: DecodeMode,
        whitelist_mask: Option<&[bool]>,
    ) -> Result<Prediction, String> {
        let frame = load_gray_file(path)?;
        Ok(self.predict_frame(&frame, arena, decode, whitelist_mask))
    }

    pub fn predict_bytes(
        &self,
        bytes: &[u8],
        arena: &mut ScratchArena,
        decode: DecodeMode,
        whitelist_mask: Option<&[bool]>,
    ) -> Result<Prediction, String> {
        let frame = load_gray_bytes(bytes)?;
        Ok(self.predict_frame(&frame, arena, decode, whitelist_mask))
    }

    pub fn predict_base64(
        &self,
        b64: &str,
        arena: &mut ScratchArena,
        decode: DecodeMode,
        whitelist_mask: Option<&[bool]>,
    ) -> Result<Prediction, String> {
        let frame = load_gray_base64(b64)?;
        Ok(self.predict_frame(&frame, arena, decode, whitelist_mask))
    }

    /// Multi-core lock-free batch inference where each Rayon worker thread allocates ONE `ScratchArena`
    /// and reuses it across all assigned frames.
    pub fn predict_frames_parallel(
        &self,
        frames: &[GrayFrame],
        decode: DecodeMode,
        whitelist_mask: Option<&[bool]>,
    ) -> Vec<Prediction> {
        frames
            .par_iter()
            .map_init(
                || self.new_arena(),
                |arena, frame| self.predict_frame(frame, arena, decode, whitelist_mask),
            )
            .collect()
    }

    // ---- Compact `.ci2t` Binary Serialization ----

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.fused_param_count() + 1024);
        buf.extend_from_slice(MAGIC);
        write_u32(&mut buf, FORMAT_VERSION);
        write_u32(&mut buf, self.quant_mode as u32);
        write_u32(&mut buf, self.preprocess.img_h as u32);
        write_u32(&mut buf, self.preprocess.img_w as u32);
        let flags = (u32::from(self.preprocess.denoise))
            | (u32::from(self.preprocess.auto_contrast) << 1)
            | (u32::from(self.preprocess.invert_dark_bg) << 2)
            | (u32::from(self.preprocess.auto_crop) << 3);
        write_u32(&mut buf, flags);

        for &c in &self.channels {
            write_u32(&mut buf, c as u32);
        }
        write_u32(&mut buf, self.num_heads as u32);
        write_u32(&mut buf, self.mlp_ratio as u32);
        write_u32(&mut buf, self.svtr_blocks.len() as u32);

        let vocab_str: String = self.vocab.chars().iter().collect();
        let vb = vocab_str.as_bytes();
        write_u32(&mut buf, vb.len() as u32);
        buf.extend_from_slice(vb);

        write_matrix(&mut buf, &self.conv1);
        write_matrix(&mut buf, &self.conv2);
        write_matrix(&mut buf, &self.conv3);
        write_matrix(&mut buf, &self.conv4a);
        write_matrix(&mut buf, &self.conv4b);
        write_matrix(&mut buf, &self.conv5);
        write_f32_slice(&mut buf, &self.pos_embed);

        for blk in &self.svtr_blocks {
            write_f32_slice(&mut buf, &blk.ln1_g);
            write_f32_slice(&mut buf, &blk.ln1_b);
            write_f32_slice(&mut buf, &blk.dw_w);
            write_f32_slice(&mut buf, &blk.dw_b);
            write_matrix(&mut buf, &blk.pw_proj);
            write_f32_slice(&mut buf, &blk.ln2_g);
            write_f32_slice(&mut buf, &blk.ln2_b);
            write_matrix(&mut buf, &blk.qkv);
            write_matrix(&mut buf, &blk.proj);
            write_f32_slice(&mut buf, &blk.ln3_g);
            write_f32_slice(&mut buf, &blk.ln3_b);
            write_matrix(&mut buf, &blk.ffn1);
            write_matrix(&mut buf, &blk.ffn2);
        }

        write_f32_slice(&mut buf, &self.final_ln_g);
        write_f32_slice(&mut buf, &self.final_ln_b);
        write_matrix(&mut buf, &self.ctc_head);
        buf
    }

    pub fn save(&self, path: &Path) -> Result<usize, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let bytes = self.to_bytes();
        let len = bytes.len();
        std::fs::write(path, bytes).map_err(|e| format!("failed saving {}: {e}", path.display()))?;
        Ok(len)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut cur = 0usize;
        if data.len() < 8 || &data[..4] != MAGIC {
            return Err("invalid .ci2t magic header".to_string());
        }
        cur += 4;
        let ver = read_u32(data, &mut cur)?;
        if ver != FORMAT_VERSION {
            return Err(format!("unsupported .ci2t version {ver}"));
        }
        let qm = match read_u32(data, &mut cur)? {
            0 => QuantMode::Int8,
            1 => QuantMode::Fp32,
            other => return Err(format!("invalid quant mode {other}")),
        };
        let img_h = read_u32(data, &mut cur)? as usize;
        let img_w = read_u32(data, &mut cur)? as usize;
        let flags = read_u32(data, &mut cur)?;
        let preprocess = PreprocessConfig {
            img_h,
            img_w,
            denoise: (flags & 1) != 0,
            auto_contrast: (flags & 2) != 0,
            invert_dark_bg: (flags & 4) != 0,
            auto_crop: (flags & 8) != 0,
        };

        let mut channels = [0usize; 5];
        for c in &mut channels {
            *c = read_u32(data, &mut cur)? as usize;
        }
        let num_heads = read_u32(data, &mut cur)? as usize;
        let mlp_ratio = read_u32(data, &mut cur)? as usize;
        let num_blocks = read_u32(data, &mut cur)? as usize;

        let vb_len = read_u32(data, &mut cur)? as usize;
        if cur + vb_len > data.len() {
            return Err("truncated vocab table".to_string());
        }
        let vocab_str =
            std::str::from_utf8(&data[cur..cur + vb_len]).map_err(|e| e.to_string())?;
        cur += vb_len;
        let vocab = Vocab::from_charset(vocab_str);

        let conv1 = read_matrix(data, &mut cur, qm)?;
        let conv2 = read_matrix(data, &mut cur, qm)?;
        let conv3 = read_matrix(data, &mut cur, qm)?;
        let conv4a = read_matrix(data, &mut cur, qm)?;
        let conv4b = read_matrix(data, &mut cur, qm)?;
        let conv5 = read_matrix(data, &mut cur, qm)?;
        let pos_embed = read_f32_slice(data, &mut cur)?;

        let mut svtr_blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            svtr_blocks.push(FusedSvtrBlock {
                ln1_g: read_f32_slice(data, &mut cur)?,
                ln1_b: read_f32_slice(data, &mut cur)?,
                dw_w: read_f32_slice(data, &mut cur)?,
                dw_b: read_f32_slice(data, &mut cur)?,
                pw_proj: read_matrix(data, &mut cur, qm)?,
                ln2_g: read_f32_slice(data, &mut cur)?,
                ln2_b: read_f32_slice(data, &mut cur)?,
                qkv: read_matrix(data, &mut cur, qm)?,
                proj: read_matrix(data, &mut cur, qm)?,
                ln3_g: read_f32_slice(data, &mut cur)?,
                ln3_b: read_f32_slice(data, &mut cur)?,
                ffn1: read_matrix(data, &mut cur, qm)?,
                ffn2: read_matrix(data, &mut cur, qm)?,
            });
        }

        let final_ln_g = read_f32_slice(data, &mut cur)?;
        let final_ln_b = read_f32_slice(data, &mut cur)?;
        let ctc_head = read_matrix(data, &mut cur, qm)?;

        Ok(Self {
            quant_mode: qm,
            preprocess,
            vocab,
            channels,
            num_heads,
            mlp_ratio,
            conv1,
            conv2,
            conv3,
            conv4a,
            conv4b,
            conv5,
            pos_embed,
            svtr_blocks,
            final_ln_g,
            final_ln_b,
            ctc_head,
        })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(data: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > data.len() {
        return Err("unexpected EOF reading u32".to_string());
    }
    let v = u32::from_le_bytes(data[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn write_f32_slice(buf: &mut Vec<u8>, s: &[f32]) {
    write_u32(buf, s.len() as u32);
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_f32_slice(data: &[u8], cur: &mut usize) -> Result<Vec<f32>, String> {
    let len = read_u32(data, cur)? as usize;
    let bytes = len
        .checked_mul(4)
        .ok_or_else(|| "f32 slice length overflow".to_string())?;
    if *cur + bytes > data.len() {
        return Err("unexpected EOF reading f32 slice".to_string());
    }
    let mut out = Vec::with_capacity(len);
    for chunk in data[*cur..*cur + bytes].chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    *cur += bytes;
    Ok(out)
}

fn write_matrix(buf: &mut Vec<u8>, m: &FusedMatrix) {
    write_u32(buf, m.rows as u32);
    write_u32(buf, m.cols as u32);
    match &m.storage {
        WeightStorage::Int8 { q, scales } => {
            for &b in q {
                buf.push(b as u8);
            }
            write_f32_slice(buf, scales);
        }
        WeightStorage::Fp32 { w } => {
            write_f32_slice(buf, w);
        }
    }
    write_f32_slice(buf, &m.bias);
}

fn read_matrix(data: &[u8], cur: &mut usize, qm: QuantMode) -> Result<FusedMatrix, String> {
    let rows = read_u32(data, cur)? as usize;
    let cols = read_u32(data, cur)? as usize;
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| "matrix size overflow".to_string())?;
    let storage = match qm {
        QuantMode::Int8 => {
            if *cur + n > data.len() {
                return Err("unexpected EOF reading int8 weights".to_string());
            }
            let q: Vec<i8> = data[*cur..*cur + n].iter().map(|&b| b as i8).collect();
            *cur += n;
            let scales = read_f32_slice(data, cur)?;
            if scales.len() != rows {
                return Err("mismatched int8 scale count".to_string());
            }
            WeightStorage::Int8 { q, scales }
        }
        QuantMode::Fp32 => {
            let w = read_f32_slice(data, cur)?;
            if w.len() != n {
                return Err("mismatched fp32 weight count".to_string());
            }
            WeightStorage::Fp32 { w }
        }
    };
    let bias = read_f32_slice(data, cur)?;
    if bias.len() != rows {
        return Err("mismatched bias count".to_string());
    }
    let w_gemm = unpack_weight_storage(rows, cols, &storage);
    Ok(FusedMatrix {
        rows,
        cols,
        storage,
        w_gemm,
        bias,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ArchPreset;

    #[test]
    fn test_fused_fp32_and_int8_ci2t_roundtrip_parity() {
        let pre = PreprocessConfig::default(); // 32 x 128
        let vocab = Vocab::digits10();
        let mut train_model = OcrTrainModel::new(ArchPreset::Nano, pre, vocab, 5, 99);

        // Run a dummy training pass so BatchNorm running statistics diverge from identity
        let x_batch: Vec<f32> = (0..2 * 32 * 128)
            .map(|i| ((i as f32) * 0.071).sin())
            .collect();
        let _ = train_model.forward(&x_batch, 2, true, true);

        // Eval logits from unfused training graph
        let x_single = &x_batch[..32 * 128];
        let (unfused_logits, _, _) = train_model.forward(x_single, 1, false, false);

        // Export + reload FP32 fused .ci2t
        let rec_fp32 =
            Recognizer::from_bytes(&Recognizer::from_trained(&train_model, QuantMode::Fp32).to_bytes())
                .unwrap();
        let mut arena_fp32 = rec_fp32.new_arena();
        arena_fp32.input_f32.copy_from_slice(x_single);
        rec_fp32.forward_preprocessed_into(&mut arena_fp32);

        for (i, (&a, &b)) in unfused_logits
            .iter()
            .zip(arena_fp32.logits_buf.iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-4,
                "FP32 fused mismatch at {i}: unfused={a}, fused={b}"
            );
        }

        // Export + reload INT8 fused .ci2t (~4x smaller!)
        let int8_bytes = Recognizer::from_trained(&train_model, QuantMode::Int8).to_bytes();
        let fp32_bytes = rec_fp32.to_bytes();
        assert!(
            int8_bytes.len() * 3 < fp32_bytes.len(),
            "INT8 size={} should be < 1/3 of FP32 size={}",
            int8_bytes.len(),
            fp32_bytes.len()
        );

        let rec_int8 = Recognizer::from_bytes(&int8_bytes).unwrap();
        let mut arena_int8 = rec_int8.new_arena();
        arena_int8.input_f32.copy_from_slice(x_single);
        rec_int8.forward_preprocessed_into(&mut arena_int8);

        let max_q_err = unfused_logits
            .iter()
            .zip(arena_int8.logits_buf.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_q_err: f32 = unfused_logits
            .iter()
            .zip(arena_int8.logits_buf.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f32>()
            / (unfused_logits.len() as f32);
        assert!(
            mean_q_err < 0.05 && max_q_err < 0.20,
            "INT8 quantization logit error too large: mean={mean_q_err}, max={max_q_err}"
        );
    }
}
