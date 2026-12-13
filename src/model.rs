use crate::nn::{
    BatchNorm2d, BatchNorm2dCache, Conv2d, Conv2dCache, GtcAuxCache, GtcAuxHead, LayerNorm,
    LayerNormCache, Linear, LinearCache, MaxPool2d, MaxPool2dCache, Param, RepConv2d,
    RepConv2dCache, SvtrBlock, SvtrBlockCache,
};
use crate::preprocess::PreprocessConfig;
use crate::simd::{silu, silu_grad};
use crate::vocab::Vocab;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ArchPreset {
    Nano,
    Lite,
    Base,
}

impl ArchPreset {
    pub fn from_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "nano" => Ok(Self::Nano),
            "lite" => Ok(Self::Lite),
            "base" => Ok(Self::Base),
            other => Err(format!("unknown preset '{other}', expected nano | lite | base")),
        }
    }

    pub fn spec(self) -> ([usize; 5], usize, usize, usize) {
        match self {
            // (stage_channels[0..5], num_heads, num_svtr_blocks, mlp_ratio)
            Self::Nano => ([16, 24, 48, 64, 96], 4, 1, 2),
            Self::Lite => ([20, 36, 64, 96, 128], 4, 1, 2),
            Self::Base => ([24, 48, 80, 112, 160], 4, 2, 2),
        }
    }
}

/// Complete trainable OCR architecture:
/// 5-stage Asymmetric-Stride `RepConv2d` Backbone + `SVTR-Lite` Neck + `CTC` Head + `GTC` Auxiliary Head.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrTrainModel {
    pub preset: ArchPreset,
    pub channels: [usize; 5],
    pub num_heads: usize,
    pub mlp_ratio: usize,
    pub preprocess: PreprocessConfig,
    pub vocab: Vocab,
    pub gtc_max_len: usize,

    pub rep1: RepConv2d,
    pub pool1: MaxPool2d,
    pub rep2: RepConv2d,
    pub pool2: MaxPool2d,
    pub rep3: RepConv2d,
    pub pool3: MaxPool2d,
    pub rep4a: RepConv2d,
    pub rep4b: RepConv2d,
    pub pool4: MaxPool2d,
    pub conv5: Conv2d,
    pub bn5: BatchNorm2d,

    pub pos_embed: Param, // (T, D)
    pub svtr_blocks: Vec<SvtrBlock>,
    pub final_norm: LayerNorm,
    pub ctc_head: Linear,
    pub gtc_head: GtcAuxHead,
}

pub struct OcrForwardCache {
    pub b: usize,
    pub t_steps: usize,
    pub c1: RepConv2dCache,
    pub p1: MaxPool2dCache,
    pub c2: RepConv2dCache,
    pub p2: MaxPool2dCache,
    pub c3: RepConv2dCache,
    pub p3: MaxPool2dCache,
    pub c4a: RepConv2dCache,
    pub c4b: RepConv2dCache,
    pub p4: MaxPool2dCache,
    pub c5: Conv2dCache,
    pub b5: BatchNorm2dCache,
    pub stage5_pre_act: Vec<f32>,
    pub svtr_caches: Vec<SvtrBlockCache>,
    pub fn_cache: LayerNormCache,
    pub ctc_cache: LinearCache,
    pub gtc_cache: Option<GtcAuxCache>,
}

impl OcrTrainModel {
    pub fn new(
        preset: ArchPreset,
        preprocess: PreprocessConfig,
        mut vocab: Vocab,
        gtc_max_len: usize,
        seed: u64,
    ) -> Self {
        assert_eq!(
            preprocess.img_h, 32,
            "RepSVTR backbone expects canonical height img_h = 32"
        );
        assert_eq!(
            preprocess.img_w % 4,
            0,
            "img_w must be divisible by 4"
        );
        vocab.rebuild_lut();

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let (ch, num_heads, num_blocks, mlp_ratio) = preset.spec();
        let t_steps = preprocess.img_w / 4;
        let d = ch[4];
        let num_classes = vocab.num_classes();

        let rep1 = RepConv2d::new(1, ch[0], &mut rng);
        let pool1 = MaxPool2d::new(2, 2);
        let rep2 = RepConv2d::new(ch[0], ch[1], &mut rng);
        let pool2 = MaxPool2d::new(2, 2);
        let rep3 = RepConv2d::new(ch[1], ch[2], &mut rng);
        let pool3 = MaxPool2d::new(2, 1); // Asymmetric vertical pool: 8 -> 4, width stays W/4
        let rep4a = RepConv2d::new(ch[2], ch[3], &mut rng);
        let rep4b = RepConv2d::new(ch[3], ch[3], &mut rng);
        let pool4 = MaxPool2d::new(2, 1); // Asymmetric vertical pool: 4 -> 2, width stays W/4

        // Stage 5 collapses remaining height 2 -> 1 with (2, 3) kernel, pad (0, 1)
        let conv5 = Conv2d::new(ch[3], d, 2, 3, 1, 1, 0, 1, false, &mut rng);
        let bn5 = BatchNorm2d::new(d);

        let mut pos_embed = Param::zeros(t_steps * d, false);
        for v in pos_embed.data.iter_mut() {
            *v = rng.gen_range(-0.02f32..=0.02);
        }

        let svtr_blocks = (0..num_blocks)
            .map(|_| SvtrBlock::new(d, num_heads, mlp_ratio, &mut rng))
            .collect();
        let final_norm = LayerNorm::new(d);
        let ctc_head = Linear::new(d, num_classes, &mut rng);
        let gtc_head = GtcAuxHead::new(d, gtc_max_len.max(1), num_classes, &mut rng);

        Self {
            preset,
            channels: ch,
            num_heads,
            mlp_ratio,
            preprocess,
            vocab,
            gtc_max_len: gtc_max_len.max(1),
            rep1,
            pool1,
            rep2,
            pool2,
            rep3,
            pool3,
            rep4a,
            rep4b,
            pool4,
            conv5,
            bn5,
            pos_embed,
            svtr_blocks,
            final_norm,
            ctc_head,
            gtc_head,
        }
    }

    #[inline]
    pub fn t_steps(&self) -> usize {
        self.preprocess.img_w / 4
    }

    /// Forward pass returning `(ctc_logits: (B, T, C), gtc_logits: Option<(B, L_max, C)>, cache)`.
    pub fn forward(
        &mut self,
        x: &[f32],
        b: usize,
        train: bool,
        compute_gtc: bool,
    ) -> (Vec<f32>, Option<Vec<f32>>, OcrForwardCache) {
        let h0 = self.preprocess.img_h;
        let w0 = self.preprocess.img_w;
        debug_assert_eq!(x.len(), b * h0 * w0);

        let (x, c1) = self.rep1.forward(x, b, h0, w0, train);
        let (x, p1) = self.pool1.forward(&x, b, self.channels[0], h0, w0);
        let (h1, w1) = (h0 / 2, w0 / 2);

        let (x, c2) = self.rep2.forward(&x, b, h1, w1, train);
        let (x, p2) = self.pool2.forward(&x, b, self.channels[1], h1, w1);
        let (h2, w2) = (h1 / 2, w1 / 2);

        let (x, c3) = self.rep3.forward(&x, b, h2, w2, train);
        let (x, p3) = self.pool3.forward(&x, b, self.channels[2], h2, w2);
        let (h3, w3) = (h2 / 2, w2);

        let (x, c4a) = self.rep4a.forward(&x, b, h3, w3, train);
        let (x, c4b) = self.rep4b.forward(&x, b, h3, w3, train);
        let (x, p4) = self.pool4.forward(&x, b, self.channels[3], h3, w3);
        let (h4, w4) = (h3 / 2, w3); // (2, T)

        let (x5, c5) = self.conv5.forward(&x, b, h4, w4);
        let t_steps = w4;
        let d = self.channels[4];
        let (stage5_pre_act, b5) = self.bn5.forward(&x5, b, t_steps, train);
        let feat5: Vec<f32> = stage5_pre_act.iter().map(|&v| silu(v)).collect();

        // Feature Rearrangement: (B, D, T) -> (B, T, D) + 1D Positional Embedding
        let mut seq = vec![0.0f32; b * t_steps * d];
        for bi in 0..b {
            let f_base = bi * d * t_steps;
            let s_base = bi * t_steps * d;
            for ti in 0..t_steps {
                let pe_row = &self.pos_embed.data[ti * d..(ti + 1) * d];
                let dst = &mut seq[s_base + ti * d..s_base + (ti + 1) * d];
                for di in 0..d {
                    dst[di] = feat5[f_base + di * t_steps + ti] + pe_row[di];
                }
            }
        }

        let mut svtr_caches = Vec::with_capacity(self.svtr_blocks.len());
        for blk in &self.svtr_blocks {
            let (next_seq, sc) = blk.forward(&seq, b, t_steps);
            seq = next_seq;
            svtr_caches.push(sc);
        }

        let (normed_seq, fn_cache) = self.final_norm.forward(&seq);
        let (ctc_logits, ctc_cache) = self.ctc_head.forward(&normed_seq);

        let (gtc_logits, gtc_cache) = if compute_gtc {
            let (gl, gc) = self.gtc_head.forward(&normed_seq, b, t_steps);
            (Some(gl), Some(gc))
        } else {
            (None, None)
        };

        (
            ctc_logits,
            gtc_logits,
            OcrForwardCache {
                b,
                t_steps,
                c1,
                p1,
                c2,
                p2,
                c3,
                p3,
                c4a,
                c4b,
                p4,
                c5,
                b5,
                stage5_pre_act,
                svtr_caches,
                fn_cache,
                ctc_cache,
                gtc_cache,
            },
        )
    }

    pub fn backward(
        &mut self,
        d_ctc_logits: &[f32],
        d_gtc_logits: Option<&[f32]>,
        cache: &OcrForwardCache,
    ) {
        self.pos_embed.ensure_grad();
        let mut d_normed = self.ctc_head.backward(d_ctc_logits, &cache.ctc_cache);

        if let (Some(d_gtc), Some(ref gc)) = (d_gtc_logits, &cache.gtc_cache) {
            let d_gtc_seq = self.gtc_head.backward(d_gtc, gc);
            for (a, &b) in d_normed.iter_mut().zip(d_gtc_seq.iter()) {
                *a += b;
            }
        }

        let mut d_seq = self.final_norm.backward(&d_normed, &cache.fn_cache);
        for (blk, sc) in self.svtr_blocks.iter_mut().zip(cache.svtr_caches.iter()).rev() {
            d_seq = blk.backward(&d_seq, sc);
        }

        let b = cache.b;
        let t_steps = cache.t_steps;
        let d = self.channels[4];
        let mut d_feat5 = vec![0.0f32; b * d * t_steps];

        for bi in 0..b {
            let f_base = bi * d * t_steps;
            let s_base = bi * t_steps * d;
            for ti in 0..t_steps {
                let pe_grad = &mut self.pos_embed.grad[ti * d..(ti + 1) * d];
                let src = &d_seq[s_base + ti * d..s_base + (ti + 1) * d];
                for di in 0..d {
                    pe_grad[di] += src[di];
                    d_feat5[f_base + di * t_steps + ti] = src[di];
                }
            }
        }

        let d_pre5: Vec<f32> = cache
            .stage5_pre_act
            .iter()
            .zip(d_feat5.iter())
            .map(|(&x, &dy)| silu_grad(x, dy))
            .collect();
        let d_bn5 = self.bn5.backward(&d_pre5, &cache.b5);
        let d_p4 = self.conv5.backward(&d_bn5, &cache.c5);

        let d_r4b = self.pool4.backward(&d_p4, &cache.p4);
        let d_r4a = self.rep4b.backward(&d_r4b, &cache.c4b);
        let d_p3 = self.rep4a.backward(&d_r4a, &cache.c4a);

        let d_r3 = self.pool3.backward(&d_p3, &cache.p3);
        let d_p2 = self.rep3.backward(&d_r3, &cache.c3);

        let d_r2 = self.pool2.backward(&d_p2, &cache.p2);
        let d_p1 = self.rep2.backward(&d_r2, &cache.c2);

        let d_r1 = self.pool1.backward(&d_p1, &cache.p1);
        let _ = self.rep1.backward(&d_r1, &cache.c1);
    }

    pub fn collect_params<'a>(&'a mut self, include_gtc: bool) -> Vec<&'a mut Param> {
        let mut out = Vec::new();
        self.rep1.collect_params(&mut out);
        self.rep2.collect_params(&mut out);
        self.rep3.collect_params(&mut out);
        self.rep4a.collect_params(&mut out);
        self.rep4b.collect_params(&mut out);
        self.conv5.collect_params(&mut out);
        self.bn5.collect_params(&mut out);
        out.push(&mut self.pos_embed);
        for blk in &mut self.svtr_blocks {
            blk.collect_params(&mut out);
        }
        self.final_norm.collect_params(&mut out);
        self.ctc_head.collect_params(&mut out);
        if include_gtc {
            self.gtc_head.collect_params(&mut out);
        }
        out
    }

    pub fn total_trainable_params(&mut self, include_gtc: bool) -> usize {
        self.collect_params(include_gtc)
            .iter()
            .map(|p| p.data.len())
            .sum()
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let bytes = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        std::fs::write(path, bytes).map_err(|e| format!("failed writing {}: {e}", path.display()))
    }

    pub fn load_checkpoint(path: &Path) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        let mut model: Self = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        model.vocab.rebuild_lut();
        Ok(model)
    }
}
