use crate::ctc::{focal_ctc_batch, gtc_aux_loss_batch};
use crate::data::{collate_batch, Sample};
use crate::infer::{DecodeMode, QuantMode, Recognizer};
use crate::model::OcrTrainModel;
use crate::nn::AdamW;
use crate::preprocess::GrayFrame;
use crate::vocab::edit_distance;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub focal_gamma: f32,
    pub gtc_weight: f32,
    pub label_smoothing: f32,
    pub augment: bool,
    pub quant_export: QuantMode,
    pub out_model_path: PathBuf,
    pub save_ckpt_path: Option<PathBuf>,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct EvalMetrics {
    pub seq_acc: f32,
    pub char_acc: f32,
    pub exact_matches: usize,
    pub total_samples: usize,
    pub sample_preds: Vec<(String, String, f32)>,
}

/// Evaluate a fused `Recognizer` across `samples` in parallel across all CPU cores.
pub fn evaluate_recognizer(
    rec: &Recognizer,
    samples: &[Sample],
    decode: DecodeMode,
    whitelist_mask: Option<&[bool]>,
) -> EvalMetrics {
    let frames: Vec<GrayFrame> = samples.iter().map(|s| s.frame.clone()).collect();
    let preds = rec.predict_frames_parallel(&frames, decode, whitelist_mask);

    let mut exact = 0usize;
    let mut total_edit = 0usize;
    let mut total_chars = 0usize;
    let mut preview = Vec::with_capacity(8);

    for (i, (sample, pred)) in samples.iter().zip(preds.into_iter()).enumerate() {
        if pred.text == sample.label {
            exact += 1;
        }
        total_edit += edit_distance(&pred.text, &sample.label);
        total_chars += sample.label.chars().count();
        if i < 6 {
            preview.push((sample.label.clone(), pred.text, pred.confidence));
        }
    }

    let n = samples.len().max(1);
    let seq_acc = (exact as f32) / (n as f32);
    let char_acc = if total_chars > 0 {
        (1.0 - (total_edit as f32) / (total_chars as f32)).max(0.0)
    } else {
        0.0
    };

    EvalMetrics {
        seq_acc,
        char_acc,
        exact_matches: exact,
        total_samples: samples.len(),
        sample_preds: preview,
    }
}

#[inline]
fn cosine_warmup_lr(step: usize, total_steps: usize, warmup_steps: usize, lr_max: f32) -> f32 {
    let lr_min = lr_max * 0.02;
    if step < warmup_steps && warmup_steps > 0 {
        lr_max * ((step + 1) as f32 / (warmup_steps as f32))
    } else if total_steps <= warmup_steps {
        lr_max
    } else {
        let progress =
            ((step - warmup_steps) as f32) / ((total_steps - warmup_steps).max(1) as f32);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress.clamp(0.0, 1.0)).cos());
        lr_min + (lr_max - lr_min) * cosine
    }
}

pub fn train_model(
    model: &mut OcrTrainModel,
    train_samples: &[Sample],
    val_samples: &[Sample],
    cfg: &TrainConfig,
) -> Result<EvalMetrics, String> {
    let use_gtc = cfg.gtc_weight > 0.0;
    let train_params_n = model.total_trainable_params(use_gtc);
    let fused_probe = Recognizer::from_trained(model, cfg.quant_export);
    let arena_probe = fused_probe.new_arena();

    println!(
        "[train] arch={:?} | vocab={} (+1 blank = {}) | train={} | val={}",
        model.preset,
        model.vocab.len(),
        model.vocab.num_classes(),
        train_samples.len(),
        val_samples.len(),
    );
    println!(
        "[train] trainable_params={} (incl. RepConv 3-branch + GTC) -> fused_inference_params={} | est_model_size={:.1} KB | arena_ram={:.1} KB",
        train_params_n,
        fused_probe.fused_param_count(),
        fused_probe.to_bytes().len() as f32 / 1024.0,
        arena_probe.allocated_bytes() as f32 / 1024.0,
    );

    let bs = cfg.batch_size.max(1).min(train_samples.len());
    let steps_per_epoch = train_samples.len().div_ceil(bs);
    let total_steps = cfg.epochs * steps_per_epoch;
    let warmup_steps = (total_steps / 12).clamp(1, steps_per_epoch * 3);

    let mut opt = AdamW::new(cfg.weight_decay, cfg.max_grad_norm);
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let mut indices: Vec<usize> = (0..train_samples.len()).collect();

    let mut best_metrics = EvalMetrics {
        seq_acc: -1.0,
        char_acc: 0.0,
        exact_matches: 0,
        total_samples: val_samples.len(),
        sample_preds: Vec::new(),
    };
    let mut global_step = 0usize;

    for epoch in 1..=cfg.epochs {
        let t0 = Instant::now();
        indices.shuffle(&mut rng);

        // Ramp Focal-CTC gamma smoothly after warmup so initial blank alignment stabilizes cleanly
        let eff_gamma = if global_step < warmup_steps {
            0.0
        } else {
            cfg.focal_gamma
        };

        let mut sum_ctc_loss = 0.0f32;
        let mut sum_gtc_loss = 0.0f32;
        let mut batch_count = 0usize;
        let mut last_lr = cfg.lr;

        for (b_idx, chunk) in indices.chunks(bs).enumerate() {
            let batch_refs: Vec<&Sample> = chunk.iter().map(|&i| &train_samples[i]).collect();
            let b_len = batch_refs.len();
            let batch_seed = cfg
                .seed
                .wrapping_add((epoch as u64) * 100_003 + (b_idx as u64) * 97);
            let (bx, targets) =
                collate_batch(&batch_refs, &model.preprocess, cfg.augment, batch_seed);

            {
                let mut params = model.collect_params(use_gtc);
                AdamW::zero_grad(&mut params);
            }

            let (ctc_logits, gtc_logits, cache) = model.forward(&bx, b_len, true, use_gtc);
            let t_steps = model.t_steps();
            let num_classes = model.vocab.num_classes();

            let (ctc_loss, d_ctc) = focal_ctc_batch(
                &ctc_logits,
                b_len,
                t_steps,
                num_classes,
                &targets,
                eff_gamma,
            );
            sum_ctc_loss += ctc_loss;

            let d_gtc_scaled = if let Some(ref gl) = gtc_logits {
                let (g_loss, mut d_g) = gtc_aux_loss_batch(
                    gl,
                    b_len,
                    model.gtc_max_len,
                    num_classes,
                    &targets,
                    cfg.label_smoothing,
                );
                sum_gtc_loss += g_loss;
                for v in d_g.iter_mut() {
                    *v *= cfg.gtc_weight;
                }
                Some(d_g)
            } else {
                None
            };

            model.backward(&d_ctc, d_gtc_scaled.as_deref(), &cache);

            last_lr = cosine_warmup_lr(global_step, total_steps, warmup_steps, cfg.lr);
            {
                let mut params = model.collect_params(use_gtc);
                let _ = opt.step(&mut params, last_lr);
            }

            global_step += 1;
            batch_count += 1;
        }

        let avg_ctc = sum_ctc_loss / (batch_count.max(1) as f32);
        let avg_gtc = sum_gtc_loss / (batch_count.max(1) as f32);

        // Evaluate via the actual fused & quantized Recognizer so reported val_acc reflects true deployment accuracy!
        let rec = Recognizer::from_trained(model, cfg.quant_export);
        let val_m = evaluate_recognizer(&rec, val_samples, DecodeMode::Greedy, None);
        let dt = t0.elapsed().as_secs_f32();

        let improved = val_m.seq_acc > best_metrics.seq_acc
            || ((val_m.seq_acc - best_metrics.seq_acc).abs() < 1e-6
                && val_m.char_acc >= best_metrics.char_acc);

        let tag = if improved { " *BEST*" } else { "" };
        println!(
            "Epoch {:02}/{:02} | lr={:.5} | ctc={:.4} gtc={:.4} | val_seq_acc={:.2}% ({}/{}) | val_char_acc={:.2}% | {:.2}s{}",
            epoch,
            cfg.epochs,
            last_lr,
            avg_ctc,
            avg_gtc,
            val_m.seq_acc * 100.0,
            val_m.exact_matches,
            val_m.total_samples,
            val_m.char_acc * 100.0,
            dt,
            tag
        );

        if improved {
            best_metrics = val_m;
            rec.save(&cfg.out_model_path)?;
            if let Some(ref ckpt_p) = cfg.save_ckpt_path {
                model.save_checkpoint(ckpt_p)?;
            }
        }
    }

    println!(
        "[done] Best val_seq_acc={:.2}% ({}/{}) | val_char_acc={:.2}% | saved fused model -> {}",
        best_metrics.seq_acc * 100.0,
        best_metrics.exact_matches,
        best_metrics.total_samples,
        best_metrics.char_acc * 100.0,
        cfg.out_model_path.display()
    );
    for (gt, pred, conf) in &best_metrics.sample_preds {
        println!("   sample: true='{gt}' | pred='{pred}' (conf={conf:.3})");
    }

    Ok(best_metrics)
}

pub fn export_checkpoint_to_ci2t(
    ckpt_path: &Path,
    out_path: &Path,
    mode: QuantMode,
) -> Result<usize, String> {
    let model = OcrTrainModel::load_checkpoint(ckpt_path)?;
    let rec = Recognizer::from_trained(&model, mode);
    rec.save(out_path)
}
