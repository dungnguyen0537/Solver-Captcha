use crate::preprocess::{
    estimate_border_bg, load_gray_file, preprocess_gray_into, GrayFrame, PreprocessConfig,
};
use crate::vocab::Vocab;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Sample {
    pub path: PathBuf,
    pub label: String,
    pub tokens: Vec<usize>,
    pub frame: GrayFrame,
}

/// Extract ground-truth label from `<label>.png` (`captcha_images_v2`) or `<label>.<id>.png` (`pycaptcha`).
/// Optionally strips trailing `'_'` padding characters used in fixed-slot legacy datasets.
pub fn parse_label_from_filename(path: &Path, strip_trailing_underscore: bool) -> Option<String> {
    let fname = path.file_name()?.to_str()?;
    let raw = fname.split('.').next()?;
    let label = if strip_trailing_underscore {
        raw.trim_end_matches('_')
    } else {
        raw
    };
    if label.is_empty() {
        None
    } else {
        Some(label.to_string())
    }
}

pub fn scan_image_files(dir: &Path) -> Result<Vec<(PathBuf, String)>, String> {
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("cannot read dir {}: {e}", dir.display()))?;
    let mut list = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
            if let Some(lbl) = parse_label_from_filename(&p, true) {
                list.push((p, lbl));
            }
        }
    }
    list.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(list)
}

/// Load and pre-decode grayscale frames in parallel using Rayon.
pub fn load_samples_from_list(
    items: &[(PathBuf, String)],
    vocab: &Vocab,
) -> Result<Vec<Sample>, String> {
    let samples: Vec<Sample> = items
        .par_iter()
        .filter_map(|(path, label)| {
            let tokens = vocab.encode(label)?;
            let frame = load_gray_file(path).ok()?;
            Some(Sample {
                path: path.clone(),
                label: label.clone(),
                tokens,
                frame,
            })
        })
        .collect();

    if samples.is_empty() {
        return Err("no valid labeled samples matched vocabulary".to_string());
    }
    Ok(samples)
}

/// Load a dataset directory:
/// - If `dir/train` and `dir/val` exist, loads them directly.
/// - Otherwise loads flat `dir/*.png` and performs a deterministic shuffled split (`val_ratio`, e.g. `0.1`).
/// Also auto-discovers the exact sorted `Vocab` when `vocab_override` is `None`.
pub fn load_dataset(
    dir: &Path,
    vocab_override: Option<Vocab>,
    val_ratio: f32,
    seed: u64,
) -> Result<(Vocab, Vec<Sample>, Vec<Sample>), String> {
    let train_sub = dir.join("train");
    let val_sub = dir.join("val");

    if train_sub.is_dir() && val_sub.is_dir() {
        let train_items = scan_image_files(&train_sub)?;
        let val_items = scan_image_files(&val_sub)?;
        if train_items.is_empty() {
            return Err(format!("no images found in {}", train_sub.display()));
        }
        let vocab = match vocab_override {
            Some(mut v) => {
                v.rebuild_lut();
                v
            }
            None => Vocab::from_labels(
                train_items
                    .iter()
                    .chain(val_items.iter())
                    .map(|(_, l)| l.as_str()),
            ),
        };
        let train_samples = load_samples_from_list(&train_items, &vocab)?;
        let val_samples = load_samples_from_list(&val_items, &vocab)?;
        Ok((vocab, train_samples, val_samples))
    } else {
        let mut all_items = scan_image_files(dir)?;
        if all_items.len() < 2 {
            return Err(format!(
                "expected at least 2 labeled images in {}",
                dir.display()
            ));
        }
        let vocab = match vocab_override {
            Some(mut v) => {
                v.rebuild_lut();
                v
            }
            None => Vocab::from_labels(all_items.iter().map(|(_, l)| l.as_str())),
        };
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        all_items.shuffle(&mut rng);
        let val_n = ((all_items.len() as f32 * val_ratio).round() as usize)
            .clamp(1, all_items.len() - 1);
        let (val_slice, train_slice) = all_items.split_at(val_n);
        let train_samples = load_samples_from_list(train_slice, &vocab)?;
        let val_samples = load_samples_from_list(val_slice, &vocab)?;
        Ok((vocab, train_samples, val_samples))
    }
}

/// Train-only online data augmentation on raw `GrayFrame` (strictly NEVER applied to validation/test):
/// - Sub-pixel affine transform (rotation ±6.5°, scale 0.93..1.06, translation ±4.5%) with border fill
/// - Mild elastic sine wave warp
/// - Contrast/brightness jitter + occasional 3x3 blur + micro-cutout
pub fn augment_gray_train(frame: &GrayFrame, rng: &mut impl Rng) -> GrayFrame {
    let (w, h) = (frame.width, frame.height);
    if w < 4 || h < 4 {
        return frame.clone();
    }
    let bg = estimate_border_bg(&frame.pixels, w, h) as f32;
    let mut out = vec![0u8; w * h];

    let angle = if rng.gen_bool(0.75) {
        rng.gen_range(-6.5f32..=6.5).to_radians()
    } else {
        0.0
    };
    let scale = if rng.gen_bool(0.75) {
        rng.gen_range(0.93f32..=1.06)
    } else {
        1.0
    };
    let inv_scale = 1.0 / scale;
    let cos_a = angle.cos() * inv_scale;
    let sin_a = angle.sin() * inv_scale;

    let tx = if rng.gen_bool(0.75) {
        rng.gen_range(-0.045f32..=0.045) * (w as f32)
    } else {
        0.0
    };
    let ty = if rng.gen_bool(0.75) {
        rng.gen_range(-0.05f32..=0.05) * (h as f32)
    } else {
        0.0
    };

    let wave_amp = if rng.gen_bool(0.45) {
        rng.gen_range(0.4f32..=1.5)
    } else {
        0.0
    };
    let wave_phase = rng.gen_range(0.0f32..std::f32::consts::TAU);
    let contrast = rng.gen_range(0.86f32..=1.16);
    let brightness = rng.gen_range(-14.0f32..=14.0);

    let cx = (w as f32) * 0.5;
    let cy = (h as f32) * 0.5;

    for y in 0..h {
        let dy = (y as f32) - cy - ty;
        let wx_shift = if wave_amp > 0.0 {
            wave_amp * ((y as f32) * 0.14 + wave_phase).sin()
        } else {
            0.0
        };
        for x in 0..w {
            let dx = (x as f32) - cx - tx + wx_shift;
            let sx = cx + dx * cos_a + dy * sin_a;
            let sy = cy - dx * sin_a + dy * cos_a;

            let val = if sx >= 0.0 && sx <= (w - 1) as f32 && sy >= 0.0 && sy <= (h - 1) as f32 {
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;
                let p00 = frame.pixels[y0 * w + x0] as f32;
                let p01 = frame.pixels[y0 * w + x1] as f32;
                let p10 = frame.pixels[y1 * w + x0] as f32;
                let p11 = frame.pixels[y1 * w + x1] as f32;
                let top = p00 + fx * (p01 - p00);
                let bot = p10 + fx * (p11 - p10);
                top + fy * (bot - top)
            } else {
                bg
            };

            let jittered = (val - 127.5) * contrast + 127.5 + brightness;
            out[y * w + x] = jittered.round().clamp(0.0, 255.0) as u8;
        }
    }

    // Occasional micro-cutout (random erasing of tiny 3x4 patch filled with background)
    if rng.gen_bool(0.20) && w > 10 && h > 10 {
        let cw = rng.gen_range(2..=4);
        let ch = rng.gen_range(2..=4);
        let x0 = rng.gen_range(0..w - cw);
        let y0 = rng.gen_range(0..h - ch);
        let fill = bg.round().clamp(0.0, 255.0) as u8;
        for yy in y0..y0 + ch {
            for xx in x0..x0 + cw {
                out[yy * w + xx] = fill;
            }
        }
    }

    GrayFrame {
        width: w,
        height: h,
        pixels: out,
    }
}

/// Assemble a preprocessed `(B, 1, H, W)` batch tensor + token target vectors in parallel.
pub fn collate_batch(
    samples: &[&Sample],
    pre_cfg: &PreprocessConfig,
    augment: bool,
    seed: u64,
) -> (Vec<f32>, Vec<Vec<usize>>) {
    let b = samples.len();
    let img_elems = pre_cfg.img_h * pre_cfg.img_w;
    let mut batch_x = vec![0.0f32; b * img_elems];

    batch_x
        .par_chunks_mut(img_elems)
        .enumerate()
        .for_each(|(bi, dst)| {
            let mut work = Vec::new();
            if augment {
                let mut rng = ChaCha8Rng::seed_from_u64(
                    seed.wrapping_add((bi as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                );
                let aug = augment_gray_train(&samples[bi].frame, &mut rng);
                preprocess_gray_into(&aug.pixels, aug.width, aug.height, pre_cfg, &mut work, dst);
            } else {
                let f = &samples[bi].frame;
                preprocess_gray_into(&f.pixels, f.width, f.height, pre_cfg, &mut work, dst);
            }
        });

    let targets: Vec<Vec<usize>> = samples.iter().map(|s| s.tokens.clone()).collect();
    (batch_x, targets)
}
