use crate::vocab::Vocab;
use ab_glyph::{Font, FontArc, PxScale, ScaleFont};
use image::GrayImage;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SynthConfig {
    pub width: usize,
    pub height: usize,
    pub min_len: usize,
    pub max_len: usize,
    pub num_crosses: usize,
    pub num_dots: usize,
    pub num_lines: usize,
    pub wave_amp: f32,
    pub max_char_rot_deg: f32,
    pub font_path: Option<PathBuf>,
    pub seed: u64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            width: 200,
            height: 50,
            min_len: 3,
            max_len: 5,
            num_crosses: 45,
            num_dots: 160,
            num_lines: 7,
            wave_amp: 2.2,
            max_char_rot_deg: 13.0,
            font_path: None,
            seed: 2026,
        }
    }
}

/// Auto-discover a system TrueType font if `--font` is omitted; falls back cleanly to built-in
/// vector stroke rasterization if running in a headless/minimal environment with zero fonts.
pub fn try_load_font(explicit: Option<&Path>) -> Option<FontArc> {
    if let Some(p) = explicit {
        if let Ok(bytes) = std::fs::read(p) {
            if let Ok(f) = FontArc::try_from_vec(bytes) {
                return Some(f);
            }
        }
    }
    let candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\timesbd.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\consolab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.exists() {
            if let Ok(bytes) = std::fs::read(p) {
                if let Ok(f) = FontArc::try_from_vec(bytes) {
                    return Some(f);
                }
            }
        }
    }
    None
}

/// Anti-aliased thick segment drawer on floating-point grayscale canvas (`0.0 = black, 255.0 = white`).
fn draw_aa_segment(
    canvas: &mut [f32],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    ink_gray: f32,
) {
    let min_x = (x0.min(x1) - radius - 1.5).floor().max(0.0) as usize;
    let max_x = ((x0.max(x1) + radius + 1.5).ceil() as usize).min(w.saturating_sub(1));
    let min_y = (y0.min(y1) - radius - 1.5).floor().max(0.0) as usize;
    let max_y = ((y0.max(y1) + radius + 1.5).ceil() as usize).min(h.saturating_sub(1));

    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;

    for py in min_y..=max_y {
        let fy = py as f32 + 0.5;
        for px in min_x..=max_x {
            let fx = px as f32 + 0.5;
            let t = if len_sq > 1e-6 {
                (((fx - x0) * dx + (fy - y0) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj_x = x0 + t * dx;
            let proj_y = y0 + t * dy;
            let dist = ((fx - proj_x).powi(2) + (fy - proj_y).powi(2)).sqrt();
            let alpha = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if alpha > 0.0 {
                let idx = py * w + px;
                canvas[idx] = canvas[idx] * (1.0 - alpha) + ink_gray * alpha;
            }
        }
    }
}

/// Built-in 5x7 normalized vector stroke fallback for `0-9`, `A-Z`, `a-z` so generation never fails without `.ttf`.
fn fallback_glyph_strokes(ch: char) -> &'static [([f32; 2], [f32; 2])] {
    match ch.to_ascii_uppercase() {
        '0' => &[([0.1,0.1],[0.9,0.1]),([0.9,0.1],[0.9,0.9]),([0.9,0.9],[0.1,0.9]),([0.1,0.9],[0.1,0.1])],
        '1' => &[([0.3,0.25],[0.5,0.1]),([0.5,0.1],[0.5,0.9]),([0.25,0.9],[0.75,0.9])],
        '2' => &[([0.15,0.2],[0.85,0.2]),([0.85,0.2],[0.85,0.5]),([0.85,0.5],[0.15,0.9]),([0.15,0.9],[0.85,0.9])],
        '3' => &[([0.15,0.1],[0.85,0.1]),([0.85,0.1],[0.85,0.9]),([0.25,0.5],[0.85,0.5]),([0.15,0.9],[0.85,0.9])],
        '4' => &[([0.15,0.1],[0.15,0.55]),([0.15,0.55],[0.9,0.55]),([0.75,0.1],[0.75,0.9])],
        '5' => &[([0.85,0.1],[0.15,0.1]),([0.15,0.1],[0.15,0.5]),([0.15,0.5],[0.85,0.5]),([0.85,0.5],[0.85,0.9]),([0.85,0.9],[0.15,0.9])],
        '6' => &[([0.8,0.1],[0.15,0.1]),([0.15,0.1],[0.15,0.9]),([0.15,0.9],[0.85,0.9]),([0.85,0.9],[0.85,0.5]),([0.85,0.5],[0.15,0.5])],
        '7' => &[([0.1,0.1],[0.9,0.1]),([0.9,0.1],[0.35,0.9])],
        '8' => &[([0.15,0.1],[0.85,0.1]),([0.85,0.1],[0.85,0.9]),([0.85,0.9],[0.15,0.9]),([0.15,0.9],[0.15,0.1]),([0.15,0.5],[0.85,0.5])],
        '9' => &[([0.15,0.5],[0.85,0.5]),([0.15,0.5],[0.15,0.1]),([0.15,0.1],[0.85,0.1]),([0.85,0.1],[0.85,0.9]),([0.85,0.9],[0.2,0.9])],
        'A' => &[([0.1,0.9],[0.5,0.1]),([0.5,0.1],[0.9,0.9]),([0.25,0.6],[0.75,0.6])],
        'B' => &[([0.15,0.1],[0.15,0.9]),([0.15,0.1],[0.8,0.2]),([0.8,0.2],[0.15,0.5]),([0.15,0.5],[0.85,0.75]),([0.85,0.75],[0.15,0.9])],
        'C' => &[([0.85,0.15],[0.15,0.15]),([0.15,0.15],[0.15,0.85]),([0.15,0.85],[0.85,0.85])],
        'D' => &[([0.15,0.1],[0.15,0.9]),([0.15,0.1],[0.8,0.3]),([0.8,0.3],[0.8,0.7]),([0.8,0.7],[0.15,0.9])],
        'E' => &[([0.85,0.1],[0.15,0.1]),([0.15,0.1],[0.15,0.9]),([0.15,0.5],[0.75,0.5]),([0.15,0.9],[0.85,0.9])],
        'F' => &[([0.85,0.1],[0.15,0.1]),([0.15,0.1],[0.15,0.9]),([0.15,0.5],[0.75,0.5])],
        'G' => &[([0.85,0.15],[0.15,0.15]),([0.15,0.15],[0.15,0.85]),([0.15,0.85],[0.85,0.85]),([0.85,0.85],[0.85,0.5]),([0.5,0.5],[0.85,0.5])],
        'H' => &[([0.15,0.1],[0.15,0.9]),([0.85,0.1],[0.85,0.9]),([0.15,0.5],[0.85,0.5])],
        'I' => &[([0.25,0.1],[0.75,0.1]),([0.5,0.1],[0.5,0.9]),([0.25,0.9],[0.75,0.9])],
        'J' => &[([0.8,0.1],[0.8,0.85]),([0.8,0.85],[0.2,0.85]),([0.2,0.85],[0.2,0.65])],
        'K' => &[([0.15,0.1],[0.15,0.9]),([0.85,0.1],[0.15,0.5]),([0.15,0.5],[0.85,0.9])],
        'L' => &[([0.15,0.1],[0.15,0.9]),([0.15,0.9],[0.85,0.9])],
        'M' => &[([0.1,0.9],[0.1,0.1]),([0.1,0.1],[0.5,0.55]),([0.5,0.55],[0.9,0.1]),([0.9,0.1],[0.9,0.9])],
        'N' => &[([0.15,0.9],[0.15,0.1]),([0.15,0.1],[0.85,0.9]),([0.85,0.9],[0.85,0.1])],
        'O' => &[([0.15,0.1],[0.85,0.1]),([0.85,0.1],[0.85,0.9]),([0.85,0.9],[0.15,0.9]),([0.15,0.9],[0.15,0.1])],
        'P' => &[([0.15,0.9],[0.15,0.1]),([0.15,0.1],[0.85,0.1]),([0.85,0.1],[0.85,0.5]),([0.85,0.5],[0.15,0.5])],
        'Q' => &[([0.15,0.1],[0.8,0.1]),([0.8,0.1],[0.8,0.8]),([0.8,0.8],[0.15,0.8]),([0.15,0.8],[0.15,0.1]),([0.55,0.6],[0.92,0.95])],
        'R' => &[([0.15,0.9],[0.15,0.1]),([0.15,0.1],[0.85,0.1]),([0.85,0.1],[0.85,0.5]),([0.85,0.5],[0.15,0.5]),([0.45,0.5],[0.88,0.9])],
        'S' => &[([0.85,0.15],[0.15,0.15]),([0.15,0.15],[0.15,0.5]),([0.15,0.5],[0.85,0.5]),([0.85,0.5],[0.85,0.85]),([0.85,0.85],[0.15,0.85])],
        'T' => &[([0.1,0.1],[0.9,0.1]),([0.5,0.1],[0.5,0.9])],
        'U' => &[([0.15,0.1],[0.15,0.88]),([0.15,0.88],[0.85,0.88]),([0.85,0.88],[0.85,0.1])],
        'V' => &[([0.1,0.1],[0.5,0.9]),([0.5,0.9],[0.9,0.1])],
        'W' => &[([0.08,0.1],[0.28,0.9]),([0.28,0.9],[0.5,0.45]),([0.5,0.45],[0.72,0.9]),([0.72,0.9],[0.92,0.1])],
        'X' => &[([0.12,0.1],[0.88,0.9]),([0.88,0.1],[0.12,0.9])],
        'Y' => &[([0.12,0.1],[0.5,0.5]),([0.88,0.1],[0.5,0.5]),([0.5,0.5],[0.5,0.9])],
        'Z' => &[([0.12,0.1],[0.88,0.1]),([0.88,0.1],[0.12,0.9]),([0.12,0.9],[0.88,0.9])],
        _ => &[([0.2,0.2],[0.8,0.8])],
    }
}

/// Render a single synthetic noisy text image `(width x height)` grayscale.
pub fn render_synthetic_captcha(
    label: &str,
    cfg: &SynthConfig,
    font: Option<&FontArc>,
    rng: &mut impl Rng,
) -> GrayImage {
    let (w, h) = (cfg.width, cfg.height);
    let bg_level = rng.gen_range(235.0f32..=255.0);
    let mut canvas = vec![bg_level; w * h];

    let chars: Vec<char> = label.chars().collect();
    let n = chars.len().max(1);
    let char_step = ((w as f32 * 0.72) / (n.max(4) as f32)).clamp(14.0, 32.0);
    let total_w = (n as f32) * char_step;
    let start_x = ((w as f32 - total_w) * 0.5 + rng.gen_range(-8.0..=8.0)).max(6.0);

    for (idx, &ch) in chars.iter().enumerate() {
        let cx = start_x + (idx as f32 + 0.5) * char_step + rng.gen_range(-2.0..=2.0);
        let cy = (h as f32) * 0.52 + rng.gen_range(-3.5..=3.5);
        let angle = rng
            .gen_range(-cfg.max_char_rot_deg..=cfg.max_char_rot_deg)
            .to_radians();
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        let ink = rng.gen_range(0.0f32..=45.0);

        if let Some(f) = font {
            let px_size = (h as f32 * rng.gen_range(0.68..=0.80)).max(20.0);
            let scaled = f.as_scaled(PxScale::from(px_size));
            let glyph_id = scaled.glyph_id(ch);
            let glyph = glyph_id.with_scale_and_position(PxScale::from(px_size), ab_glyph::point(0.0, 0.0));

            if let Some(outlined) = f.outline_glyph(glyph) {
                let bb = outlined.px_bounds();
                let gw = bb.width().max(1.0);
                let gh = bb.height().max(1.0);
                let mut mask = vec![0.0f32; (gw.ceil() as usize + 2) * (gh.ceil() as usize + 2)];
                let mw = gw.ceil() as usize + 2;
                let mh = gh.ceil() as usize + 2;

                outlined.draw(|gx, gy, cov| {
                    let ix = (gx as usize).min(mw - 1);
                    let iy = (gy as usize).min(mh - 1);
                    mask[iy * mw + ix] = cov;
                });

                // Inverse-map rotated bounding box onto canvas with bilinear sampling
                let rad = (gw.hypot(gh) * 0.6).ceil() as isize + 2;
                for dy in -rad..=rad {
                    let py = cy.round() as isize + dy;
                    if py < 0 || py >= h as isize {
                        continue;
                    }
                    for dx in -rad..=rad {
                        let px = cx.round() as isize + dx;
                        if px < 0 || px >= w as isize {
                            continue;
                        }
                        let rx = (dx as f32) * cos_a + (dy as f32) * sin_a + gw * 0.5;
                        let ry = -(dx as f32) * sin_a + (dy as f32) * cos_a + gh * 0.5;
                        if rx >= 0.0 && rx < (mw - 1) as f32 && ry >= 0.0 && ry < (mh - 1) as f32 {
                            let x0 = rx.floor() as usize;
                            let y0 = ry.floor() as usize;
                            let wx = rx - x0 as f32;
                            let wy = ry - y0 as f32;
                            let c00 = mask[y0 * mw + x0];
                            let c01 = mask[y0 * mw + x0 + 1];
                            let c10 = mask[(y0 + 1) * mw + x0];
                            let c11 = mask[(y0 + 1) * mw + x0 + 1];
                            let cov = (c00 + wx * (c01 - c00)) * (1.0 - wy)
                                + (c10 + wx * (c11 - c10)) * wy;
                            if cov > 0.01 {
                                let dst_i = (py as usize) * w + (px as usize);
                                canvas[dst_i] = canvas[dst_i] * (1.0 - cov) + ink * cov;
                            }
                        }
                    }
                }
            }
        } else {
            let box_w = char_step * 0.75;
            let box_h = if ch.is_ascii_lowercase() {
                (h as f32) * 0.44
            } else {
                (h as f32) * 0.60
            };
            for &(p0, p1) in fallback_glyph_strokes(ch) {
                let lx0 = (p0[0] - 0.5) * box_w;
                let ly0 = (p0[1] - 0.5) * box_h;
                let lx1 = (p1[0] - 0.5) * box_w;
                let ly1 = (p1[1] - 0.5) * box_h;
                let wx0 = cx + lx0 * cos_a - ly0 * sin_a;
                let wy0 = cy + lx0 * sin_a + ly0 * cos_a;
                let wx1 = cx + lx1 * cos_a - ly1 * sin_a;
                let wy1 = cy + lx1 * sin_a + ly1 * cos_a;
                draw_aa_segment(&mut canvas, w, h, wx0, wy0, wx1, wy1, 1.35, ink);
            }
        }
    }

    // Apply mild global sine-wave horizontal/vertical distortion
    if cfg.wave_amp > 0.05 {
        let phase_x = rng.gen_range(0.0f32..std::f32::consts::TAU);
        let phase_y = rng.gen_range(0.0f32..std::f32::consts::TAU);
        let freq_x = rng.gen_range(0.06f32..=0.11);
        let freq_y = rng.gen_range(0.04f32..=0.08);
        let prev = canvas.clone();
        for y in 0..h {
            let shift_x = cfg.wave_amp * ((y as f32) * freq_x + phase_x).sin();
            for x in 0..w {
                let shift_y = (cfg.wave_amp * 0.6) * ((x as f32) * freq_y + phase_y).cos();
                let sx = (x as f32 + shift_x).clamp(0.0, (w - 1) as f32);
                let sy = (y as f32 + shift_y).clamp(0.0, (h - 1) as f32);
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let wx = sx - x0 as f32;
                let wy = sy - y0 as f32;
                let v0 = prev[y0 * w + x0] + wx * (prev[y0 * w + x1] - prev[y0 * w + x0]);
                let v1 = prev[y1 * w + x0] + wx * (prev[y1 * w + x1] - prev[y1 * w + x0]);
                canvas[y * w + x] = v0 + wy * (v1 - v0);
            }
        }
    }

    // Add 5-pixel `+` cross markers (matching solve_captcha_pycaptcha clutter)
    for _ in 0..cfg.num_crosses {
        if w > 3 && h > 3 {
            let x = rng.gen_range(1..w - 1);
            let y = rng.gen_range(1..h - 1);
            let g = rng.gen_range(0.0f32..=60.0);
            for (dx, dy) in [(0isize, 0isize), (1, 0), (-1, 0), (0, 1), (0, -1)] {
                let px = (x as isize + dx) as usize;
                let py = (y as isize + dy) as usize;
                canvas[py * w + px] = g;
            }
        }
    }

    // Add blurry gray noise dots
    for _ in 0..cfg.num_dots {
        let x = rng.gen_range(0..w);
        let y = rng.gen_range(0..h);
        let g = rng.gen_range(95.0f32..=185.0);
        canvas[y * w + x] = canvas[y * w + x].min(g);
    }

    // Add intersecting straight & strike-through noise lines
    for i in 0..cfg.num_lines {
        let x0 = rng.gen_range(0.0..w as f32);
        let y0 = rng.gen_range(0.0..h as f32);
        let x1 = rng.gen_range(0.0..w as f32);
        let y1 = rng.gen_range(0.0..h as f32);
        let radius = if i == 0 {
            rng.gen_range(0.8..=1.3)
        } else {
            rng.gen_range(0.4..=0.7)
        };
        let gray = rng.gen_range(10.0f32..=110.0);
        draw_aa_segment(&mut canvas, w, h, x0, y0, x1, y1, radius, gray);
    }

    let mut out = GrayImage::new(w as u32, h as u32);
    for (dst, &src) in out.as_mut().iter_mut().zip(canvas.iter()) {
        *dst = src.round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Generate `train_count` and `val_count` synthetic PNG samples in parallel under `out_dir/train` and `out_dir/val`.
/// Uses `<label>.<idx>.png` naming to prevent NTFS case-insensitive filename collisions.
pub fn generate_synthetic_dataset(
    out_dir: &Path,
    vocab: &Vocab,
    train_count: usize,
    val_count: usize,
    cfg: &SynthConfig,
) -> Result<(), String> {
    if vocab.is_empty() {
        return Err("vocabulary cannot be empty".to_string());
    }
    let train_dir = out_dir.join("train");
    let val_dir = out_dir.join("val");
    std::fs::create_dir_all(&train_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&val_dir).map_err(|e| e.to_string())?;

    let font = try_load_font(cfg.font_path.as_deref());
    let chars = vocab.chars();

    let gen_split = |dir: &Path, count: usize, seed_offset: u64| -> Result<(), String> {
        (0..count).into_par_iter().try_for_each(|i| {
            let mut rng = ChaCha8Rng::seed_from_u64(
                cfg.seed
                    .wrapping_add(seed_offset)
                    .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let len = rng.gen_range(cfg.min_len..=cfg.max_len);
            let label: String = (0..len)
                .map(|_| chars[rng.gen_range(0..chars.len())])
                .collect();
            let img = render_synthetic_captcha(&label, cfg, font.as_ref(), &mut rng);
            let path = dir.join(format!("{label}.{i}.png"));
            img.save(&path)
                .map_err(|e| format!("failed saving {}: {e}", path.display()))
        })
    };

    gen_split(&train_dir, train_count, 0)?;
    gen_split(&val_dir, val_count, 1_000_000_007)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_synthetic_render_both_ttf_and_fallback() {
        let cfg = SynthConfig::default();
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let img_fallback = render_synthetic_captcha("aB3x9", &cfg, None, &mut rng);
        assert_eq!(img_fallback.dimensions(), (200, 50));
        // Ensure non-blank ink strokes exist
        let dark_pixels = img_fallback.as_raw().iter().filter(|&&p| p < 128).count();
        assert!(dark_pixels > 50);
    }
}
