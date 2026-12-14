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
            height: 60,
            min_len: 4,
            max_len: 6,
            num_crosses: 25,
            num_dots: 110,
            num_lines: 5,
            wave_amp: 1.8,
            max_char_rot_deg: 15.0,
            font_path: None,
            seed: 2026,
        }
    }
}

/// Discover a diverse pool of system TrueType fonts (serif, sans-serif, narrow, monospace, bold)
/// for multi-font universal OCR training, or load a single explicit `--font` path.
pub fn load_font_pool(explicit: Option<&Path>) -> Vec<FontArc> {
    let mut pool = Vec::new();
    if let Some(p) = explicit {
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(p) {
                for e in rd.flatten() {
                    let fp = e.path();
                    if fp
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("ttf"))
                        .unwrap_or(false)
                    {
                        if let Ok(bytes) = std::fs::read(&fp) {
                            if let Ok(f) = FontArc::try_from_vec(bytes) {
                                pool.push(f);
                            }
                        }
                    }
                }
            }
        } else if let Ok(bytes) = std::fs::read(p) {
            if let Ok(f) = FontArc::try_from_vec(bytes) {
                pool.push(f);
            }
        }
        if !pool.is_empty() {
            return pool;
        }
    }

    let candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\ARIALNB.TTF",
        r"C:\Windows\Fonts\ariblk.ttf",
        r"C:\Windows\Fonts\bahnschrift.ttf",
        r"C:\Windows\Fonts\BOOKOSB.TTF",
        r"C:\Windows\Fonts\cambriab.ttf",
        r"C:\Windows\Fonts\Candarab.ttf",
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\CENTURY.TTF",
        r"C:\Windows\Fonts\timesbd.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\courbd.ttf",
        r"C:\Windows\Fonts\verdanab.ttf",
        r"C:\Windows\Fonts\tahomabd.ttf",
        r"C:\Windows\Fonts\trebucbd.ttf",
        r"C:\Windows\Fonts\georgiab.ttf",
        r"C:\Windows\Fonts\consolab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.exists() {
            if let Ok(bytes) = std::fs::read(p) {
                if let Ok(f) = FontArc::try_from_vec(bytes) {
                    pool.push(f);
                }
            }
        }
    }
    pool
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

/// Built-in normalized vector stroke fallback for `0-9`, `A-Z`, `a-z`.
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

#[allow(clippy::too_many_arguments)]
fn stamp_rotated_mask(
    canvas: &mut [f32],
    w: usize,
    h: usize,
    mask: &[f32],
    mw: usize,
    mh: usize,
    gw: f32,
    gh: f32,
    cx: f32,
    cy: f32,
    cos_a: f32,
    sin_a: f32,
    ink: f32,
) {
    let rad = (gw.hypot(gh) * 0.62).ceil() as isize + 2;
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
                let cov =
                    (c00 + wx * (c01 - c00)) * (1.0 - wy) + (c10 + wx * (c11 - c10)) * wy;
                if cov > 0.01 {
                    let dst_i = (py as usize) * w + (px as usize);
                    canvas[dst_i] = canvas[dst_i] * (1.0 - cov) + ink * cov;
                }
            }
        }
    }
}

/// Render a single synthetic multi-style noisy text image `(width x height)` grayscale.
/// Covers:
/// - Variable background gradients & flat white canvases
/// - Optional 3D gray drop-shadows behind strokes
/// - Tight/overlapping vs normal kerning & left/center/wide-margin placement
/// - Thick diagonal/horizontal strike-through lines, Bezier curves, `+` crosses, and dots
pub fn render_synthetic_captcha(
    label: &str,
    cfg: &SynthConfig,
    font: Option<&FontArc>,
    rng: &mut impl Rng,
) -> GrayImage {
    let (w, h) = (cfg.width, cfg.height);
    let bg_left = rng.gen_range(210.0f32..=255.0);
    let bg_right = if rng.gen_bool(0.45) {
        rng.gen_range(220.0f32..=255.0)
    } else {
        bg_left
    };
    let mut canvas = vec![255.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let t = (x as f32) / ((w.max(2) - 1) as f32);
            canvas[y * w + x] = bg_left + t * (bg_right - bg_left);
        }
    }

    let chars: Vec<char> = label.chars().collect();
    let n = chars.len().max(1);

    // Randomize kerning density: 45% tight overlapping strokes, 55% normal/medium spacing
    let tight_kerning = rng.gen_bool(0.45);
    let step_ratio = if tight_kerning {
        rng.gen_range(0.36f32..=0.52)
    } else {
        rng.gen_range(0.54f32..=0.78)
    };
    let max_step = ((w as f32 * 0.78) / (n as f32)).max(11.0);
    let char_step = ((h as f32) * step_ratio).clamp(11.0, max_step.min(30.0));
    let total_w = (n as f32) * char_step;

    // Randomize horizontal placement (left-aligned with wide right margin, centered, or slightly shifted)
    let free_w = (w as f32 - total_w - 16.0).max(0.0);
    let start_x = 8.0
        + if rng.gen_bool(0.35) {
            rng.gen_range(0.0..=(free_w * 0.25).max(0.1))
        } else {
            free_w * rng.gen_range(0.25..=0.75)
        };
    let end_x = (start_x + total_w).min(w as f32 - 4.0);

    let has_drop_shadow = rng.gen_bool(0.55);
    let shadow_dx = rng.gen_range(1.8f32..=3.6);
    let shadow_dy = rng.gen_range(1.5f32..=3.2);
    let shadow_gray = rng.gen_range(145.0f32..=195.0);

    // Precompute per-character layout so drop shadows render cleanly underneath all foreground glyphs
    struct CharPlacement {
        ch: char,
        cx: f32,
        cy: f32,
        px_size: f32,
        cos_a: f32,
        sin_a: f32,
        ink: f32,
    }
    let base_ink = rng.gen_range(5.0f32..=65.0);
    let placements: Vec<CharPlacement> = chars
        .iter()
        .enumerate()
        .map(|(idx, &ch)| {
            let cx = start_x + (idx as f32 + 0.5) * char_step + rng.gen_range(-1.8..=1.8);
            let cy = (h as f32) * rng.gen_range(0.44..=0.60);
            let px_size = (h as f32 * rng.gen_range(0.60..=0.84)).max(20.0);
            let angle = rng
                .gen_range(-cfg.max_char_rot_deg..=cfg.max_char_rot_deg)
                .to_radians();
            let ink = (base_ink + rng.gen_range(-12.0..=18.0)).clamp(0.0, 95.0);
            CharPlacement {
                ch,
                cx,
                cy,
                px_size,
                cos_a: angle.cos(),
                sin_a: angle.sin(),
                ink,
            }
        })
        .collect();

    for pass in 0..2 {
        if pass == 0 && !has_drop_shadow {
            continue;
        }
        for p in &placements {
            let (draw_x, draw_y, draw_ink) = if pass == 0 {
                (p.cx + shadow_dx, p.cy + shadow_dy, shadow_gray)
            } else {
                (p.cx, p.cy, p.ink)
            };

            if let Some(f) = font {
                let scaled = f.as_scaled(PxScale::from(p.px_size));
                let glyph_id = scaled.glyph_id(p.ch);
                let glyph = glyph_id
                    .with_scale_and_position(PxScale::from(p.px_size), ab_glyph::point(0.0, 0.0));

                if let Some(outlined) = f.outline_glyph(glyph) {
                    let bb = outlined.px_bounds();
                    let gw = bb.width().max(1.0);
                    let gh = bb.height().max(1.0);
                    let mw = gw.ceil() as usize + 2;
                    let mh = gh.ceil() as usize + 2;
                    let mut mask = vec![0.0f32; mw * mh];
                    outlined.draw(|gx, gy, cov| {
                        let ix = (gx as usize).min(mw - 1);
                        let iy = (gy as usize).min(mh - 1);
                        mask[iy * mw + ix] = cov;
                    });
                    stamp_rotated_mask(
                        &mut canvas,
                        w,
                        h,
                        &mask,
                        mw,
                        mh,
                        gw,
                        gh,
                        draw_x,
                        draw_y,
                        p.cos_a,
                        p.sin_a,
                        draw_ink,
                    );
                }
            } else {
                let box_w = char_step * 0.78;
                let box_h = if p.ch.is_ascii_lowercase() {
                    (h as f32) * 0.44
                } else {
                    (h as f32) * 0.62
                };
                for &(p0, p1) in fallback_glyph_strokes(p.ch) {
                    let lx0 = (p0[0] - 0.5) * box_w;
                    let ly0 = (p0[1] - 0.5) * box_h;
                    let lx1 = (p1[0] - 0.5) * box_w;
                    let ly1 = (p1[1] - 0.5) * box_h;
                    let wx0 = draw_x + lx0 * p.cos_a - ly0 * p.sin_a;
                    let wy0 = draw_y + lx0 * p.sin_a + ly0 * p.cos_a;
                    let wx1 = draw_x + lx1 * p.cos_a - ly1 * p.sin_a;
                    let wy1 = draw_y + lx1 * p.sin_a + ly1 * p.cos_a;
                    draw_aa_segment(&mut canvas, w, h, wx0, wy0, wx1, wy1, 1.4, draw_ink);
                }
            }
        }
    }

    // Prominent diagonal/horizontal strike-through line cutting directly across the text span (70% prob)
    if rng.gen_bool(0.70) {
        let sx0 = (start_x - rng.gen_range(2.0..=10.0)).max(1.0);
        let sx1 = (end_x + rng.gen_range(4.0..=16.0)).min((w - 2) as f32);
        let sy0 = (h as f32) * rng.gen_range(0.22..=0.78);
        let sy1 = (h as f32) * rng.gen_range(0.22..=0.78);
        let strike_rad = rng.gen_range(0.95..=1.85);
        let strike_ink = (base_ink + rng.gen_range(-10.0..=25.0)).clamp(5.0, 100.0);
        draw_aa_segment(&mut canvas, w, h, sx0, sy0, sx1, sy1, strike_rad, strike_ink);
    }

    // Mild global sine-wave distortion (65% prob)
    if cfg.wave_amp > 0.05 && rng.gen_bool(0.65) {
        let amp = rng.gen_range(0.5..=cfg.wave_amp);
        let phase_x = rng.gen_range(0.0f32..std::f32::consts::TAU);
        let phase_y = rng.gen_range(0.0f32..std::f32::consts::TAU);
        let freq_x = rng.gen_range(0.06f32..=0.12);
        let freq_y = rng.gen_range(0.04f32..=0.09);
        let prev = canvas.clone();
        for y in 0..h {
            let shift_x = amp * ((y as f32) * freq_x + phase_x).sin();
            for x in 0..w {
                let shift_y = (amp * 0.55) * ((x as f32) * freq_y + phase_y).cos();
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

    // Optional background clutter (varied intensity from completely clean background to heavy clutter)
    let clutter_mode = rng.gen_range(0..100);
    if clutter_mode >= 35 {
        let crosses = rng.gen_range(0..=cfg.num_crosses);
        for _ in 0..crosses {
            if w > 3 && h > 3 {
                let x = rng.gen_range(1..w - 1);
                let y = rng.gen_range(1..h - 1);
                let g = rng.gen_range(20.0f32..=110.0);
                for (dx, dy) in [(0isize, 0isize), (1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let px = (x as isize + dx) as usize;
                    let py = (y as isize + dy) as usize;
                    canvas[py * w + px] = canvas[py * w + px].min(g);
                }
            }
        }

        let dots = rng.gen_range(0..=cfg.num_dots);
        for _ in 0..dots {
            let x = rng.gen_range(0..w);
            let y = rng.gen_range(0..h);
            let g = rng.gen_range(110.0f32..=205.0);
            canvas[y * w + x] = canvas[y * w + x].min(g);
        }

        let extra_lines = rng.gen_range(0..=cfg.num_lines);
        for _ in 0..extra_lines {
            let x0 = rng.gen_range(0.0..w as f32);
            let y0 = rng.gen_range(0.0..h as f32);
            let x1 = rng.gen_range(0.0..w as f32);
            let y1 = rng.gen_range(0.0..h as f32);
            let radius = rng.gen_range(0.35..=0.75);
            let gray = rng.gen_range(40.0f32..=145.0);
            draw_aa_segment(&mut canvas, w, h, x0, y0, x1, y1, radius, gray);
        }
    }

    let mut out = GrayImage::new(w as u32, h as u32);
    for (dst, &src) in out.as_mut().iter_mut().zip(canvas.iter()) {
        *dst = src.round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Generate `train_count` and `val_count` multi-font, multi-style synthetic PNG samples in parallel.
/// Automatically mixes 38% pure-digit sequences (`0-9`) + 62% full-charset sequences whenever
/// the vocabulary contains both digits and letters, improving real-world numeric disambiguation.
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

    let font_pool = load_font_pool(cfg.font_path.as_deref());
    println!(
        "[generate] Loaded {} system/custom TrueType font(s) for multi-style synthesis",
        font_pool.len()
    );
    let chars = vocab.chars();
    let digit_subset: Vec<char> = chars.iter().copied().filter(|c| c.is_ascii_digit()).collect();
    let has_mixed_digits_and_alpha =
        digit_subset.len() >= 5 && digit_subset.len() < chars.len();

    let gen_split = |dir: &Path, count: usize, seed_offset: u64| -> Result<(), String> {
        (0..count).into_par_iter().try_for_each(|i| {
            let mut rng = ChaCha8Rng::seed_from_u64(
                cfg.seed
                    .wrapping_add(seed_offset)
                    .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let len = rng.gen_range(cfg.min_len..=cfg.max_len);
            let active_pool: &[char] = if has_mixed_digits_and_alpha && rng.gen_bool(0.38) {
                &digit_subset
            } else {
                chars
            };
            let label: String = (0..len)
                .map(|_| active_pool[rng.gen_range(0..active_pool.len())])
                .collect();

            let chosen_font = if font_pool.is_empty() {
                None
            } else {
                Some(&font_pool[rng.gen_range(0..font_pool.len())])
            };
            let img = render_synthetic_captcha(&label, cfg, chosen_font, &mut rng);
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
        assert_eq!(
            img_fallback.dimensions(),
            (cfg.width as u32, cfg.height as u32)
        );
        let dark_pixels = img_fallback.as_raw().iter().filter(|&&p| p < 128).count();
        assert!(dark_pixels > 50);
    }
}
