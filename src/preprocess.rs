use image::DynamicImage;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreprocessConfig {
    pub img_h: usize,
    pub img_w: usize,
    pub denoise: bool,
    pub auto_contrast: bool,
    pub invert_dark_bg: bool,
    #[serde(default)]
    pub auto_crop: bool,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            img_h: 32,
            img_w: 128,
            denoise: false,
            auto_contrast: false,
            invert_dark_bg: false,
            auto_crop: false,
        }
    }
}

/// Raw 8-bit grayscale image after proper RGBA-over-white compositing and chroma-aware ink extraction.
#[derive(Debug, Clone)]
pub struct GrayFrame {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

#[inline]
fn rgb_to_chroma_aware_gray(r: u32, g: u32, b: u32) -> u8 {
    let y = (77 * r + 150 * g + 29 * b + 128) >> 8;
    let min_c = r.min(g).min(b);
    let max_c = r.max(g).max(b);
    let chroma = max_c - min_c;
    // Enhance saturated colored ink (green/red/blue/orange strokes on light background)
    // while leaving neutral gray pixels (background, gray drop-shadows, black ink) untouched.
    if chroma > 24 {
        ((y + 2 * min_c + 1) / 3) as u8
    } else {
        y as u8
    }
}

/// Convert any `DynamicImage` into an 8-bit grayscale buffer:
/// 1) Alpha-composites transparent pixels (`RGBA` / `LumaA`) onto white (`255`).
/// 2) Preserves dark contrast on saturated colored ink (e.g. green/red text over gray drop shadows).
pub fn dynamic_to_gray(img: &DynamicImage) -> GrayFrame {
    match img {
        DynamicImage::ImageLuma8(g) => GrayFrame {
            width: g.width() as usize,
            height: g.height() as usize,
            pixels: g.as_raw().clone(),
        },
        DynamicImage::ImageLumaA8(ga) => {
            let w = ga.width() as usize;
            let h = ga.height() as usize;
            let raw = ga.as_raw();
            let mut pixels = Vec::with_capacity(w * h);
            for chunk in raw.chunks_exact(2) {
                let l = chunk[0] as u32;
                let a = chunk[1] as u32;
                let comp = (l * a + 255 * (255 - a) + 127) / 255;
                pixels.push(comp as u8);
            }
            GrayFrame {
                width: w,
                height: h,
                pixels,
            }
        }
        DynamicImage::ImageRgb8(rgb) => {
            let w = rgb.width() as usize;
            let h = rgb.height() as usize;
            let raw = rgb.as_raw();
            let mut pixels = Vec::with_capacity(w * h);
            for chunk in raw.chunks_exact(3) {
                pixels.push(rgb_to_chroma_aware_gray(
                    chunk[0] as u32,
                    chunk[1] as u32,
                    chunk[2] as u32,
                ));
            }
            GrayFrame {
                width: w,
                height: h,
                pixels,
            }
        }
        _ => {
            let rgba = img.to_rgba8();
            let w = rgba.width() as usize;
            let h = rgba.height() as usize;
            let raw = rgba.as_raw();
            let mut pixels = Vec::with_capacity(w * h);
            for chunk in raw.chunks_exact(4) {
                let a = chunk[3] as u32;
                let inv_a = 255 - a;
                let r = (chunk[0] as u32 * a + 255 * inv_a + 127) / 255;
                let g = (chunk[1] as u32 * a + 255 * inv_a + 127) / 255;
                let b = (chunk[2] as u32 * a + 255 * inv_a + 127) / 255;
                pixels.push(rgb_to_chroma_aware_gray(r, g, b));
            }
            GrayFrame {
                width: w,
                height: h,
                pixels,
            }
        }
    }
}

pub fn load_gray_file(path: &Path) -> Result<GrayFrame, String> {
    let img = image::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    Ok(dynamic_to_gray(&img))
}

pub fn load_gray_bytes(bytes: &[u8]) -> Result<GrayFrame, String> {
    let img =
        image::load_from_memory(bytes).map_err(|e| format!("failed to decode image bytes: {e}"))?;
    Ok(dynamic_to_gray(&img))
}

/// Pure-Rust RFC 4648 Base64 decoder (automatically strips `data:image/...;base64,` prefix & whitespace).
pub fn decode_base64_bytes(input: &str) -> Result<Vec<u8>, String> {
    let payload = match input.find("base64,") {
        Some(pos) => &input[pos + 7..],
        None => input,
    };

    #[inline]
    fn val(b: u8) -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' | b'-' => Ok(62),
            b'/' | b'_' => Ok(63),
            _ => Err(format!("invalid base64 byte: 0x{b:02x}")),
        }
    }

    let clean: Vec<u8> = payload
        .bytes()
        .filter(|b| !b.is_ascii_whitespace() && *b != b'=')
        .collect();

    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut i = 0usize;
    while i + 4 <= clean.len() {
        let a = val(clean[i])?;
        let b = val(clean[i + 1])?;
        let c = val(clean[i + 2])?;
        let d = val(clean[i + 3])?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
        i += 4;
    }
    let rem = clean.len() - i;
    if rem == 2 {
        let a = val(clean[i])?;
        let b = val(clean[i + 1])?;
        out.push((a << 2) | (b >> 4));
    } else if rem == 3 {
        let a = val(clean[i])?;
        let b = val(clean[i + 1])?;
        let c = val(clean[i + 2])?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
    } else if rem == 1 {
        return Err("truncated base64 input".to_string());
    }
    Ok(out)
}

pub fn load_gray_base64(b64: &str) -> Result<GrayFrame, String> {
    let bytes = decode_base64_bytes(b64)?;
    load_gray_bytes(&bytes)
}

/// Estimate background intensity from the interior-adjacent border pixels of `pixels` (`w x h`).
/// Uses inset border (`1px` in when `w,h > 6`) so 1px outer frame lines do not skew background estimation.
pub fn estimate_border_bg(pixels: &[u8], w: usize, h: usize) -> u8 {
    if pixels.is_empty() || w == 0 || h == 0 {
        return 255;
    }
    let inset_x = usize::from(w > 6);
    let inset_y = usize::from(h > 6);
    let y_top = inset_y;
    let y_bot = h - 1 - inset_y;
    let x_left = inset_x;
    let x_right = w - 1 - inset_x;

    let mut hist = [0u32; 256];
    let mut count = 0u32;
    for x in x_left..=x_right {
        hist[pixels[y_top * w + x] as usize] += 1;
        hist[pixels[y_bot * w + x] as usize] += 1;
        count += 2;
    }
    for y in (y_top + 1)..y_bot {
        hist[pixels[y * w + x_left] as usize] += 1;
        hist[pixels[y * w + x_right] as usize] += 1;
        count += 2;
    }
    let half = count / 2;
    let mut acc = 0u32;
    for (val, &c) in hist.iter().enumerate() {
        acc += c;
        if acc >= half {
            return val as u8;
        }
    }
    255
}

/// Detect tight foreground ink bounding box `(x0, y0, crop_w, crop_h)` ignoring outer 2px border frames
/// and isolated 1-2px noise specks. Returns `None` if image already fills most of the frame.
pub fn detect_ink_crop_rect(pixels: &[u8], w: usize, h: usize, bg: u8) -> Option<(usize, usize, usize, usize)> {
    if w < 16 || h < 12 {
        return None;
    }
    let rim_x = 2.min(w / 8);
    let rim_y = 2.min(h / 8);

    let mut max_diff = 0u8;
    for y in rim_y..(h - rim_y) {
        let row = &pixels[y * w..(y + 1) * w];
        for &p in &row[rim_x..(w - rim_x)] {
            let d = p.abs_diff(bg);
            if d > max_diff {
                max_diff = d;
            }
        }
    }
    if max_diff < 28 {
        return None;
    }

    // Threshold at 38% of peak ink contrast (minimum 32 levels) to reject faint drop-shadow/JPEG halos
    let thresh = ((max_diff as u32 * 38) / 100).max(32) as u8;
    let mut col_hits = vec![0u16; w];
    let mut row_hits = vec![0u16; h];

    for y in rim_y..(h - rim_y) {
        let row = &pixels[y * w..(y + 1) * w];
        let mut rh = 0u16;
        for x in rim_x..(w - rim_x) {
            if row[x].abs_diff(bg) >= thresh {
                col_hits[x] += 1;
                rh += 1;
            }
        }
        row_hits[y] = rh;
    }

    // 3-pixel sliding density filter rejects isolated dust specks in wide white margins
    let min_col_win = ((h / 14) as u16).max(3);
    let min_row_win = ((w / 36) as u16).max(3);

    let mut x_min = None;
    let mut x_max = 0usize;
    for x in 1..(w - 1) {
        let win = col_hits[x - 1] + col_hits[x] + col_hits[x + 1];
        if win >= min_col_win {
            if x_min.is_none() {
                x_min = Some(x.saturating_sub(1));
            }
            x_max = (x + 1).min(w - 1);
        }
    }

    let mut y_min = None;
    let mut y_max = 0usize;
    for y in 1..(h - 1) {
        let win = row_hits[y - 1] + row_hits[y] + row_hits[y + 1];
        if win >= min_row_win {
            if y_min.is_none() {
                y_min = Some(y.saturating_sub(1));
            }
            y_max = (y + 1).min(h - 1);
        }
    }

    let (Some(x0_raw), Some(y0_raw)) = (x_min, y_min) else {
        return None;
    };
    if x_max <= x0_raw + 4 || y_max <= y0_raw + 4 {
        return None;
    }

    let span_w = x_max - x0_raw + 1;
    let span_h = y_max - y0_raw + 1;
    let pad_x = (span_w / 10).clamp(4, 12);
    let pad_y = (span_h / 5).clamp(3, 8);

    let x0 = x0_raw.saturating_sub(pad_x);
    let y0 = y0_raw.saturating_sub(pad_y);
    let x1 = (x_max + pad_x).min(w - 1);
    let y1 = (y_max + pad_y).min(h - 1);
    let cw = x1 - x0 + 1;
    let ch = y1 - y0 + 1;

    // Only crop if there is meaningful empty whitespace (> 14% width or > 18% height)
    if cw * 100 < w * 86 || ch * 100 < h * 82 {
        Some((x0, y0, cw, ch))
    } else {
        None
    }
}

/// 3x3 isolated-pixel median/outlier filter removing 1px salt-and-pepper noise dots
/// while keeping 2px+ character strokes sharp. Writes into `dst` (zero allocation).
pub fn denoise_3x3_outlier(src: &[u8], w: usize, h: usize, dst: &mut [u8]) {
    debug_assert_eq!(src.len(), w * h);
    debug_assert!(dst.len() >= w * h);
    if w < 3 || h < 3 {
        dst[..w * h].copy_from_slice(src);
        return;
    }
    dst[..w].copy_from_slice(&src[..w]);
    dst[(h - 1) * w..h * w].copy_from_slice(&src[(h - 1) * w..h * w]);
    for y in 1..h - 1 {
        dst[y * w] = src[y * w];
        dst[y * w + w - 1] = src[y * w + w - 1];
        for x in 1..w - 1 {
            let center = src[y * w + x];
            let mut nb = [
                src[(y - 1) * w + x - 1],
                src[(y - 1) * w + x],
                src[(y - 1) * w + x + 1],
                src[y * w + x - 1],
                src[y * w + x + 1],
                src[(y + 1) * w + x - 1],
                src[(y + 1) * w + x],
                src[(y + 1) * w + x + 1],
            ];
            nb.sort_unstable();
            if center < nb[1].saturating_sub(28) || center > nb[6].saturating_add(28) {
                dst[y * w + x] = ((nb[3] as u16 + nb[4] as u16) / 2) as u8;
            } else {
                dst[y * w + x] = center;
            }
        }
    }
}

pub fn auto_contrast_inplace(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    let mut hist = [0u32; 256];
    for &p in buf.iter() {
        hist[p as usize] += 1;
    }
    let n = buf.len() as u32;
    let lo_thresh = (n / 50).max(1);
    let hi_thresh = n.saturating_sub(lo_thresh);

    let mut acc = 0u32;
    let mut lo = 0usize;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if acc >= lo_thresh {
            lo = i;
            break;
        }
    }
    acc = 0;
    let mut hi = 255usize;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if acc >= hi_thresh {
            hi = i;
            break;
        }
    }
    if hi > lo + 16 {
        let span = (hi - lo) as u32;
        for p in buf.iter_mut() {
            let clamped = (*p as usize).clamp(lo, hi) - lo;
            *p = ((clamped as u32 * 255 + span / 2) / span) as u8;
        }
    }
}

/// Zero-allocation Aspect-Ratio-Preserving Bilinear Resize + Right Border Padding into `out_f32`.
/// Supports optional foreground auto-cropping, dark-bg inversion, 3x3 outlier denoise, and auto-contrast.
pub fn preprocess_gray_into(
    pixels: &[u8],
    src_w: usize,
    src_h: usize,
    cfg: &PreprocessConfig,
    work_u8: &mut Vec<u8>,
    out_f32: &mut [f32],
) {
    let dst_h = cfg.img_h;
    let dst_w = cfg.img_w;
    debug_assert_eq!(out_f32.len(), dst_h * dst_w);

    if src_w == 0 || src_h == 0 || pixels.is_empty() {
        out_f32.fill(1.0);
        return;
    }

    let mut cur_w = src_w;
    let mut cur_h = src_h;

    let needs_work = cfg.auto_crop || cfg.denoise || cfg.auto_contrast || cfg.invert_dark_bg;
    let src_slice: &[u8] = if needs_work {
        let max_len = src_w * src_h;
        if work_u8.len() < max_len * 2 {
            work_u8.resize(max_len * 2, 0);
        }
        let (buf_a, buf_b) = work_u8.split_at_mut(max_len);
        buf_a[..max_len].copy_from_slice(&pixels[..max_len]);

        let mut bg = estimate_border_bg(&buf_a[..max_len], cur_w, cur_h);
        if cfg.invert_dark_bg && bg < 110 {
            for p in buf_a[..max_len].iter_mut() {
                *p = 255 - *p;
            }
            bg = 255 - bg;
        }

        if cfg.auto_crop {
            if let Some((x0, y0, cw, ch)) = detect_ink_crop_rect(&buf_a[..cur_w * cur_h], cur_w, cur_h, bg) {
                for ry in 0..ch {
                    let s_off = (y0 + ry) * cur_w + x0;
                    let d_off = ry * cw;
                    buf_b[d_off..d_off + cw].copy_from_slice(&buf_a[s_off..s_off + cw]);
                }
                cur_w = cw;
                cur_h = ch;
                buf_a[..cw * ch].copy_from_slice(&buf_b[..cw * ch]);
            }
        }

        let cur_len = cur_w * cur_h;
        if cfg.denoise {
            denoise_3x3_outlier(&buf_a[..cur_len], cur_w, cur_h, &mut buf_b[..cur_len]);
            buf_a[..cur_len].copy_from_slice(&buf_b[..cur_len]);
        }
        if cfg.auto_contrast {
            auto_contrast_inplace(&mut buf_a[..cur_len]);
        }
        &work_u8[..cur_len]
    } else {
        pixels
    };

    let bg_u8 = estimate_border_bg(src_slice, cur_w, cur_h);
    let bg_f32 = (bg_u8 as f32) * (1.0 / 127.5) - 1.0;

    let ratio = (dst_h as f32) / (cur_h as f32);
    let scaled_w = ((cur_w as f32 * ratio).round() as usize).clamp(1, dst_w);

    let scale_y = (cur_h as f32) / (dst_h as f32);
    let scale_x = (cur_w as f32) / (scaled_w as f32);

    for dy in 0..dst_h {
        let fy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (cur_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(cur_h - 1);
        let wy = fy - (y0 as f32);

        let dst_row = &mut out_f32[dy * dst_w..(dy + 1) * dst_w];
        for dx in 0..scaled_w {
            let fx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (cur_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(cur_w - 1);
            let wx = fx - (x0 as f32);

            let p00 = src_slice[y0 * cur_w + x0] as f32;
            let p01 = src_slice[y0 * cur_w + x1] as f32;
            let p10 = src_slice[y1 * cur_w + x0] as f32;
            let p11 = src_slice[y1 * cur_w + x1] as f32;

            let top = p00 + wx * (p01 - p00);
            let bot = p10 + wx * (p11 - p10);
            let val = top + wy * (bot - top);
            dst_row[dx] = val * (1.0 / 127.5) - 1.0;
        }
        if scaled_w < dst_w {
            dst_row[scaled_w..dst_w].fill(bg_f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage, Rgba, RgbaImage};

    #[test]
    fn test_rgba_alpha_over_white_compositing() {
        let mut rgba = RgbaImage::new(4, 2);
        rgba.put_pixel(0, 0, Rgba([0, 0, 0, 0]));
        rgba.put_pixel(1, 0, Rgba([0, 0, 0, 255]));
        let gf = dynamic_to_gray(&DynamicImage::ImageRgba8(rgba));
        assert_eq!(gf.pixels[0], 255);
        assert_eq!(gf.pixels[1], 0);
    }

    #[test]
    fn test_chroma_green_ink_and_wide_margin_autocrop() {
        // 300x80 white canvas with a 1px gray border frame and green text cluster in x=20..95, y=22..58
        let mut rgb = RgbImage::from_pixel(300, 80, Rgb([255, 255, 255]));
        for x in 0..300 {
            rgb.put_pixel(x, 0, Rgb([210, 210, 210]));
            rgb.put_pixel(x, 79, Rgb([210, 210, 210]));
        }
        for y in 22..58 {
            for x in 20..95 {
                rgb.put_pixel(x, y, Rgb([25, 150, 30])); // bright green ink
            }
        }
        let gf = dynamic_to_gray(&DynamicImage::ImageRgb8(rgb));
        // Chroma-aware conversion makes green ink dark (< 60) instead of washed-out 102
        assert!(gf.pixels[30 * 300 + 40] < 60);

        let bg = estimate_border_bg(&gf.pixels, gf.width, gf.height);
        assert_eq!(bg, 255);
        let rect = detect_ink_crop_rect(&gf.pixels, gf.width, gf.height, bg).unwrap();
        assert!(rect.2 < 110 && rect.3 < 60, "cropped rect={rect:?}");
    }

    #[test]
    fn test_base64_decoder_with_data_uri() {
        let uri = "data:image/png;base64,SGVsbG8tUnVzdCE=";
        let bytes = decode_base64_bytes(uri).unwrap();
        assert_eq!(bytes, b"Hello-Rust!");
    }
}
