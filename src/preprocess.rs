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
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            img_h: 32,
            img_w: 128,
            denoise: false,
            auto_contrast: false,
            invert_dark_bg: false,
        }
    }
}

/// Raw 8-bit grayscale image after proper RGBA-over-white compositing.
#[derive(Debug, Clone)]
pub struct GrayFrame {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// Convert any `DynamicImage` into an 8-bit grayscale buffer while properly alpha-compositing
/// transparent pixels (`RGBA` / `LumaA`) onto a white (`255`) background.
/// Crucial for datasets like `captcha_images_v2` where foreground & background both carry RGB=(0,0,0)
/// and differ only in the alpha channel.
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
                let y = (77 * (chunk[0] as u32)
                    + 150 * (chunk[1] as u32)
                    + 29 * (chunk[2] as u32)
                    + 128)
                    >> 8;
                pixels.push(y as u8);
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
                let y = (77 * r + 150 * g + 29 * b + 128) >> 8;
                pixels.push(y as u8);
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

/// Estimate background intensity from the outer border pixels of `pixels` (`w x h`).
pub fn estimate_border_bg(pixels: &[u8], w: usize, h: usize) -> u8 {
    if pixels.is_empty() || w == 0 || h == 0 {
        return 255;
    }
    let mut hist = [0u32; 256];
    let mut count = 0u32;
    for x in 0..w {
        hist[pixels[x] as usize] += 1;
        hist[pixels[(h - 1) * w + x] as usize] += 1;
        count += 2;
    }
    for y in 1..h.saturating_sub(1) {
        hist[pixels[y * w] as usize] += 1;
        hist[pixels[y * w + (w - 1)] as usize] += 1;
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

/// 3x3 isolated-pixel median/outlier filter removing 1px salt-and-pepper noise dots
/// while keeping 2px+ character strokes sharp. Writes into `dst` (zero allocation).
pub fn denoise_3x3_outlier(src: &[u8], w: usize, h: usize, dst: &mut [u8]) {
    debug_assert_eq!(src.len(), w * h);
    debug_assert!(dst.len() >= w * h);
    if w < 3 || h < 3 {
        dst[..w * h].copy_from_slice(src);
        return;
    }
    // Copy borders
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
            // Only replace center pixel if it is a strict extreme outlier relative to 7 of 8 neighbors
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
/// Output values are normalized to `[-1.0, 1.0]` (`v / 127.5 - 1.0`), shape `(dst_h, dst_w)` row-major.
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

    let src_slice: &[u8] = if cfg.denoise || cfg.auto_contrast || cfg.invert_dark_bg {
        let len = src_w * src_h;
        if work_u8.len() < len * 2 {
            work_u8.resize(len * 2, 0);
        }
        let (buf_a, buf_b) = work_u8.split_at_mut(len);
        buf_a.copy_from_slice(&pixels[..len]);

        if cfg.invert_dark_bg && estimate_border_bg(buf_a, src_w, src_h) < 110 {
            for p in buf_a.iter_mut() {
                *p = 255 - *p;
            }
        }
        if cfg.denoise {
            denoise_3x3_outlier(buf_a, src_w, src_h, &mut buf_b[..len]);
            buf_a.copy_from_slice(&buf_b[..len]);
        }
        if cfg.auto_contrast {
            auto_contrast_inplace(buf_a);
        }
        &work_u8[..len]
    } else {
        pixels
    };

    let bg_u8 = estimate_border_bg(src_slice, src_w, src_h);
    let bg_f32 = (bg_u8 as f32) * (1.0 / 127.5) - 1.0;

    let ratio = (dst_h as f32) / (src_h as f32);
    let scaled_w = ((src_w as f32 * ratio).round() as usize).clamp(1, dst_w);

    let scale_y = (src_h as f32) / (dst_h as f32);
    let scale_x = (src_w as f32) / (scaled_w as f32);

    for dy in 0..dst_h {
        let fy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - (y0 as f32);

        let dst_row = &mut out_f32[dy * dst_w..(dy + 1) * dst_w];
        for dx in 0..scaled_w {
            let fx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - (x0 as f32);

            let p00 = src_slice[y0 * src_w + x0] as f32;
            let p01 = src_slice[y0 * src_w + x1] as f32;
            let p10 = src_slice[y1 * src_w + x0] as f32;
            let p11 = src_slice[y1 * src_w + x1] as f32;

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
    use image::{Rgba, RgbaImage};

    #[test]
    fn test_rgba_alpha_over_white_compositing() {
        // Simulate captcha_images_v2 transparent background RGB=(0,0,0,0) + black text RGB=(0,0,0,255)
        let mut rgba = RgbaImage::new(4, 2);
        rgba.put_pixel(0, 0, Rgba([0, 0, 0, 0])); // transparent -> white 255
        rgba.put_pixel(1, 0, Rgba([0, 0, 0, 255])); // opaque black -> 0
        let gf = dynamic_to_gray(&DynamicImage::ImageRgba8(rgba));
        assert_eq!(gf.pixels[0], 255);
        assert_eq!(gf.pixels[1], 0);
    }

    #[test]
    fn test_base64_decoder_with_data_uri() {
        let uri = "data:image/png;base64,SGVsbG8tUnVzdCE=";
        let bytes = decode_base64_bytes(uri).unwrap();
        assert_eq!(bytes, b"Hello-Rust!");
    }
}
