use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OcrEngineMode {
    /// 100% offline local Rust RepSVTR-INT8 (~1.4 ms, 0 network calls)
    Local,
    /// Zero-shot Multimodal Vision AI directly (0 training dataset required)
    Ai,
    /// Smart 2-tier cascade: runs Local INT8 first (~1.4 ms); automatically escalates
    /// to Vision AI when output is empty/too short or confidence < `hybrid_threshold`
    Hybrid,
}

impl OcrEngineMode {
    pub fn from_str_loose(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "local" | "rust" | "int8" => Ok(Self::Local),
            "ai" | "vlm" | "llm" | "vision" => Ok(Self::Ai),
            "hybrid" | "auto" | "cascade" => Ok(Self::Hybrid),
            other => Err(format!(
                "unknown engine mode '{other}', expected local | hybrid | ai"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AiProvider {
    /// Google Gemini Vision REST API (`gemini-3.5-flash-lite`, `gemini-flash-lite-latest`, ...)
    Gemini,
    /// OpenAI-compatible `/v1/chat/completions` Vision API (OpenAI, OpenRouter, Groq, Together, vLLM, LM Studio)
    OpenAi,
    /// Local offline Ollama Vision API (`http://127.0.0.1:11434/api/generate`, e.g. `qwen2.5vl`, `minicpm-v`)
    Ollama,
}

impl AiProvider {
    pub fn from_str_loose(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gemini" | "google" => Ok(Self::Gemini),
            "openai" | "openrouter" | "groq" | "vllm" | "lmstudio" | "compat" => Ok(Self::OpenAi),
            "ollama" | "local_vlm" => Ok(Self::Ollama),
            other => Err(format!(
                "unknown AI provider '{other}', expected gemini | openai | ollama"
            )),
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::Gemini => "gemini-3.1-flash-lite",
            Self::OpenAi => "gpt-4o-mini",
            Self::Ollama => "qwen2.5vl:3b",
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Ollama => "http://127.0.0.1:11434",
        }
    }
}

/// Minimal `.env` loader checking CWD, executable directory, and Cargo workspace root.
pub fn load_dotenv_near_exe() {
    let mut candidates: Vec<PathBuf> = vec![PathBuf::from(".env")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join(".env"));
            if let Some(repo_root) = exe_dir.parent().and_then(|d| d.parent()) {
                candidates.push(repo_root.join(".env"));
            }
        }
    }
    for path in candidates {
        if let Ok(text) = std::fs::read_to_string(&path) {
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = trimmed.split_once('=') {
                    let key = k.trim();
                    let val = v.trim().trim_matches('"').trim_matches('\'');
                    if !key.is_empty() && !val.is_empty() && std::env::var_os(key).is_none() {
                        std::env::set_var(key, val);
                    }
                }
            }
            break;
        }
    }
}

#[derive(Debug, Clone)]
pub struct VlmConfig {
    pub provider: AiProvider,
    pub model: String,
    pub api_key: Option<String>,
    pub base_url: String,
    pub timeout_sec: u64,
}

impl VlmConfig {
    pub fn from_env_or_args(
        provider_arg: Option<&str>,
        model_arg: Option<&str>,
        key_arg: Option<&str>,
        base_url_arg: Option<&str>,
    ) -> Option<Self> {
        let env_gemini = std::env::var("GEMINI_API_KEY").ok().filter(|s| !s.is_empty());
        let env_gemini_model = std::env::var("GEMINI_MODEL").ok().filter(|s| !s.is_empty());
        let env_openai = std::env::var("OPENAI_API_KEY")
            .ok()
            .or_else(|| std::env::var("AI_API_KEY").ok())
            .filter(|s| !s.is_empty());
        let env_ollama = std::env::var("OLLAMA_MODEL").ok().filter(|s| !s.is_empty());

        let provider = if let Some(p) = provider_arg.filter(|s| !s.is_empty()) {
            AiProvider::from_str_loose(p).ok()?
        } else if key_arg.is_some() && base_url_arg.is_some() {
            AiProvider::OpenAi
        } else if let Some(k) = key_arg.filter(|s| !s.is_empty()) {
            let kt = k.trim();
            if kt.starts_with("AIza") || kt.starts_with("AQ.") {
                AiProvider::Gemini
            } else {
                AiProvider::OpenAi
            }
        } else if env_gemini.is_some() {
            AiProvider::Gemini
        } else if env_openai.is_some() {
            AiProvider::OpenAi
        } else if env_ollama.is_some() {
            AiProvider::Ollama
        } else {
            return None;
        };

        let api_key = key_arg
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| match provider {
                AiProvider::Gemini => env_gemini,
                AiProvider::OpenAi => env_openai,
                AiProvider::Ollama => None,
            });

        if provider == AiProvider::Gemini && api_key.is_none() {
            return None;
        }

        let model = model_arg
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| match provider {
                AiProvider::Gemini => env_gemini_model,
                AiProvider::Ollama => env_ollama,
                AiProvider::OpenAi => None,
            })
            .unwrap_or_else(|| provider.default_model().to_string());

        let base_url = base_url_arg
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| provider.default_base_url().to_string());

        Some(Self {
            provider,
            model,
            api_key,
            base_url,
            timeout_sec: 15,
        })
    }
}

/// Encode raw bytes into standard RFC 4648 Base64.
pub fn encode_base64(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(LUT[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(LUT[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Detect image MIME type from header magic bytes.
pub fn sniff_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG") {
        "image/png"
    } else if bytes.starts_with(b"\xFF\xD8\xFF") {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF8") {
        "image/gif"
    } else {
        "image/png"
    }
}

pub fn build_ocr_prompt(whitelist: Option<&str>) -> String {
    let mut p = String::from(
        "Read the exact alphanumeric character sequence shown in this image. \
         Ignore background dots, 3D drop shadows, and any continuous horizontal or diagonal strike-through line crossing the word — \
         do NOT mistake the leading or trailing tip of a strike-through noise line for a character. \
         Output ONLY the raw characters in left-to-right order with NO spaces, NO quotes, NO markdown, and NO explanation.",
    );
    if let Some(wl) = whitelist.filter(|s| !s.trim().is_empty()) {
        p.push_str(" Allowed characters ONLY: ");
        p.push_str(wl.trim());
    }
    p
}

/// Flatten RGBA/LumaA transparent images onto an opaque white RGB PNG so VLM encoders never render
/// black strokes against a transparent-black `(0,0,0,0)` backdrop; passes opaque JPEGs/PNGs zero-copy.
fn normalize_image_for_vlm(raw_bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    if let Ok(img) = image::load_from_memory(raw_bytes) {
        if img.color().has_alpha() {
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            let mut rgb = image::RgbImage::new(w, h);
            for (src, dst) in rgba.pixels().zip(rgb.pixels_mut()) {
                let a = src[3] as u32;
                let inv = 255 - a;
                dst[0] = ((src[0] as u32 * a + 255 * inv + 127) / 255) as u8;
                dst[1] = ((src[1] as u32 * a + 255 * inv + 127) / 255) as u8;
                dst[2] = ((src[2] as u32 * a + 255 * inv + 127) / 255) as u8;
            }
            let mut out = Vec::with_capacity(raw_bytes.len());
            if image::DynamicImage::ImageRgb8(rgb)
                .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                .is_ok()
            {
                return std::borrow::Cow::Owned(out);
            }
        }
    }
    std::borrow::Cow::Borrowed(raw_bytes)
}

/// Deterministically strip any markdown/quotes/labels from VLM text output and enforce optional whitelist.
pub fn sanitize_vlm_output(raw: &str, whitelist: Option<&str>) -> String {
    let trimmed = raw.trim().trim_matches('`').trim();
    let line = trimmed
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
        .unwrap_or("");

    let stripped = if let Some((prefix, rest)) = line.split_once(':') {
        if prefix.len() <= 14 && prefix.chars().all(|c| c.is_ascii_alphabetic() || c == ' ') {
            rest.trim()
        } else {
            line
        }
    } else {
        line
    };

    let unquoted = stripped
        .trim_matches('"')
        .trim_matches('\'')
        .trim_matches('`')
        .trim();

    let wl_opt = whitelist.filter(|s| !s.is_empty());
    let mut result = String::with_capacity(unquoted.len());
    for ch in unquoted.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if let Some(wl) = wl_opt {
            if wl.contains(ch) {
                result.push(ch);
            }
        } else if ch.is_alphanumeric() {
            result.push(ch);
        }
    }
    result
}

/// Execute an HTTP/HTTPS POST JSON request via system `libcurl` (`curl.exe` on Windows, `curl` on Unix),
/// streaming the potentially large Base64 image JSON payload over `stdin` (`--data-binary @-`) with zero temp files.
fn post_json_via_curl(
    url: &str,
    headers: &[(&str, String)],
    body_json: &Value,
    timeout_sec: u64,
) -> Result<(u16, String), String> {
    let curl_bin = if cfg!(windows) {
        r"C:\Windows\System32\curl.exe"
    } else {
        "curl"
    };
    let fallback_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let bin = if Path::new(curl_bin).exists() {
        curl_bin
    } else {
        fallback_bin
    };

    let mut cmd = Command::new(bin);
    cmd.args([
        "-sS",
        "-X",
        "POST",
        "--max-time",
        &timeout_sec.max(3).to_string(),
        "-H",
        "Content-Type: application/json",
    ]);
    for (k, v) in headers {
        cmd.arg("-H").arg(format!("{k}: {v}"));
    }
    cmd.args([
        "--data-binary",
        "@-",
        "-w",
        "\n__HTTP_STATUS__:%{http_code}",
        url,
    ]);

    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed launching {bin}: {e}"))?;

    let body_bytes = serde_json::to_vec(body_json).map_err(|e| e.to_string())?;
    {
        let stdin = child
            .stdin
            .as_mut()
            .ok_or_else(|| "failed opening stdin pipe to curl".to_string())?;
        stdin
            .write_all(&body_bytes)
            .map_err(|e| format!("failed piping JSON payload to curl: {e}"))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("curl wait failed: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);

    if !output.status.success() && !stdout.contains("__HTTP_STATUS__:") {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("AI HTTP request failed: {}", stderr.trim()));
    }

    if let Some((payload, code_str)) = stdout.rsplit_once("\n__HTTP_STATUS__:") {
        let status: u16 = code_str.trim().parse().unwrap_or(500);
        Ok((status, payload.to_string()))
    } else {
        Err("unexpected HTTP response framing from curl".to_string())
    }
}

/// Perform Zero-Shot Vision AI OCR on raw image bytes (`PNG` / `JPEG` / `WebP`).
pub fn recognize_with_vlm(
    image_bytes: &[u8],
    cfg: &VlmConfig,
    whitelist: Option<&str>,
) -> Result<String, String> {
    if image_bytes.is_empty() {
        return Err("empty image bytes passed to Vision AI".to_string());
    }
    let clean_img = normalize_image_for_vlm(image_bytes);
    let mime = sniff_image_mime(&clean_img);
    let b64 = encode_base64(&clean_img);
    let prompt = build_ocr_prompt(whitelist);

    match cfg.provider {
        AiProvider::Gemini => {
            let key = cfg
                .api_key
                .as_deref()
                .ok_or_else(|| "Gemini provider requires an API key".to_string())?;
            let primary = cfg.model.strip_prefix("models/").unwrap_or(&cfg.model);
            let mut candidates = vec![primary];
            for fb in [
                "gemini-3.1-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-flash-lite-latest",
            ] {
                if !candidates.contains(&fb) {
                    candidates.push(fb);
                }
            }

            let body = json!({
                "contents": [{
                    "parts": [
                        { "text": prompt },
                        { "inline_data": { "mime_type": mime, "data": b64 } }
                    ]
                }],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 64
                }
            });

            let mut last_err = String::new();
            for model_name in candidates {
                let url = format!(
                    "{}/models/{}:generateContent",
                    cfg.base_url.trim_end_matches('/'),
                    model_name
                );
                let (status, resp_str) = post_json_via_curl(
                    &url,
                    &[("x-goog-api-key", key.to_string())],
                    &body,
                    cfg.timeout_sec,
                )?;
                if matches!(status, 404 | 429 | 500 | 502 | 503 | 504) {
                    last_err = format!("Gemini ({model_name}) HTTP {status}: {resp_str}");
                    continue;
                }
                if status >= 400 {
                    return Err(format!("Gemini API HTTP {status}: {resp_str}"));
                }
                let v: Value = serde_json::from_str(&resp_str)
                    .map_err(|e| format!("invalid Gemini JSON: {e}"))?;
                let raw_text = v["candidates"][0]["content"]["parts"]
                    .as_array()
                    .and_then(|parts| {
                        parts
                            .iter()
                            .filter(|p| !p["thought"].as_bool().unwrap_or(false))
                            .filter_map(|p| p["text"].as_str())
                            .next_back()
                    })
                    .ok_or_else(|| format!("Gemini returned no text candidate: {resp_str}"))?;
                return Ok(sanitize_vlm_output(raw_text, whitelist));
            }
            Err(last_err)
        }

        AiProvider::OpenAi => {
            let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
            let data_uri = format!("data:{mime};base64,{b64}");
            let body = json!({
                "model": cfg.model,
                "temperature": 0.0,
                "max_tokens": 48,
                "messages": [{
                    "role": "user",
                    "content": [
                        { "type": "text", "text": prompt },
                        { "type": "image_url", "image_url": { "url": data_uri } }
                    ]
                }]
            });
            let mut headers = Vec::new();
            if let Some(ref key) = cfg.api_key {
                if !key.is_empty() {
                    headers.push(("Authorization", format!("Bearer {key}")));
                }
            }
            let (status, resp_str) = post_json_via_curl(&url, &headers, &body, cfg.timeout_sec)?;
            if status >= 400 {
                return Err(format!("OpenAI-compat API HTTP {status}: {resp_str}"));
            }
            let v: Value = serde_json::from_str(&resp_str)
                .map_err(|e| format!("invalid OpenAI JSON: {e}"))?;
            let raw_text = v["choices"][0]["message"]["content"]
                .as_str()
                .ok_or_else(|| format!("OpenAI-compat response missing content: {resp_str}"))?;
            Ok(sanitize_vlm_output(raw_text, whitelist))
        }

        AiProvider::Ollama => {
            let url = format!("{}/api/generate", cfg.base_url.trim_end_matches('/'));
            let body = json!({
                "model": cfg.model,
                "prompt": prompt,
                "images": [b64],
                "stream": false,
                "options": {
                    "temperature": 0.0,
                    "num_predict": 48
                }
            });
            let (status, resp_str) = post_json_via_curl(&url, &[], &body, cfg.timeout_sec)?;
            if status >= 400 {
                return Err(format!("Ollama API HTTP {status}: {resp_str}"));
            }
            let v: Value = serde_json::from_str(&resp_str)
                .map_err(|e| format!("invalid Ollama JSON: {e}"))?;
            let raw_text = v["response"]
                .as_str()
                .ok_or_else(|| format!("Ollama response missing 'response' field: {resp_str}"))?;
            Ok(sanitize_vlm_output(raw_text, whitelist))
        }
    }
}

/// Active Distillation Flywheel: save AI-labeled hard image samples as `<label>.<epoch_us>.<ext>`
/// so the local 1.4ms INT8 model can later fine-tune on real edge cases with zero manual labeling.
pub fn save_auto_collected_sample(dir: &Path, label: &str, raw_image_bytes: &[u8]) {
    if label.is_empty() || label.len() > 24 || raw_image_bytes.is_empty() {
        return;
    }
    if !label.chars().all(|c| c.is_ascii_alphanumeric()) {
        return;
    }
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let ext = match sniff_image_mime(raw_image_bytes) {
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        _ => "png",
    };
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0);
    let path = dir.join(format!("{label}.{ts}.{ext}"));
    let _ = std::fs::write(path, raw_image_bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sanitize_vlm_output_and_whitelist() {
        assert_eq!(sanitize_vlm_output("```74299```\n", None), "74299");
        assert_eq!(sanitize_vlm_output("Result: \"226md\"", None), "226md");
        assert_eq!(
            sanitize_vlm_output("7 4 2 9 9.", Some("0123456789")),
            "74299"
        );
    }

    #[test]
    fn test_mime_sniff_and_b64() {
        assert_eq!(sniff_image_mime(b"\x89PNG\r\n\x1a\n"), "image/png");
        assert_eq!(sniff_image_mime(b"\xFF\xD8\xFF\xE0"), "image/jpeg");
        assert_eq!(encode_base64(b"Hello-Rust!"), "SGVsbG8tUnVzdCE=");
    }
}
