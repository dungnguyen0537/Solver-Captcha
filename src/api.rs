use crate::infer::{DecodeMode, Prediction, Recognizer, ScratchArena};
use crate::preprocess::{decode_base64_bytes, load_gray_base64, load_gray_bytes, GrayFrame};
use crate::vlm::{
    recognize_with_vlm, save_auto_collected_sample, OcrEngineMode, VlmConfig,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct ApiConfig {
    pub bind_addr: String,
    pub workers: usize,
    pub default_beam: usize,
    pub max_body_bytes: usize,
    pub keep_alive_timeout_ms: u64,
    pub api_key: Option<String>,
    pub default_engine: OcrEngineMode,
    pub vlm: Option<VlmConfig>,
    pub hybrid_threshold: f32,
    pub auto_collect_dir: Option<PathBuf>,
}

impl Default for ApiConfig {
    fn default() -> Self {
        let cpus = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            bind_addr: "0.0.0.0:8080".to_string(),
            workers: cpus,
            default_beam: 0,
            max_body_bytes: 8 * 1024 * 1024, // 8 MB default cap
            keep_alive_timeout_ms: 5_000,
            api_key: None,
            default_engine: OcrEngineMode::Local,
            vlm: None,
            hybrid_threshold: 0.93,
            auto_collect_dir: None,
        }
    }
}

struct ServerMetrics {
    start_time: Instant,
    requests_total: AtomicU64,
    images_total: AtomicU64,
    errors_total: AtomicU64,
    infer_us_total: AtomicU64,
}

impl ServerMetrics {
    fn new() -> Self {
        Self {
            start_time: Instant::now(),
            requests_total: AtomicU64::new(0),
            images_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
            infer_us_total: AtomicU64::new(0),
        }
    }
}

struct ConnQueue {
    queue: Mutex<VecDeque<TcpStream>>,
    cvar: Condvar,
    pending: AtomicUsize,
    stop: AtomicBool,
}

impl ConnQueue {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::with_capacity(128)),
            cvar: Condvar::new(),
            pending: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
        }
    }

    fn push(&self, stream: TcpStream) {
        let mut q = self.queue.lock().unwrap();
        q.push_back(stream);
        self.pending.store(q.len(), Ordering::Relaxed);
        self.cvar.notify_one();
    }

    fn pop(&self) -> Option<TcpStream> {
        let mut q = self.queue.lock().unwrap();
        loop {
            if let Some(s) = q.pop_front() {
                self.pending.store(q.len(), Ordering::Relaxed);
                return Some(s);
            }
            if self.stop.load(Ordering::Acquire) {
                return None;
            }
            q = self.cvar.wait(q).unwrap();
        }
    }

    fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        self.cvar.notify_all();
    }
}

pub struct ApiServerHandle {
    pub local_addr: SocketAddr,
    queue: Arc<ConnQueue>,
    accept_thread: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
}

impl ApiServerHandle {
    pub fn shutdown(mut self) {
        self.queue.shutdown();
        // Wake blocking listener.accept() with a local dummy connect
        let connect_addr = if self.local_addr.ip().is_unspecified() {
            SocketAddr::from(([127, 0, 0, 1], self.local_addr.port()))
        } else {
            self.local_addr
        };
        let _ = TcpStream::connect_timeout(&connect_addr, Duration::from_millis(100));

        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[derive(Deserialize)]
struct SingleOcrJsonReq {
    image: Option<String>,
    base64: Option<String>,
    img: Option<String>,
    data: Option<String>,
    beam: Option<usize>,
    whitelist: Option<String>,
    engine: Option<String>,
    threshold: Option<f32>,
    ai_provider: Option<String>,
    ai_model: Option<String>,
    ai_key: Option<String>,
    ai_base_url: Option<String>,
}

#[derive(Deserialize)]
struct BatchOcrJsonReq {
    images: Vec<String>,
    beam: Option<usize>,
    whitelist: Option<String>,
}

#[derive(Serialize)]
struct SingleOcrResp {
    ok: bool,
    text: String,
    confidence: f32,
    engine_used: String,
    decode_mode: String,
    latency_us: f64,
}

#[derive(Serialize)]
struct BatchItemResp {
    index: usize,
    text: String,
    confidence: f32,
}

#[derive(Serialize)]
struct BatchOcrResp {
    ok: bool,
    count: usize,
    results: Vec<BatchItemResp>,
    decode_mode: String,
    latency_ms: f64,
}

#[derive(Serialize)]
struct HealthResp<'a> {
    ok: bool,
    status: &'a str,
    uptime_sec: f64,
    requests_total: u64,
    images_total: u64,
    errors_total: u64,
    avg_infer_us: f64,
}

#[derive(Serialize)]
struct ModelInfoResp {
    ok: bool,
    quant_mode: String,
    fused_params: usize,
    img_h: usize,
    img_w: usize,
    t_steps: usize,
    vocab_size: usize,
    num_classes: usize,
    charset: String,
    auto_crop: bool,
    auto_contrast: bool,
    denoise: bool,
    default_engine: String,
    ai_configured: bool,
    ai_provider: Option<String>,
    ai_model: Option<String>,
    hybrid_threshold: f32,
    workers: usize,
    arena_kb_per_worker: f64,
}

#[derive(Serialize)]
struct ErrorResp<'a> {
    ok: bool,
    error: &'a str,
}

struct ParsedHttpReq {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    keep_alive: bool,
}

/// Start the multi-threaded zero-allocation `ScratchArena` HTTP/1.1 API server in the background.
pub fn start_api_server_background(
    rec: Arc<Recognizer>,
    cfg: ApiConfig,
) -> Result<ApiServerHandle, String> {
    let listener = TcpListener::bind(&cfg.bind_addr)
        .map_err(|e| format!("failed to bind {}: {e}", cfg.bind_addr))?;
    let local_addr = listener.local_addr().map_err(|e| e.to_string())?;

    let num_workers = cfg.workers.max(1);
    let queue = Arc::new(ConnQueue::new());
    let metrics = Arc::new(ServerMetrics::new());
    let shared_cfg = Arc::new(cfg);

    let mut workers = Vec::with_capacity(num_workers);
    for idx in 0..num_workers {
        let q_clone = Arc::clone(&queue);
        let rec_clone = Arc::clone(&rec);
        let m_clone = Arc::clone(&metrics);
        let c_clone = Arc::clone(&shared_cfg);

        let handle = thread::Builder::new()
            .name(format!("ocr-api-worker-{idx}"))
            .spawn(move || {
                // Allocate ScratchArena & network buffer ONCE for the entire lifetime of this worker thread
                let mut arena = rec_clone.new_arena();
                let mut read_buf = Vec::with_capacity(64 * 1024);

                while let Some(mut stream) = q_clone.pop() {
                    let _ = stream.set_nodelay(true);
                    serve_connection(
                        &mut stream,
                        &rec_clone,
                        &mut arena,
                        &mut read_buf,
                        &c_clone,
                        &m_clone,
                        &q_clone,
                    );
                    if read_buf.capacity() > 512 * 1024 {
                        read_buf = Vec::with_capacity(64 * 1024);
                    }
                }
            })
            .map_err(|e| format!("failed spawning worker thread: {e}"))?;
        workers.push(handle);
    }

    let q_accept = Arc::clone(&queue);
    let accept_thread = thread::Builder::new()
        .name("ocr-api-acceptor".to_string())
        .spawn(move || {
            for incoming in listener.incoming() {
                if q_accept.stop.load(Ordering::Acquire) {
                    break;
                }
                if let Ok(stream) = incoming {
                    q_accept.push(stream);
                }
            }
        })
        .map_err(|e| format!("failed spawning accept thread: {e}"))?;

    Ok(ApiServerHandle {
        local_addr,
        queue,
        accept_thread: Some(accept_thread),
        workers,
    })
}

/// Start the API server and block the current thread indefinitely.
pub fn run_api_server_blocking(rec: Arc<Recognizer>, cfg: ApiConfig) -> Result<(), String> {
    let arena_kb = rec.new_arena().allocated_bytes() as f64 / 1024.0;
    let workers = cfg.workers.max(1);
    let ai_summary = match &cfg.vlm {
        Some(v) => format!("{:?}:{} (default_engine={:?}, threshold={:.2})", v.provider, v.model, cfg.default_engine, cfg.hybrid_threshold),
        None => "not configured (pass --ai-key or set GEMINI_API_KEY / .env)".to_string(),
    };
    let handle = start_api_server_background(Arc::clone(&rec), cfg)?;
    println!("=== captcha-i2t Hybrid Rust INT8 + Vision AI REST Server ===");
    println!("Listening      : http://{}", handle.local_addr);
    println!("Web Playground : http://{}/", handle.local_addr);
    println!(
        "Local Model    : {:?} | params={} | vocab={} chars | input={}x{} (auto_crop={})",
        rec.quant_mode,
        rec.fused_param_count(),
        rec.vocab.len(),
        rec.preprocess.img_w,
        rec.preprocess.img_h,
        rec.preprocess.auto_crop
    );
    println!("Vision AI Tier : {ai_summary}");
    println!(
        "Worker Pool    : {} threads | ScratchArena={:.1} KB/worker (total {:.2} MB, 0 allocs/req)",
        workers,
        arena_kb,
        (arena_kb * workers as f64) / 1024.0
    );
    println!("Endpoints      : GET / | GET /health | GET /v1/info | GET /metrics | POST /v1/ocr | POST /v1/ocr/batch");

    loop {
        thread::park();
    }
}

fn serve_connection(
    stream: &mut TcpStream,
    rec: &Recognizer,
    arena: &mut ScratchArena,
    read_buf: &mut Vec<u8>,
    cfg: &ApiConfig,
    metrics: &ServerMetrics,
    queue: &ConnQueue,
) {
    let first_timeout = Duration::from_millis(cfg.keep_alive_timeout_ms.max(500));
    let _ = stream.set_read_timeout(Some(first_timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    read_buf.clear();
    let mut leftover: Vec<u8> = Vec::new();

    loop {
        let req = match read_http_request(stream, read_buf, &mut leftover, cfg.max_body_bytes) {
            Ok(Some(r)) => r,
            Ok(None) => break, // clean EOF or idle keep-alive timeout
            Err((status, msg)) => {
                metrics.errors_total.fetch_add(1, Ordering::Relaxed);
                let body = serde_json::to_vec(&ErrorResp {
                    ok: false,
                    error: &msg,
                })
                .unwrap_or_default();
                let _ = write_http_response(stream, status, "application/json", &body, false);
                break;
            }
        };

        metrics.requests_total.fetch_add(1, Ordering::Relaxed);

        // If other connections are waiting in the queue, close after this response so no client starves
        let close_due_to_pressure =
            queue.pending.load(Ordering::Relaxed) > 0 || queue.stop.load(Ordering::Relaxed);
        let keep_alive = req.keep_alive && !close_due_to_pressure;

        let ok = dispatch_request(stream, &req, rec, arena, cfg, metrics, keep_alive);
        if !ok || !keep_alive {
            break;
        }

        // Shorter idle timeout for subsequent keep-alive requests
        let _ = stream.set_read_timeout(Some(Duration::from_millis(
            cfg.keep_alive_timeout_ms.min(2_500),
        )));
    }
}

fn dispatch_request(
    stream: &mut TcpStream,
    req: &ParsedHttpReq,
    rec: &Recognizer,
    arena: &mut ScratchArena,
    cfg: &ApiConfig,
    metrics: &ServerMetrics,
    keep_alive: bool,
) -> bool {
    if req.method == "OPTIONS" {
        return write_http_response(stream, "204 No Content", "text/plain", b"", keep_alive);
    }

    // Optional API-key protection (skips public /, /ui, and /health)
    if let Some(ref expected_key) = cfg.api_key {
        let is_public = matches!(req.path.as_str(), "/" | "/ui" | "/health");
        if !is_public {
            let auth_ok = req
                .headers
                .get("x-api-key")
                .map(|v| v == expected_key)
                .unwrap_or(false)
                || req
                    .headers
                    .get("authorization")
                    .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
                    .map(|v| v.trim() == expected_key)
                    .unwrap_or(false);
            if !auth_ok {
                metrics.errors_total.fetch_add(1, Ordering::Relaxed);
                let body = serde_json::to_vec(&ErrorResp {
                    ok: false,
                    error: "unauthorized: missing or invalid API key",
                })
                .unwrap_or_default();
                return write_http_response(
                    stream,
                    "401 Unauthorized",
                    "application/json",
                    &body,
                    keep_alive,
                );
            }
        }
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/ui") => write_http_response(
            stream,
            "200 OK",
            "text/html; charset=utf-8",
            PLAYGROUND_HTML.as_bytes(),
            keep_alive,
        ),

        ("GET", "/health") => {
            let imgs = metrics.images_total.load(Ordering::Relaxed);
            let us = metrics.infer_us_total.load(Ordering::Relaxed);
            let resp = HealthResp {
                ok: true,
                status: "healthy",
                uptime_sec: metrics.start_time.elapsed().as_secs_f64(),
                requests_total: metrics.requests_total.load(Ordering::Relaxed),
                images_total: imgs,
                errors_total: metrics.errors_total.load(Ordering::Relaxed),
                avg_infer_us: if imgs > 0 {
                    (us as f64) / (imgs as f64)
                } else {
                    0.0
                },
            };
            let body = serde_json::to_vec(&resp).unwrap_or_default();
            write_http_response(stream, "200 OK", "application/json", &body, keep_alive)
        }

        ("GET", "/v1/info") | ("GET", "/info") => {
            let charset: String = rec.vocab.chars().iter().collect();
            let resp = ModelInfoResp {
                ok: true,
                quant_mode: format!("{:?}", rec.quant_mode),
                fused_params: rec.fused_param_count(),
                img_h: rec.preprocess.img_h,
                img_w: rec.preprocess.img_w,
                t_steps: rec.preprocess.img_w / 4,
                vocab_size: rec.vocab.len(),
                num_classes: rec.vocab.num_classes(),
                charset,
                auto_crop: rec.preprocess.auto_crop,
                auto_contrast: rec.preprocess.auto_contrast,
                denoise: rec.preprocess.denoise,
                default_engine: format!("{:?}", cfg.default_engine).to_ascii_lowercase(),
                ai_configured: cfg.vlm.is_some(),
                ai_provider: cfg
                    .vlm
                    .as_ref()
                    .map(|v| format!("{:?}", v.provider).to_ascii_lowercase()),
                ai_model: cfg.vlm.as_ref().map(|v| v.model.clone()),
                hybrid_threshold: cfg.hybrid_threshold,
                workers: cfg.workers.max(1),
                arena_kb_per_worker: arena.allocated_bytes() as f64 / 1024.0,
            };
            let body = serde_json::to_vec(&resp).unwrap_or_default();
            write_http_response(stream, "200 OK", "application/json", &body, keep_alive)
        }

        ("GET", "/metrics") => {
            let text = format!(
                "# TYPE captcha_i2t_requests_total counter\ncaptcha_i2t_requests_total {}\n\
                 # TYPE captcha_i2t_images_total counter\ncaptcha_i2t_images_total {}\n\
                 # TYPE captcha_i2t_errors_total counter\ncaptcha_i2t_errors_total {}\n\
                 # TYPE captcha_i2t_infer_microseconds_total counter\ncaptcha_i2t_infer_microseconds_total {}\n",
                metrics.requests_total.load(Ordering::Relaxed),
                metrics.images_total.load(Ordering::Relaxed),
                metrics.errors_total.load(Ordering::Relaxed),
                metrics.infer_us_total.load(Ordering::Relaxed),
            );
            write_http_response(
                stream,
                "200 OK",
                "text/plain; version=0.0.4",
                text.as_bytes(),
                keep_alive,
            )
        }

        ("POST", "/v1/ocr")
        | ("POST", "/ocr")
        | ("POST", "/predict")
        | ("POST", "/v1/predict") => handle_single_ocr(stream, req, rec, arena, cfg, metrics, keep_alive),

        ("POST", "/v1/ocr/batch")
        | ("POST", "/ocr/batch")
        | ("POST", "/v1/predict/batch") => handle_batch_ocr(stream, req, rec, cfg, metrics, keep_alive),

        _ => {
            metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            let body = serde_json::to_vec(&ErrorResp {
                ok: false,
                error: "not found: valid endpoints are GET /, GET /health, GET /v1/info, POST /v1/ocr, POST /v1/ocr/batch",
            })
            .unwrap_or_default();
            write_http_response(stream, "404 Not Found", "application/json", &body, keep_alive)
        }
    }
}

fn handle_single_ocr(
    stream: &mut TcpStream,
    req: &ParsedHttpReq,
    rec: &Recognizer,
    arena: &mut ScratchArena,
    cfg: &ApiConfig,
    metrics: &ServerMetrics,
    keep_alive: bool,
) -> bool {
    let t0 = Instant::now();
    let ctype = req
        .headers
        .get("content-type")
        .map(|s| s.as_str())
        .unwrap_or("");
    let ctype_lower = ctype.to_ascii_lowercase();

    let mut beam_opt: Option<usize> = req.query.get("beam").and_then(|v| v.parse().ok());
    let mut whitelist_opt: Option<String> = req.query.get("whitelist").cloned();
    let mut engine_opt: Option<String> = req.query.get("engine").cloned();
    let mut thresh_opt: Option<f32> = req.query.get("threshold").and_then(|v| v.parse().ok());
    let mut ai_provider_opt: Option<String> = req.query.get("ai_provider").cloned();
    let mut ai_model_opt: Option<String> = req.query.get("ai_model").cloned();
    let mut ai_key_opt: Option<String> = req.query.get("ai_key").cloned();
    let mut ai_base_url_opt: Option<String> = req.query.get("ai_base_url").cloned();
    let mut raw_img_bytes: Option<Vec<u8>> = None;

    let parse_res: Result<(), String> = if ctype_lower.starts_with("application/json") {
        match serde_json::from_slice::<SingleOcrJsonReq>(&req.body) {
            Ok(jr) => {
                if jr.beam.is_some() { beam_opt = jr.beam; }
                if jr.whitelist.is_some() { whitelist_opt = jr.whitelist; }
                if jr.engine.is_some() { engine_opt = jr.engine; }
                if jr.threshold.is_some() { thresh_opt = jr.threshold; }
                if jr.ai_provider.is_some() { ai_provider_opt = jr.ai_provider; }
                if jr.ai_model.is_some() { ai_model_opt = jr.ai_model; }
                if jr.ai_key.is_some() { ai_key_opt = jr.ai_key; }
                if jr.ai_base_url.is_some() { ai_base_url_opt = jr.ai_base_url; }
                let b64 = jr
                    .image
                    .or(jr.base64)
                    .or(jr.img)
                    .or(jr.data)
                    .ok_or_else(|| "missing 'image' or 'base64' field in JSON body".to_string());
                match b64.and_then(|s| decode_base64_bytes(&s)) {
                    Ok(bytes) => {
                        raw_img_bytes = Some(bytes);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(format!("invalid JSON payload: {e}")),
        }
    } else if ctype_lower.starts_with("multipart/form-data") {
        match extract_multipart_boundary(ctype) {
            Some(boundary) => match parse_multipart_ocr(&req.body, &boundary) {
                Ok(mp) => {
                    if mp.beam.is_some() { beam_opt = mp.beam; }
                    if mp.whitelist.is_some() { whitelist_opt = mp.whitelist; }
                    if mp.engine.is_some() { engine_opt = mp.engine; }
                    if mp.threshold.is_some() { thresh_opt = mp.threshold; }
                    if mp.ai_provider.is_some() { ai_provider_opt = mp.ai_provider; }
                    if mp.ai_model.is_some() { ai_model_opt = mp.ai_model; }
                    if mp.ai_key.is_some() { ai_key_opt = mp.ai_key; }
                    if mp.ai_base_url.is_some() { ai_base_url_opt = mp.ai_base_url; }
                    if let Some(bytes) = mp.img_bytes {
                        raw_img_bytes = Some(bytes);
                        Ok(())
                    } else if let Some(b64) = mp.b64_str {
                        match decode_base64_bytes(&b64) {
                            Ok(bytes) => {
                                raw_img_bytes = Some(bytes);
                                Ok(())
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        Err("multipart form missing image file or 'base64' field".to_string())
                    }
                }
                Err(e) => Err(e),
            },
            None => Err("multipart/form-data missing boundary parameter".to_string()),
        }
    } else if ctype_lower.starts_with("application/x-www-form-urlencoded") {
        let form = parse_query_str(&String::from_utf8_lossy(&req.body));
        if let Some(b) = form.get("beam").and_then(|v| v.parse().ok()) {
            beam_opt = Some(b);
        }
        if let Some(w) = form.get("whitelist") {
            whitelist_opt = Some(w.clone());
        }
        if let Some(eng) = form.get("engine") {
            engine_opt = Some(eng.clone());
        }
        if let Some(b64) = form
            .get("image")
            .or_else(|| form.get("base64"))
            .or_else(|| form.get("img"))
        {
            match decode_base64_bytes(b64) {
                Ok(bytes) => {
                    raw_img_bytes = Some(bytes);
                    Ok(())
                }
                Err(e) => Err(e),
            }
        } else {
            Err("form body missing 'image' or 'base64' parameter".to_string())
        }
    } else if !req.body.is_empty() {
        if req.body.starts_with(b"\x89PNG") || req.body.starts_with(b"\xFF\xD8\xFF") {
            raw_img_bytes = Some(req.body.clone());
            Ok(())
        } else if req.body.starts_with(b"{") {
            match serde_json::from_slice::<SingleOcrJsonReq>(&req.body) {
                Ok(jr) => {
                    if jr.beam.is_some() { beam_opt = jr.beam; }
                    if jr.whitelist.is_some() { whitelist_opt = jr.whitelist; }
                    if jr.engine.is_some() { engine_opt = jr.engine; }
                    if jr.threshold.is_some() { thresh_opt = jr.threshold; }
                    if jr.ai_provider.is_some() { ai_provider_opt = jr.ai_provider; }
                    if jr.ai_model.is_some() { ai_model_opt = jr.ai_model; }
                    if jr.ai_key.is_some() { ai_key_opt = jr.ai_key; }
                    if jr.ai_base_url.is_some() { ai_base_url_opt = jr.ai_base_url; }
                    jr.image
                        .or(jr.base64)
                        .or(jr.img)
                        .or(jr.data)
                        .ok_or_else(|| "missing 'image' field".to_string())
                        .and_then(|s| decode_base64_bytes(&s))
                        .map(|b| raw_img_bytes = Some(b))
                }
                Err(e) => Err(format!("invalid JSON: {e}")),
            }
        } else {
            if load_gray_bytes(&req.body).is_ok() {
                raw_img_bytes = Some(req.body.clone());
                Ok(())
            } else {
                decode_base64_bytes(&String::from_utf8_lossy(&req.body))
                    .map(|b| raw_img_bytes = Some(b))
            }
        }
    } else {
        Err("empty request body".to_string())
    };

    if let Err(msg) = parse_res {
        metrics.errors_total.fetch_add(1, Ordering::Relaxed);
        let body = serde_json::to_vec(&ErrorResp {
            ok: false,
            error: &msg,
        })
        .unwrap_or_default();
        return write_http_response(
            stream,
            "400 Bad Request",
            "application/json",
            &body,
            keep_alive,
        );
    }

    let img_bytes = raw_img_bytes.unwrap();
    let req_vlm = if ai_provider_opt.as_deref().filter(|s| !s.is_empty()).is_some()
        || ai_key_opt.as_deref().filter(|s| !s.is_empty()).is_some()
        || ai_base_url_opt.as_deref().filter(|s| !s.is_empty()).is_some()
    {
        VlmConfig::from_env_or_args(
            ai_provider_opt.as_deref(),
            ai_model_opt.as_deref(),
            ai_key_opt.as_deref(),
            ai_base_url_opt.as_deref(),
        )
        .or_else(|| cfg.vlm.clone())
    } else {
        cfg.vlm.clone()
    };

    let engine_mode = match engine_opt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(OcrEngineMode::from_str_loose)
    {
        Some(Ok(m)) => m,
        Some(Err(msg)) => {
            metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            let body = serde_json::to_vec(&ErrorResp {
                ok: false,
                error: &msg,
            })
            .unwrap_or_default();
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                &body,
                keep_alive,
            );
        }
        None => {
            if req_vlm.is_some() && cfg.default_engine == OcrEngineMode::Local {
                OcrEngineMode::Hybrid
            } else {
                cfg.default_engine
            }
        }
    };

    let beam = beam_opt.unwrap_or(cfg.default_beam);
    let (decode, mode_label) = if beam >= 2 {
        (
            DecodeMode::BeamSearch { beam_width: beam },
            format!("beam:{beam}"),
        )
    } else {
        (DecodeMode::Greedy, "greedy".to_string())
    };
    let wl_clean = whitelist_opt.as_deref().filter(|s| !s.trim().is_empty());

    // Direct Zero-Shot Vision AI mode
    if engine_mode == OcrEngineMode::Ai {
        let Some(ref vlm_cfg) = req_vlm else {
            metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            let body = serde_json::to_vec(&ErrorResp {
                ok: false,
                error: "AI mode requested, but no AI provider/key configured (pass ai_provider/ai_key or set GEMINI_API_KEY / OPENAI_API_KEY / OLLAMA_MODEL)",
            })
            .unwrap_or_default();
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                &body,
                keep_alive,
            );
        };
        match recognize_with_vlm(&img_bytes, vlm_cfg, wl_clean) {
            Ok(text) => {
                if let Some(ref dir) = cfg.auto_collect_dir {
                    save_auto_collected_sample(dir, &text, &img_bytes);
                }
                let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
                metrics.images_total.fetch_add(1, Ordering::Relaxed);
                metrics
                    .infer_us_total
                    .fetch_add(elapsed_us as u64, Ordering::Relaxed);
                let resp = SingleOcrResp {
                    ok: true,
                    text,
                    confidence: 0.99,
                    engine_used: format!("ai:{:?}:{}", vlm_cfg.provider, vlm_cfg.model)
                        .to_ascii_lowercase(),
                    decode_mode: "vlm-zero-shot".to_string(),
                    latency_us: elapsed_us,
                };
                let body = serde_json::to_vec(&resp).unwrap_or_default();
                return write_http_response(stream, "200 OK", "application/json", &body, keep_alive);
            }
            Err(msg) => {
                metrics.errors_total.fetch_add(1, Ordering::Relaxed);
                let body = serde_json::to_vec(&ErrorResp {
                    ok: false,
                    error: &msg,
                })
                .unwrap_or_default();
                return write_http_response(
                    stream,
                    "502 Bad Gateway",
                    "application/json",
                    &body,
                    keep_alive,
                );
            }
        }
    }

    // Decode grayscale frame for Tier-1 Local INT8 engine
    let frame = match load_gray_bytes(&img_bytes) {
        Ok(f) => f,
        Err(msg) => {
            metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            let body = serde_json::to_vec(&ErrorResp {
                ok: false,
                error: &msg,
            })
            .unwrap_or_default();
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                &body,
                keep_alive,
            );
        }
    };

    let mask = wl_clean.map(|w| rec.vocab.build_whitelist_mask(w));
    let mut pred: Prediction = rec.predict_frame(&frame, arena, decode, mask.as_deref());
    let mut engine_used = format!("local:{:?}", rec.quant_mode).to_ascii_lowercase();

    // Smart Hybrid Cascade Escalation to Tier-2 Vision AI
    if engine_mode == OcrEngineMode::Hybrid {
        let thresh = thresh_opt.unwrap_or(cfg.hybrid_threshold);
        let wl_has_oov = wl_clean
            .map(|w| w.chars().any(|ch| rec.vocab.char_to_idx(ch).is_none()))
            .unwrap_or(false);
        let needs_escalation =
            pred.text.chars().count() < 3 || pred.confidence < thresh || wl_has_oov;

        if needs_escalation {
            if let Some(ref vlm_cfg) = req_vlm {
                if let Ok(ai_text) = recognize_with_vlm(&img_bytes, vlm_cfg, wl_clean) {
                    if !ai_text.is_empty() {
                        if let Some(ref dir) = cfg.auto_collect_dir {
                            save_auto_collected_sample(dir, &ai_text, &img_bytes);
                        }
                        pred = Prediction {
                            text: ai_text,
                            confidence: 0.99,
                        };
                        engine_used =
                            format!("hybrid->ai:{:?}:{}", vlm_cfg.provider, vlm_cfg.model)
                                .to_ascii_lowercase();
                    }
                }
            }
        }
    }

    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;

    metrics.images_total.fetch_add(1, Ordering::Relaxed);
    metrics
        .infer_us_total
        .fetch_add(elapsed_us as u64, Ordering::Relaxed);

    let resp = SingleOcrResp {
        ok: true,
        text: pred.text,
        confidence: pred.confidence,
        engine_used,
        decode_mode: mode_label,
        latency_us: elapsed_us,
    };
    let body = serde_json::to_vec(&resp).unwrap_or_default();
    write_http_response(stream, "200 OK", "application/json", &body, keep_alive)
}

fn handle_batch_ocr(
    stream: &mut TcpStream,
    req: &ParsedHttpReq,
    rec: &Recognizer,
    cfg: &ApiConfig,
    metrics: &ServerMetrics,
    keep_alive: bool,
) -> bool {
    let t0 = Instant::now();
    let batch_req: BatchOcrJsonReq = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            let msg = format!("invalid batch JSON payload: {e}");
            let body = serde_json::to_vec(&ErrorResp {
                ok: false,
                error: &msg,
            })
            .unwrap_or_default();
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                &body,
                keep_alive,
            );
        }
    };

    if batch_req.images.is_empty() {
        let resp = BatchOcrResp {
            ok: true,
            count: 0,
            results: Vec::new(),
            decode_mode: "greedy".to_string(),
            latency_ms: 0.0,
        };
        let body = serde_json::to_vec(&resp).unwrap_or_default();
        return write_http_response(stream, "200 OK", "application/json", &body, keep_alive);
    }

    let decoded_frames: Result<Vec<GrayFrame>, String> = batch_req
        .images
        .par_iter()
        .enumerate()
        .map(|(idx, b64)| {
            load_gray_base64(b64).map_err(|e| format!("image[{idx}] decode error: {e}"))
        })
        .collect();

    let frames = match decoded_frames {
        Ok(f) => f,
        Err(msg) => {
            metrics.errors_total.fetch_add(1, Ordering::Relaxed);
            let body = serde_json::to_vec(&ErrorResp {
                ok: false,
                error: &msg,
            })
            .unwrap_or_default();
            return write_http_response(
                stream,
                "400 Bad Request",
                "application/json",
                &body,
                keep_alive,
            );
        }
    };

    let beam = batch_req.beam.unwrap_or(cfg.default_beam);
    let (decode, mode_label) = if beam >= 2 {
        (
            DecodeMode::BeamSearch { beam_width: beam },
            format!("beam:{beam}"),
        )
    } else {
        (DecodeMode::Greedy, "greedy".to_string())
    };
    let mask = batch_req
        .whitelist
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|w| rec.vocab.build_whitelist_mask(w));

    let preds = rec.predict_frames_parallel(&frames, decode, mask.as_deref());
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;

    metrics
        .images_total
        .fetch_add(preds.len() as u64, Ordering::Relaxed);
    metrics
        .infer_us_total
        .fetch_add(elapsed_us as u64, Ordering::Relaxed);

    let results: Vec<BatchItemResp> = preds
        .into_iter()
        .enumerate()
        .map(|(index, p)| BatchItemResp {
            index,
            text: p.text,
            confidence: p.confidence,
        })
        .collect();

    let resp = BatchOcrResp {
        ok: true,
        count: results.len(),
        results,
        decode_mode: mode_label,
        latency_ms: elapsed_us / 1000.0,
    };
    let body = serde_json::to_vec(&resp).unwrap_or_default();
    write_http_response(stream, "200 OK", "application/json", &body, keep_alive)
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) -> bool {
    let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: {conn_hdr}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n\r\n",
        body.len()
    );
    if stream.write_all(header.as_bytes()).is_err() {
        return false;
    }
    if !body.is_empty() && stream.write_all(body).is_err() {
        return false;
    }
    true
}

fn read_http_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    leftover: &mut Vec<u8>,
    max_body_bytes: usize,
) -> Result<Option<ParsedHttpReq>, (&'static str, String)> {
    buf.clear();
    if !leftover.is_empty() {
        buf.extend_from_slice(leftover);
        leftover.clear();
    }

    let mut tmp = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = find_subslice(buf, b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 16 * 1024 {
            return Err((
                "431 Request Header Fields Too Large",
                "HTTP headers exceed 16 KB limit".to_string(),
            ));
        }
        match stream.read(&mut tmp) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(None);
                } else {
                    return Err((
                        "400 Bad Request",
                        "unexpected EOF while reading HTTP headers".to_string(),
                    ));
                }
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::ConnectionAborted
                ) =>
            {
                if buf.is_empty() {
                    return Ok(None);
                } else {
                    return Err(("408 Request Timeout", "header read timed out".to_string()));
                }
            }
            Err(e) => return Err(("400 Bad Request", format!("socket read error: {e}"))),
        }
    };

    let header_text = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| ("400 Bad Request", "non-UTF8 HTTP header".to_string()))?;
    let mut lines = header_text.split("\r\n");
    let req_line = lines
        .next()
        .ok_or(("400 Bad Request", "empty request line".to_string()))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or(("400 Bad Request", "missing HTTP method".to_string()))?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .ok_or(("400 Bad Request", "missing request URI".to_string()))?;
    let http_ver = parts.next().unwrap_or("HTTP/1.1");

    let (path_raw, query_raw) = match raw_target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_target, ""),
    };
    let path = if path_raw.len() > 1 {
        path_raw.trim_end_matches('/').to_string()
    } else {
        path_raw.to_string()
    };
    let query = parse_query_str(query_raw);

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    // Immediate 100 Continue support so `curl -F` never stalls waiting 1 second
    if let Some(exp) = headers.get("expect") {
        if exp.eq_ignore_ascii_case("100-continue") {
            let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
    }

    let default_ka = !http_ver.eq_ignore_ascii_case("HTTP/1.0");
    let keep_alive = match headers.get("connection").map(|s| s.to_ascii_lowercase()) {
        Some(ref c) if c.contains("close") => false,
        Some(ref c) if c.contains("keep-alive") => true,
        _ => default_ka,
    };

    let body_start = header_end + 4;
    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let body = if is_chunked {
        read_chunked_body(stream, buf, body_start, leftover, max_body_bytes)?
    } else {
        let content_len = match headers.get("content-length") {
            Some(v) => v
                .parse::<usize>()
                .map_err(|_| ("400 Bad Request", "invalid Content-Length".to_string()))?,
            None => 0,
        };
        if content_len > max_body_bytes {
            return Err((
                "413 Payload Too Large",
                format!("Content-Length {content_len} exceeds limit {max_body_bytes}"),
            ));
        }
        let total_needed = body_start + content_len;
        while buf.len() < total_needed {
            match stream.read(&mut tmp) {
                Ok(0) => {
                    return Err((
                        "400 Bad Request",
                        "unexpected EOF reading request body".to_string(),
                    ))
                }
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e) => return Err(("408 Request Timeout", format!("body read failed: {e}"))),
            }
        }
        if buf.len() > total_needed {
            leftover.extend_from_slice(&buf[total_needed..]);
        }
        buf[body_start..total_needed].to_vec()
    };

    Ok(Some(ParsedHttpReq {
        method,
        path,
        query,
        headers,
        body,
        keep_alive,
    }))
}

fn read_chunked_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    mut cursor: usize,
    leftover: &mut Vec<u8>,
    max_body_bytes: usize,
) -> Result<Vec<u8>, (&'static str, String)> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 8192];

    loop {
        let line_end = loop {
            if let Some(rel) = find_subslice(&buf[cursor..], b"\r\n") {
                break cursor + rel;
            }
            match stream.read(&mut tmp) {
                Ok(0) => {
                    return Err((
                        "400 Bad Request",
                        "unexpected EOF in chunk header".to_string(),
                    ))
                }
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e) => return Err(("408 Request Timeout", format!("chunk read error: {e}"))),
            }
        };

        let size_line = std::str::from_utf8(&buf[cursor..line_end])
            .map_err(|_| ("400 Bad Request", "invalid chunk size header".to_string()))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| ("400 Bad Request", "malformed hex chunk size".to_string()))?;
        cursor = line_end + 2;

        if chunk_size == 0 {
            // Consume trailing \r\n after 0-chunk
            while buf.len() < cursor + 2 {
                match stream.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => buf.extend_from_slice(&tmp[..n]),
                    Err(_) => break,
                }
            }
            if buf.len() >= cursor + 2 {
                cursor += 2;
            }
            if buf.len() > cursor {
                leftover.extend_from_slice(&buf[cursor..]);
            }
            break;
        }

        if out.len() + chunk_size > max_body_bytes {
            return Err((
                "413 Payload Too Large",
                "chunked body exceeds max_body_bytes".to_string(),
            ));
        }

        while buf.len() < cursor + chunk_size + 2 {
            match stream.read(&mut tmp) {
                Ok(0) => {
                    return Err((
                        "400 Bad Request",
                        "unexpected EOF in chunk payload".to_string(),
                    ))
                }
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e) => return Err(("408 Request Timeout", format!("chunk data error: {e}"))),
            }
        }
        out.extend_from_slice(&buf[cursor..cursor + chunk_size]);
        cursor += chunk_size + 2;
    }

    Ok(out)
}

#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse_query_str(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';').skip(1) {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                return Some(v.trim().trim_matches('"').to_string());
            }
        }
    }
    None
}

#[derive(Default)]
pub struct MultipartOcrFields {
    pub img_bytes: Option<Vec<u8>>,
    pub b64_str: Option<String>,
    pub beam: Option<usize>,
    pub whitelist: Option<String>,
    pub engine: Option<String>,
    pub threshold: Option<f32>,
    pub ai_provider: Option<String>,
    pub ai_model: Option<String>,
    pub ai_key: Option<String>,
    pub ai_base_url: Option<String>,
}

/// Pure-Rust RFC 2046 `multipart/form-data` extractor including Hybrid Vision AI options.
pub fn parse_multipart_ocr(body: &[u8], boundary: &str) -> Result<MultipartOcrFields, String> {
    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();

    let mut positions = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = find_subslice(&body[search_from..], delim_bytes) {
        let pos = search_from + rel;
        positions.push(pos);
        search_from = pos + delim_bytes.len();
    }
    if positions.len() < 2 {
        return Err("malformed multipart body: missing boundary delimiters".to_string());
    }

    let mut out = MultipartOcrFields::default();

    for win in positions.windows(2) {
        let start = win[0] + delim_bytes.len();
        let end = win[1];
        if start >= end {
            continue;
        }
        let mut part = &body[start..end];
        if part.starts_with(b"--") {
            break;
        }
        if part.starts_with(b"\r\n") {
            part = &part[2..];
        }
        if part.ends_with(b"\r\n") {
            part = &part[..part.len() - 2];
        }

        let Some(hdr_end) = find_subslice(part, b"\r\n\r\n") else {
            continue;
        };
        let hdr_str = String::from_utf8_lossy(&part[..hdr_end]);
        let content = &part[hdr_end + 4..];

        let mut field_name = String::new();
        let mut has_filename = false;
        let mut is_image_ct = false;

        for line in hdr_str.split("\r\n") {
            let lower = line.to_ascii_lowercase();
            if lower.starts_with("content-disposition:") {
                for seg in line.split(';') {
                    let st = seg.trim();
                    if let Some((k, v)) = st.split_once('=') {
                        let key = k.trim().to_ascii_lowercase();
                        let val = v.trim().trim_matches('"');
                        if key == "name" {
                            field_name = val.to_ascii_lowercase();
                        } else if key == "filename" && !val.is_empty() {
                            has_filename = true;
                        }
                    }
                }
            } else if lower.starts_with("content-type:") && lower.contains("image/") {
                is_image_ct = true;
            }
        }

        let text_val = || String::from_utf8_lossy(content).trim().to_string();
        if has_filename
            || is_image_ct
            || matches!(field_name.as_str(), "file" | "image" | "img")
        {
            if !content.is_empty() {
                out.img_bytes = Some(content.to_vec());
            }
        } else {
            match field_name.as_str() {
                "base64" => out.b64_str = Some(text_val()),
                "beam" => out.beam = text_val().parse().ok(),
                "whitelist" => out.whitelist = Some(text_val()),
                "engine" => out.engine = Some(text_val()),
                "threshold" => out.threshold = text_val().parse().ok(),
                "ai_provider" => out.ai_provider = Some(text_val()),
                "ai_model" => out.ai_model = Some(text_val()),
                "ai_key" => out.ai_key = Some(text_val()),
                "ai_base_url" => out.ai_base_url = Some(text_val()),
                _ => {}
            }
        }
    }

    Ok(out)
}

const PLAYGROUND_HTML: &str = r#"<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Captcha-I2T — Hybrid Rust + Vision AI OCR</title>
<style>
  body{font-family:system-ui,-apple-system,sans-serif;background:#0d1117;color:#e6edf3;max-width:780px;margin:28px auto;padding:0 18px}
  h1{font-size:1.35rem;margin-bottom:4px}
  .sub{color:#8b949e;font-size:.88rem;margin-bottom:12px}
  .badge{display:inline-block;background:#1f2937;border:1px solid #30363d;border-radius:6px;padding:6px 10px;font-size:.8rem;color:#9ca3af;margin-bottom:14px;word-break:break-all}
  .badge b{color:#58a6ff}
  .card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px 18px;margin-bottom:14px}
  label{display:block;font-size:.83rem;color:#8b949e;margin-bottom:5px}
  input[type=file],input[type=text],input[type=password],input[type=number],select{width:100%;box-sizing:border-box;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:8px 10px;margin-bottom:10px}
  .chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}
  .chip{background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:99px;padding:4px 10px;font-size:.78rem;cursor:pointer}
  .chip:hover{border-color:#58a6ff;color:#fff}
  .row{display:flex;gap:10px;flex-wrap:wrap}
  .row>div{flex:1;min-width:160px}
  details{margin-bottom:10px;border:1px solid #30363d;border-radius:8px;padding:8px 12px;background:#0d1117}
  summary{cursor:pointer;font-size:.85rem;color:#58a6ff;font-weight:600}
  button.primary{background:#238636;color:#fff;border:none;border-radius:6px;padding:9px 18px;font-weight:600;cursor:pointer}
  button.primary:hover{background:#2ea043}
  pre{background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:12px;overflow-x:auto;font-size:.86rem;margin:0}
  #preview{max-height:76px;border-radius:4px;background:#fff;padding:4px;display:none;margin-bottom:12px}
</style>
</head>
<body>
  <h1>Captcha-I2T — Hybrid Rust INT8 + Vision AI OCR</h1>
  <div class="sub">Tier 1: Local RepSVTR-INT8 (~1.4 ms) &rarr; Tier 2: Zero-Shot Vision AI (Gemini / OpenAI / Ollama)</div>
  <div class="badge" id="minfo">Đang tải thông tin mô hình...</div>
  <div class="card" id="dropzone">
    <label>Ảnh kiểm thử (PNG / JPEG — Chọn tệp, kéo thả hoặc nhấn Ctrl+V dán ảnh)</label>
    <input type="file" id="file" accept="image/*">
    <img id="preview" alt="preview">
    <div class="row">
      <div>
        <label>Chế độ Engine</label>
        <select id="engine">
          <option value="hybrid">Hybrid (Local 1.4ms &rarr; AI nếu khó)</option>
          <option value="local">Chỉ Local Rust INT8 (Offline ~1.4ms)</option>
          <option value="ai">Chỉ Vision AI (Zero-Shot, không cần train)</option>
        </select>
      </div>
      <div>
        <label>Beam Width (Local CTC)</label>
        <input type="number" id="beam" value="5" min="0" max="20">
      </div>
      <div>
        <label>Ngưỡng Hybrid (&lt; ngưỡng sẽ gọi AI)</label>
        <input type="number" id="thresh" value="0.93" step="0.02" min="0" max="1">
      </div>
    </div>
    <label>Whitelist ký tự (tùy chọn)</label>
    <input type="text" id="wl" placeholder="Để trống = nhận toàn bộ chữ + số">
    <div class="chips">
      <span class="chip" onclick="setWl('')">Tất cả (Mặc định)</span>
      <span class="chip" onclick="setWl('0123456789')">Chỉ số (0-9)</span>
      <span class="chip" onclick="setWl('0123456789abcdef')">Hex (0-9a-f)</span>
      <span class="chip" onclick="setWl('abcdefghijklmnopqrstuvwxyz')">Chỉ chữ thường (a-z)</span>
    </div>
    <details id="aidet">
      <summary>Cấu hình Vision AI (Gemini / OpenAI / OpenRouter / Groq / Local Ollama — lưu trên trình duyệt)</summary>
      <div class="row" style="margin-top:10px">
        <div>
          <label>AI Provider</label>
          <select id="ai_provider">
            <option value="gemini">Google Gemini Vision</option>
            <option value="openai">OpenAI / OpenRouter / Groq / vLLM</option>
            <option value="ollama">Local Ollama (Offline miễn phí)</option>
          </select>
        </div>
        <div>
          <label>AI Model</label>
          <input type="text" id="ai_model" placeholder="gemini-3.5-flash-lite / gpt-4o-mini / qwen2.5vl:3b">
        </div>
      </div>
      <div class="row">
        <div>
          <label>API Key (lưu tại localStorage trình duyệt; để trống nếu Server đã nạp sẵn hoặc dùng Ollama)</label>
          <input type="password" id="ai_key" placeholder="AIza... hoặc sk-...">
        </div>
        <div>
          <label>Custom Base URL (tùy chọn: OpenRouter / Groq / Ollama)</label>
          <input type="text" id="ai_base_url" placeholder="https://openrouter.ai/api/v1">
        </div>
      </div>
    </details>
    <button class="primary" id="btn">Nhận dạng ngay (POST /v1/ocr)</button>
  </div>
  <div class="card">
    <label>Kết quả JSON</label>
    <pre id="out">Chưa gửi yêu cầu.</pre>
  </div>
<script>
let activeBlob = null;
const fileEl = document.getElementById('file');
const prevEl = document.getElementById('preview');
const wlEl = document.getElementById('wl');
const fields = ['ai_provider','ai_model','ai_key','ai_base_url'];
fields.forEach(id => {
  const el = document.getElementById(id);
  const saved = localStorage.getItem('ci2t_' + id);
  if (saved) el.value = saved;
  el.onchange = () => localStorage.setItem('ci2t_' + id, el.value.trim());
});
function setWl(v){ wlEl.value = v; }
function setFile(f){
  if(!f) return;
  activeBlob = f;
  prevEl.src = URL.createObjectURL(f);
  prevEl.style.display = 'block';
}
fileEl.onchange = () => setFile(fileEl.files[0]);
window.addEventListener('paste', e => {
  for (const item of (e.clipboardData?.items || [])) {
    if (item.type.startsWith('image/')) { setFile(item.getAsFile()); break; }
  }
});
const dz = document.getElementById('dropzone');
dz.ondragover = e => e.preventDefault();
dz.ondrop = e => { e.preventDefault(); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); };

fetch('/v1/info').then(r=>r.json()).then(j=>{
  if(j.ok){
    const aiTag = j.ai_configured ? `AI=<b>${j.ai_provider}:${j.ai_model}</b>` : `AI=<b>cấu hình tại UI/env</b>`;
    document.getElementById('minfo').innerHTML =
      `Local: <b>${j.quant_mode}</b> (${j.fused_params.toLocaleString()} params, auto_crop=<b>${j.auto_crop}</b>) | ${aiTag} | Local Vocab (<b>${j.vocab_size}</b>): <code>${j.charset}</code>`;
  }
}).catch(()=>{});

document.getElementById('btn').onclick = async () => {
  const f = activeBlob || fileEl.files[0];
  const out = document.getElementById('out');
  if (!f) { out.textContent = 'Vui lòng chọn hoặc dán 1 file ảnh.'; return; }
  out.textContent = 'Đang xử lý...';
  const fd = new FormData();
  fd.append('file', f, f.name || 'paste.png');
  fd.append('engine', document.getElementById('engine').value);
  fd.append('beam', document.getElementById('beam').value || '0');
  fd.append('threshold', document.getElementById('thresh').value || '0.90');
  const wl = wlEl.value.trim();
  if (wl) fd.append('whitelist', wl);
  fields.forEach(id => {
    const v = document.getElementById(id).value.trim();
    if (v) fd.append(id, v);
  });
  const t0 = performance.now();
  const r = await fetch('/v1/ocr', { method: 'POST', body: fd });
  const j = await r.json();
  out.textContent = JSON.stringify(j, null, 2) + `\n// Round-trip trình duyệt: ${(performance.now()-t0).toFixed(2)} ms`;
};
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::QuantMode;
    use crate::model::{ArchPreset, OcrTrainModel};
    use crate::preprocess::{decode_base64_bytes, PreprocessConfig};
    use crate::synth::{render_synthetic_captcha, SynthConfig};
    use crate::vocab::Vocab;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn encode_test_base64(bytes: &[u8]) -> String {
        const LUT: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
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

    fn raw_http_call(addr: SocketAddr, req_bytes: &[u8]) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req_bytes).unwrap();
        let mut resp = Vec::new();
        s.read_to_end(&mut resp).unwrap();
        let text = String::from_utf8_lossy(&resp).into_owned();
        let first_line = text.lines().next().unwrap_or("");
        let code: u16 = first_line
            .split_whitespace()
            .nth(1)
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let body = text.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
        (code, body)
    }

    #[test]
    fn test_live_http_api_json_multipart_raw_batch_and_auth() {
        let model = OcrTrainModel::new(
            ArchPreset::Nano,
            PreprocessConfig::default(),
            Vocab::digits10(),
            5,
            42,
        );
        let rec = Arc::new(Recognizer::from_trained(&model, QuantMode::Int8));
        let cfg = ApiConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            workers: 2,
            default_beam: 0,
            max_body_bytes: 2 * 1024 * 1024,
            keep_alive_timeout_ms: 1000,
            api_key: Some("secret123".to_string()),
            ..ApiConfig::default()
        };

        let server = start_api_server_background(rec, cfg).unwrap();
        let addr = server.local_addr;

        // Synthesize a valid PNG buffer in memory
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let img = render_synthetic_captcha("1234", &SynthConfig::default(), None, &mut rng);
        let mut png_bytes: Vec<u8> = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
        let b64 = encode_test_base64(&png_bytes);
        assert_eq!(decode_base64_bytes(&b64).unwrap(), png_bytes);

        // 1. Public /health without API key -> 200 OK
        let (code, body) = raw_http_call(
            addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code, 200);
        assert!(body.contains("\"healthy\""));

        // 2. Protected /v1/ocr without API key -> 401 Unauthorized
        let (code, _) = raw_http_call(
            addr,
            b"POST /v1/ocr HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert_eq!(code, 401);

        // 3. JSON Base64 POST /v1/ocr with Bearer auth -> 200 OK
        let json_payload = format!("{{\"image\":\"data:image/png;base64,{b64}\",\"beam\":3,\"whitelist\":\"0123456789\"}}");
        let req = format!(
            "POST /v1/ocr HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret123\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json_payload.len(),
            json_payload
        );
        let (code, body) = raw_http_call(addr, req.as_bytes());
        assert_eq!(code, 200, "body={body}");
        assert!(body.contains("\"ok\":true") && body.contains("\"beam:3\""));

        // 4. Raw binary image/png POST /v1/ocr?beam=0 with X-API-Key -> 200 OK
        let mut raw_req = format!(
            "POST /v1/ocr?beam=0 HTTP/1.1\r\nHost: localhost\r\nX-API-Key: secret123\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            png_bytes.len()
        )
        .into_bytes();
        raw_req.extend_from_slice(&png_bytes);
        let (code, body) = raw_http_call(addr, &raw_req);
        assert_eq!(code, 200, "body={body}");
        assert!(body.contains("\"ok\":true"));

        // 5. Multipart/form-data upload -> 200 OK
        let boundary = "----CaptchaBoundary7788";
        let mut mp_body = Vec::new();
        mp_body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"t.png\"\r\nContent-Type: image/png\r\n\r\n"
            )
            .as_bytes(),
        );
        mp_body.extend_from_slice(&png_bytes);
        mp_body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"beam\"\r\n\r\n2\r\n--{boundary}--\r\n"
            )
            .as_bytes(),
        );
        let mut mp_req = format!(
            "POST /v1/ocr HTTP/1.1\r\nHost: localhost\r\nX-API-Key: secret123\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            mp_body.len()
        )
        .into_bytes();
        mp_req.extend_from_slice(&mp_body);
        let (code, body) = raw_http_call(addr, &mp_req);
        assert_eq!(code, 200, "body={body}");
        assert!(body.contains("\"beam:2\""));

        // 6. Batch POST /v1/ocr/batch -> 200 OK with count = 2
        let batch_payload = format!("{{\"images\":[\"{b64}\",\"{b64}\"]}}");
        let batch_req = format!(
            "POST /v1/ocr/batch HTTP/1.1\r\nHost: localhost\r\nX-API-Key: secret123\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            batch_payload.len(),
            batch_payload
        );
        let (code, body) = raw_http_call(addr, batch_req.as_bytes());
        assert_eq!(code, 200, "body={body}");
        assert!(body.contains("\"count\":2"));

        server.shutdown();
    }
}
