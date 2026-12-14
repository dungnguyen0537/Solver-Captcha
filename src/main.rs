use captcha_i2t::api::{run_api_server_blocking, ApiConfig};
use captcha_i2t::data::{load_dataset, load_samples_from_list, scan_image_files};
use captcha_i2t::infer::{DecodeMode, QuantMode, Recognizer};
use captcha_i2t::model::{ArchPreset, OcrTrainModel};
use captcha_i2t::preprocess::{load_gray_file, PreprocessConfig};
use captcha_i2t::synth::{generate_synthetic_dataset, render_synthetic_captcha, SynthConfig};
use captcha_i2t::train::{evaluate_recognizer, export_checkpoint_to_ci2t, train_model, TrainConfig};
use captcha_i2t::vocab::Vocab;
use clap::{Parser, Subcommand};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "captcha-i2t",
    version,
    about = "Ultra-lightweight pure-Rust OCR / Captcha Image-to-Text engine (RepConv + SVTR-Lite + GTC + Focal-CTC + INT8 AVX2)"
)]
struct Cli {
    /// Optional Rayon worker thread limit (0 = use all logical cores)
    #[arg(long, global = true, default_value_t = 0)]
    threads: usize,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate synthetic noisy variable-length text-image datasets in parallel
    Generate {
        #[arg(long, default_value = "dataset_synth")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 4000)]
        train_count: usize,
        #[arg(long, default_value_t = 400)]
        val_count: usize,
        #[arg(long, default_value_t = 3)]
        min_len: usize,
        #[arg(long, default_value_t = 5)]
        max_len: usize,
        /// Charset preset (`alnum62`, `lower36`, `digits10`) or explicit character string
        #[arg(long, default_value = "lower36")]
        charset: String,
        #[arg(long, default_value_t = 200)]
        width: usize,
        #[arg(long, default_value_t = 50)]
        height: usize,
        #[arg(long)]
        font: Option<PathBuf>,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },

    /// Train a RepSVTR-CTC + GTC model natively in Rust and export a fused INT8/FP32 `.ci2t` recognizer
    Train {
        #[arg(long)]
        data_dir: PathBuf,
        #[arg(long, default_value = "models/best_int8.ci2t")]
        out: PathBuf,
        #[arg(long)]
        save_ckpt: Option<PathBuf>,
        #[arg(long)]
        resume: Option<PathBuf>,
        /// Model preset: `nano` (~138 KB), `lite` (~310 KB), `base` (~625 KB)
        #[arg(long, default_value = "lite")]
        preset: String,
        /// Optional charset override (`auto` discovers sorted characters from dataset filenames)
        #[arg(long, default_value = "auto")]
        charset: String,
        #[arg(long, default_value_t = 128)]
        img_w: usize,
        #[arg(long, default_value_t = 8)]
        gtc_max_len: usize,
        #[arg(long, default_value_t = 35)]
        epochs: usize,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 2.2e-3)]
        lr: f32,
        #[arg(long, default_value_t = 1e-4)]
        weight_decay: f32,
        #[arg(long, default_value_t = 1.0)]
        focal_gamma: f32,
        #[arg(long, default_value_t = 0.45)]
        gtc_weight: f32,
        #[arg(long, default_value_t = 0.1)]
        val_ratio: f32,
        #[arg(long)]
        no_augment: bool,
        #[arg(long)]
        fp32: bool,
        #[arg(long)]
        denoise: bool,
        #[arg(long)]
        auto_contrast: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Fuse & quantize a saved training checkpoint `.json` into a `.ci2t` runtime model
    Export {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        fp32: bool,
    },

    /// Run zero-allocation OCR inference on an image file, folder, or `--base64` payload
    Predict {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long)]
        base64: Option<String>,
        /// Beam width (0 or 1 = fast Greedy decoding; >= 2 = Prefix LogSumExp Beam Search)
        #[arg(long, default_value_t = 0)]
        beam: usize,
        /// Optional character whitelist filter (masks out disallowed characters before CTC decode)
        #[arg(long)]
        whitelist: Option<String>,
        #[arg(long)]
        json: bool,
    },

    /// Evaluate accuracy (Exact Sequence Acc & Character Acc / 1-CER) on a labeled folder
    Eval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        data_dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        beam: usize,
        #[arg(long)]
        whitelist: Option<String>,
    },

    /// Benchmark single-thread latency (p50/p95/p99), multi-core throughput, model size, and RAM arena footprint
    Bench {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value = "lite")]
        preset: String,
        #[arg(long, default_value_t = 500)]
        iters: usize,
        #[arg(long, default_value_t = 0)]
        beam: usize,
    },

    /// Launch high-throughput zero-allocation HTTP/1.1 Keep-Alive REST API server + Web Playground
    Serve {
        #[arg(long, default_value = "models/captcha_v2_int8.ci2t")]
        model: PathBuf,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Worker threads (0 = auto-detect logical CPU cores)
        #[arg(long, default_value_t = 0)]
        workers: usize,
        /// Default beam width when omitted by client (0 = Greedy, >= 2 = Prefix Beam Search)
        #[arg(long, default_value_t = 0)]
        beam: usize,
        /// Maximum allowed HTTP request body size in megabytes
        #[arg(long, default_value_t = 8)]
        max_body_mb: usize,
        /// Idle HTTP Keep-Alive timeout in milliseconds
        #[arg(long, default_value_t = 5000)]
        keep_alive_ms: u64,
        /// Optional Bearer / X-API-Key authentication token
        #[arg(long)]
        api_key: Option<String>,
    },
}

fn parse_vocab_spec(spec: &str) -> Option<Vocab> {
    match spec {
        "auto" => None,
        "alnum62" => Some(Vocab::alnum62()),
        "lower36" => Some(Vocab::alnum_lower36()),
        "digits10" => Some(Vocab::digits10()),
        custom => Some(Vocab::from_charset(custom)),
    }
}

/// Resolve relative paths cleanly even when the binary is launched from outside the project root
/// (e.g. from `C:\Users\Admin` instead of `C:\Captcha-I2T`).
fn resolve_resource_path(p: &Path) -> PathBuf {
    if p.exists() || p.is_absolute() {
        return p.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            // Check next to executable (dist deployment)
            let beside = exe_dir.join(p);
            if beside.exists() {
                return beside;
            }
            // Check Cargo workspace root (`target/release/../../`)
            if let Some(repo_root) = exe_dir.parent().and_then(|d| d.parent()) {
                let in_repo = repo_root.join(p);
                if in_repo.exists() {
                    return in_repo;
                }
            }
        }
    }
    p.to_path_buf()
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    if cli.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global();
    }

    match cli.command {
        Commands::Generate {
            out_dir,
            train_count,
            val_count,
            min_len,
            max_len,
            charset,
            width,
            height,
            font,
            seed,
        } => {
            if min_len == 0 || max_len < min_len {
                return Err("invalid min_len..=max_len range".to_string());
            }
            let vocab = parse_vocab_spec(&charset).unwrap_or_else(Vocab::alnum62);
            let cfg = SynthConfig {
                width,
                height,
                min_len,
                max_len,
                font_path: font,
                seed,
                ..SynthConfig::default()
            };
            let t0 = Instant::now();
            generate_synthetic_dataset(&out_dir, &vocab, train_count, val_count, &cfg)?;
            println!(
                "[generate] Created {} train + {} val images ({}x{}, len={}..={}, vocab={}) in {:.2}s -> {}",
                train_count,
                val_count,
                width,
                height,
                min_len,
                max_len,
                vocab.len(),
                t0.elapsed().as_secs_f32(),
                out_dir.display()
            );
        }

        Commands::Train {
            data_dir,
            out,
            save_ckpt,
            resume,
            preset,
            charset,
            img_w,
            gtc_max_len,
            epochs,
            batch_size,
            lr,
            weight_decay,
            focal_gamma,
            gtc_weight,
            val_ratio,
            no_augment,
            fp32,
            denoise,
            auto_contrast,
            seed,
        } => {
            let vocab_override = parse_vocab_spec(&charset);
            let (vocab, train_samples, val_samples) =
                load_dataset(&data_dir, vocab_override, val_ratio, seed)?;

            let max_obs_len = train_samples
                .iter()
                .chain(val_samples.iter())
                .map(|s| s.tokens.len())
                .max()
                .unwrap_or(5);
            let eff_gtc_len = gtc_max_len.max(max_obs_len + 1);

            let mut model = if let Some(ref ckpt_path) = resume {
                println!("[train] Resuming from checkpoint {}", ckpt_path.display());
                OcrTrainModel::load_checkpoint(ckpt_path)?
            } else {
                let arch = ArchPreset::from_name(&preset)?;
                let pre = PreprocessConfig {
                    img_h: 32,
                    img_w,
                    denoise,
                    auto_contrast,
                    invert_dark_bg: false,
                };
                OcrTrainModel::new(arch, pre, vocab, eff_gtc_len, seed)
            };

            let cfg = TrainConfig {
                epochs,
                batch_size,
                lr,
                weight_decay,
                max_grad_norm: 5.0,
                focal_gamma,
                gtc_weight,
                label_smoothing: 0.05,
                augment: !no_augment,
                quant_export: if fp32 {
                    QuantMode::Fp32
                } else {
                    QuantMode::Int8
                },
                out_model_path: out,
                save_ckpt_path: save_ckpt,
                seed,
            };
            let _ = train_model(&mut model, &train_samples, &val_samples, &cfg)?;
        }

        Commands::Export { ckpt, out, fp32 } => {
            let qm = if fp32 {
                QuantMode::Fp32
            } else {
                QuantMode::Int8
            };
            let sz = export_checkpoint_to_ci2t(&ckpt, &out, qm)?;
            println!(
                "[export] Saved {:?} model ({:.1} KB) -> {}",
                qm,
                sz as f32 / 1024.0,
                out.display()
            );
        }

        Commands::Predict {
            model,
            input,
            base64,
            beam,
            whitelist,
            json,
        } => {
            let model = resolve_resource_path(&model);
            let input = input.map(|p| resolve_resource_path(&p));
            let rec = Recognizer::load(&model)?;
            let mut arena = rec.new_arena();
            let decode = if beam >= 2 {
                DecodeMode::BeamSearch { beam_width: beam }
            } else {
                DecodeMode::Greedy
            };
            let mask = whitelist
                .as_deref()
                .map(|w| rec.vocab.build_whitelist_mask(w));

            if let Some(ref b64) = base64 {
                let t0 = Instant::now();
                let pred = rec.predict_base64(b64, &mut arena, decode, mask.as_deref())?;
                let us = t0.elapsed().as_secs_f64() * 1e6;
                if json {
                    println!(
                        "{{\"text\":{:?},\"confidence\":{:.4},\"latency_us\":{:.1}}}",
                        pred.text, pred.confidence, us
                    );
                } else {
                    println!(
                        "{} (conf={:.4}, {:.2} ms)",
                        pred.text,
                        pred.confidence,
                        us / 1000.0
                    );
                }
            } else if let Some(ref path) = input {
                if path.is_dir() {
                    let items = scan_image_files(path)?;
                    let t0 = Instant::now();
                    for (img_p, _) in &items {
                        let pred =
                            rec.predict_file(img_p, &mut arena, decode, mask.as_deref())?;
                        if json {
                            println!(
                                "{{\"file\":{:?},\"text\":{:?},\"confidence\":{:.4}}}",
                                img_p.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                                pred.text,
                                pred.confidence
                            );
                        } else {
                            println!(
                                "{}\t{}\t(conf={:.4})",
                                img_p.display(),
                                pred.text,
                                pred.confidence
                            );
                        }
                    }
                    if !json && !items.is_empty() {
                        println!(
                            "[predict] Processed {} images in {:.2} ms ({:.3} ms/img)",
                            items.len(),
                            t0.elapsed().as_secs_f64() * 1000.0,
                            t0.elapsed().as_secs_f64() * 1000.0 / (items.len() as f64)
                        );
                    }
                } else {
                    let t0 = Instant::now();
                    let pred = rec.predict_file(path, &mut arena, decode, mask.as_deref())?;
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    if json {
                        println!(
                            "{{\"file\":{:?},\"text\":{:?},\"confidence\":{:.4},\"latency_us\":{:.1}}}",
                            path.display().to_string(),
                            pred.text,
                            pred.confidence,
                            us
                        );
                    } else {
                        println!(
                            "{} (conf={:.4}, {:.2} ms)",
                            pred.text,
                            pred.confidence,
                            us / 1000.0
                        );
                    }
                }
            } else {
                return Err("provide either --input <path|dir> or --base64 <str>".to_string());
            }
        }

        Commands::Eval {
            model,
            data_dir,
            beam,
            whitelist,
        } => {
            let model = resolve_resource_path(&model);
            let data_dir = resolve_resource_path(&data_dir);
            let rec = Recognizer::load(&model)?;
            let eval_dir = if data_dir.join("val").is_dir() {
                data_dir.join("val")
            } else {
                data_dir
            };
            let items = scan_image_files(&eval_dir)?;
            let samples = load_samples_from_list(&items, &rec.vocab)?;
            let decode = if beam >= 2 {
                DecodeMode::BeamSearch { beam_width: beam }
            } else {
                DecodeMode::Greedy
            };
            let mask = whitelist
                .as_deref()
                .map(|w| rec.vocab.build_whitelist_mask(w));

            let t0 = Instant::now();
            let m = evaluate_recognizer(&rec, &samples, decode, mask.as_deref());
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "[eval] dir={} | samples={} | seq_acc={:.2}% ({}/{}) | char_acc={:.2}% | total={:.2} ms ({:.3} ms/img)",
                eval_dir.display(),
                m.total_samples,
                m.seq_acc * 100.0,
                m.exact_matches,
                m.total_samples,
                m.char_acc * 100.0,
                dt_ms,
                dt_ms / (m.total_samples.max(1) as f64)
            );
        }

        Commands::Bench {
            model,
            preset,
            iters,
            beam,
        } => {
            let rec = if let Some(ref p) = model {
                let p = resolve_resource_path(p);
                Recognizer::load(&p)?
            } else {
                let arch = ArchPreset::from_name(&preset)?;
                let m = OcrTrainModel::new(
                    arch,
                    PreprocessConfig::default(),
                    Vocab::alnum62(),
                    6,
                    2026,
                );
                Recognizer::from_trained(&m, QuantMode::Int8)
            };

            let model_bytes = rec.to_bytes().len();
            let mut arena = rec.new_arena();
            let decode = if beam >= 2 {
                DecodeMode::BeamSearch { beam_width: beam }
            } else {
                DecodeMode::Greedy
            };

            // Synthesize an in-memory test frame (200 x 50)
            let mut rng = ChaCha8Rng::seed_from_u64(77);
            let synth_img =
                render_synthetic_captcha("aB7x9", &SynthConfig::default(), None, &mut rng);
            let tmp_path = std::env::temp_dir().join("captcha_i2t_bench_probe.png");
            synth_img.save(&tmp_path).map_err(|e| e.to_string())?;
            let frame = load_gray_file(Path::new(&tmp_path))?;
            let _ = std::fs::remove_file(&tmp_path);

            // Warmup
            for _ in 0..20 {
                let _ = rec.predict_frame(&frame, &mut arena, decode, None);
            }

            let runs = iters.max(10);
            let mut latencies_us = Vec::with_capacity(runs);
            for _ in 0..runs {
                let t0 = Instant::now();
                let pred = rec.predict_frame(&frame, &mut arena, decode, None);
                std::hint::black_box(&pred);
                latencies_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            latencies_us.sort_by(|a, b| a.total_cmp(b));

            let mean_us = latencies_us.iter().sum::<f64>() / (runs as f64);
            let p50_us = latencies_us[runs / 2];
            let p95_us = latencies_us[(runs * 95) / 100];
            let p99_us = latencies_us[(runs * 99) / 100];

            // Multi-core parallel throughput benchmark
            let batch_frames: Vec<_> = (0..runs).map(|_| frame.clone()).collect();
            let tb = Instant::now();
            let batch_preds = rec.predict_frames_parallel(&batch_frames, decode, None);
            std::hint::black_box(&batch_preds);
            let batch_sec = tb.elapsed().as_secs_f64();
            let qps = (runs as f64) / batch_sec;

            println!("=== captcha-i2t Resource & Speed Benchmark ===");
            println!(
                "QuantMode         : {:?} (AVX2={} FMA={})",
                rec.quant_mode,
                cfg!(target_arch = "x86_64") && std::is_x86_feature_detected!("avx2"),
                cfg!(target_arch = "x86_64") && std::is_x86_feature_detected!("fma"),
            );
            println!("Fused Parameters  : {}", rec.fused_param_count());
            println!(
                "Model Size (.ci2t): {:.2} KB ({} bytes)",
                model_bytes as f64 / 1024.0,
                model_bytes
            );
            println!(
                "ScratchArena RAM  : {:.2} KB ({} bytes, 0 allocs/call)",
                arena.allocated_bytes() as f64 / 1024.0,
                arena.allocated_bytes()
            );
            println!(
                "Single-Thread Lat : mean={:.3} ms | p50={:.3} ms | p95={:.3} ms | p99={:.3} ms",
                mean_us / 1000.0,
                p50_us / 1000.0,
                p95_us / 1000.0,
                p99_us / 1000.0
            );
            println!(
                "Multi-Core Batch  : {:.0} images/sec ({} threads)",
                qps,
                rayon::current_num_threads()
            );
        }

        Commands::Serve {
            model,
            host,
            port,
            workers,
            beam,
            max_body_mb,
            keep_alive_ms,
            api_key,
        } => {
            let model = resolve_resource_path(&model);
            let rec = Arc::new(Recognizer::load(&model)?);
            let default_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let eff_workers = if workers > 0 {
                workers
            } else if cli.threads > 0 {
                cli.threads
            } else {
                default_workers
            };
            let cfg = ApiConfig {
                bind_addr: format!("{host}:{port}"),
                workers: eff_workers,
                default_beam: beam,
                max_body_bytes: max_body_mb.max(1) * 1024 * 1024,
                keep_alive_timeout_ms: keep_alive_ms,
                api_key,
            };
            run_api_server_blocking(rec, cfg)?;
        }
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
