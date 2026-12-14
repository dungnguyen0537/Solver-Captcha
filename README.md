# Captcha-I2T (`captcha-i2t`)

Hệ thống nhận dạng chuỗi ký tự trên ảnh nhiễu (**OCR / Captcha Image-to-Text**) viết **100% bằng Rust thuần**, tối ưu cực hạn về dung lượng mô hình, bộ nhớ RAM và tốc độ thực thi SIMD (`AVX2 + FMA`) trên CPU mà không phụ thuộc Python, C++ runtime (`libtorch`, `onnxruntime`) hay GPU rời.

## 1. Tổng hợp kiến trúc & kỹ thuật tối ưu

Hệ thống tổng hợp và khắc phục triệt để các điểm nghẽn từ các pipeline CRNN/CTC truyền thống (`fastai CRNN`, `Keras Captcha OCR`, `PyCAPTCHA`) kết hợp các kiến trúc OCR siêu nhẹ hiện đại (`PP-OCRv4`, `SVTRv2`, `RepVGG / PP-LCNet`):

1. **Backbone thị giác `RepConv2d` bất đối xứng stride (`RepVGG` / `PP-LCNet`)**:
   - **Khi huấn luyện**: Đa nhánh `Conv3x3 + BN` + `Conv1x1 + BN` (+ nhánh `Identity + BN` khi $C_{\text{in}} = C_{\text{out}}$) giúp gradient hội tụ nhanh và tăng khả năng trích xuất nét chữ đè lên đường nhiễu.
   - **Bảo toàn trục thời gian ngang**: Tầng 1–2 giảm chiều $(2, 2)$, tầng 3–4 dùng **Asymmetric MaxPool $(2, 1)$** và tầng 5 dùng kernel $(2, 3)$ nén triệt để chiều cao $H: 32 \to 1$ nhưng giữ nguyên độ phân giải thời gian ngang $T = 32$ ($T \gg 2L + 1$).
   - **Khi suy luận (Algebraic Re-parameterization Fusion)**: Toàn bộ 3 nhánh tích chập và các lớp `BatchNorm2d` được gộp đại số chính xác thành **một phép nhân ma trận `Conv + bias` duy nhất** ở mỗi tầng (triệt tiêu 100% chi phí `BatchNorm` khi chạy thực tế).

2. **Khối trộn chuỗi `SVTR-Lite` (`PP-OCRv4` / `SVTRv2`)**:
   - Thay thế `BiLSTM` tuần tự bằng kiến trúc lai song song hóa hoàn toàn bằng GEMM: trộn nét cục bộ `DepthwiseConv1d(k=5)` + trộn ngữ cảnh toàn cục `MultiHeadSelfAttention` + `FFN` kích hoạt `SiLU`.

3. **Hàm mục tiêu kép `Focal-CTC` + `GTC` (Guided Training of CTC)**:
   - **Log-space `Focal-CTC` Forward-Backward**: Tính đạo hàm giải tích chính xác trong không gian logarit với token `<blank> = 0`, xử lý mượt chuỗi độ dài biến thiên và các ký tự lặp liền kề (`00`, `gg`, `ff`), đồng thời điều biến trọng số $(1 - P)^\gamma$ tập trung vào mẫu nhiễu khó.
   - **Nhánh phụ `GTC` Position-Query Cross-Attention**: Chỉ kích hoạt lúc huấn luyện để cấp gradient phân loại trực tiếp ngay từ Epoch 1 (phá vỡ hiện tượng kẹt toàn `<blank>` ở các epoch đầu của CTC thuần), và **được cắt bỏ hoàn toàn khi xuất file `.ci2t` (0 byte, 0 FLOPs lúc suy luận)**.

4. **Lượng tử hóa `INT8` theo kênh + `ScratchArena` không cấp phát bộ nhớ + `AVX2/FMA`**:
   - Định dạng nhị phân độc lập `.ci2t` đóng gói trọn vẹn bảng từ vựng (`Vocab`), cờ tiền xử lý và trọng số lượng tử hóa đối xứng theo từng kênh đầu ra (`INT8`), giảm dung lượng lưu trữ xuống chỉ còn **~226 KB (`nano`) – ~421 KB (`lite`)**.
   - Vi nhân `AVX2 + FMA` (`8x8` SGEMM + hàm kích hoạt `SiLU` xấp xỉ đa thức Cephes bậc 5 vector hóa `_mm256` + `im2col` copy theo dòng liên tục).
   - Bộ đệm `ScratchArena` cấp phát đúng 1 lần duy nhất (~1.2–1.6 MB/luồng) và tái sử dụng xuyên suốt (**0 lệnh cấp phát heap `malloc`/`free` trên mỗi lần nhận dạng**).

5. **Tiền xử lý thông minh & Giải mã chuẩn xác**:
   - Tự động trộn kênh trong suốt **RGBA trên nền trắng**, tăng tương phản mực màu trên bóng đổ xám (**Chroma-Aware Ink**) và tự động cắt sát khung chữ bỏ qua viền trắng thừa (**Foreground Auto-Crop**).
   - **Co giãn giữ nguyên tỷ lệ khung hình (Aspect-Ratio-Preserving Bilinear Resize) + đệm viền phải tự động** đồng nhất tuyệt đối giữa Train, Eval và Predict.
   - Hỗ trợ cả giải mã **Greedy CTC** siêu tốc lẫn **Prefix LogSumExp Beam Search** kèm bộ lọc giới hạn tập ký tự `--whitelist`.

6. **Kiến trúc Hybrid 2 tầng (`Local Rust INT8` + `Zero-Shot Vision AI` + Tự động thu thập mẫu)**:
   - **Tầng 1 (`local:int8`, ~`1.4 ms`, 0 tốn phí)**: Nhận dạng siêu tốc tại chỗ bằng mô hình tổng quát `models/universal_int8.ci2t` (`36` ký tự `0-9a-z`, huấn luyện đa phông chữ).
   - **Tầng 2 (`Vision AI`, không cần train dataset)**: Tích hợp trực tiếp **Google Gemini Vision** (`gemini-3.5-flash-lite`), **OpenAI / OpenRouter / Groq / vLLM** (`/v1/chat/completions`), và **Local Ollama** (`qwen2.5vl`, `minicpm-v`).
   - **Chế độ `hybrid` tự động**: Ưu tiên chạy Local `1.4 ms`; khi gặp phông chữ/kiểu nhiễu mới ngoài tập huấn luyện (`confidence < 0.93` hoặc thiếu ký tự trong vocab), hệ thống tự động chuyển tiếp sang Vision AI để đạt độ chính xác tối đa, đồng thời hỗ trợ `--auto-collect` tự động lưu nhãn chuẩn từ AI để fine-tune ngược lại mô hình Local mà không cần gán nhãn thủ công.

## 2. Cấu trúc thư mục

```text
Captcha-I2T/
├── .cargo/config.toml   # Cờ tối ưu tập lệnh SIMD (+avx2, +fma)
├── Cargo.toml           # Cấu hình crate Rust thuần, tối ưu LTO + strip symbol
├── models/              # Chứa mô hình .ci2t đã huấn luyện và lượng tử hóa INT8
├── examples/            # Ảnh mẫu đi kèm sẵn (226md.png, 3b4we.png) để kiểm thử ngay
├── start-api.ps1        # Script khởi chạy nhanh API Server
├── test-api.ps1         # Script gọi kiểm thử tự động toàn bộ các Endpoint API
└── src/
    ├── lib.rs           # Giao diện thư viện Rust (Library API)
    ├── vocab.rs         # Từ vựng, token CTC blank (0), mặt nạ whitelist, khoảng cách Levenshtein
    ├── simd.rs          # Nhân SIMD AVX2+FMA, Cephes SiLU vector hóa, INT8xFP32 & SGEMM
    ├── nn.rs            # Conv2d, BatchNorm2d, RepConv2d (+ gộp đại số), MaxPool2d, SVTR, GTC, AdamW
    ├── ctc.rs           # Giải thuật Forward-Backward Focal-CTC, GTC CE, Greedy & Prefix Beam Search
    ├── preprocess.rs    # Alpha-composite RGBA, Bilinear Resize giữ tỷ lệ, khử nhiễu 3x3, giải mã Base64
    ├── synth.rs         # Trình sinh dữ liệu ảnh nhiễu đa nhân (.ttf hoặc vector font nội tại)
    ├── data.rs          # Nạp dữ liệu song song, chia tập train/val, Augmentation chỉ áp dụng trên train
    ├── model.rs         # Đồ thị huấn luyện OcrTrainModel (các cấu hình nano | lite | base)
    ├── infer.rs         # Trình đóng gói nhị phân .ci2t, ScratchArena 0-alloc, bộ nhận dạng Recognizer
    ├── vlm.rs           # Tích hợp Vision AI đa nền tảng (Gemini / OpenAI / Ollama) & Auto-Distillation
    ├── api.rs           # Máy chủ HTTP/1.1 Keep-Alive REST API đa luồng + giao diện Web Playground Hybrid
    ├── train.rs         # Vòng lặp huấn luyện đa luồng Rayon, lịch Cosine Warmup LR, xuất .ci2t tốt nhất
    └── main.rs          # Giao diện dòng lệnh CLI (generate | train | export | predict | eval | bench | serve)
```

## 3. Hướng dẫn biên dịch

```powershell
cargo test
cargo build --release
```

File thực thi độc lập nằm tại `.\target\release\captcha-i2t.exe` (~2.31 MB, đã bao gồm trọn bộ CLI + HTTP API Server + Web Playground).

## 4. Hướng dẫn sử dụng CLI

### 4.1. Sinh bộ dữ liệu tổng hợp độ dài biến thiên
```powershell
.\target\release\captcha-i2t.exe generate `
  --out-dir dataset_synth `
  --train-count 4000 `
  --val-count 400 `
  --min-len 3 `
  --max-len 5 `
  --charset lower36
```

### 4.2. Huấn luyện mô hình từ đầu & xuất thẳng file `.ci2t` INT8
Hỗ trợ cả thư mục phẳng chứa ảnh `<nhãn>.png` (tự động tách `train`/`val`) hoặc thư mục có sẵn hai nhánh con `train/` và `val/` định dạng `<nhãn>.<id>.png`:

```powershell
.\target\release\captcha-i2t.exe train `
  --data-dir duong_dan\toi\dataset `
  --preset lite `
  --epochs 45 `
  --batch-size 16 `
  --lr 0.0022 `
  --out models\captcha_v2_int8.ci2t
```

### 4.3. Nhận dạng ảnh lẻ, cả thư mục hoặc chuỗi Base64
```powershell
cd C:\Captcha-I2T

# Giải mã Greedy CTC tốc độ cao trên ảnh mẫu đi kèm sẵn
.\target\release\captcha-i2t.exe predict --model models\captcha_v2_int8.ci2t --input examples\226md.png

# Giải mã Prefix Beam Search + giới hạn tập ký tự hợp lệ + xuất JSON
.\target\release\captcha-i2t.exe predict `
  --model models\captcha_v2_int8.ci2t `
  --input examples\226md.png `
  --beam 5 `
  --whitelist 2345678bcdefgmnpwxy `
  --json

# Nhận dạng trực tiếp từ chuỗi Base64 / Data URI
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("examples\226md.png"))
.\target\release\captcha-i2t.exe predict --model models\captcha_v2_int8.ci2t --base64 $b64
```

### 4.4. Đánh giá độ chính xác & đo kiểm tài nguyên / tốc độ
```powershell
.\target\release\captcha-i2t.exe eval --model models\captcha_v2_int8.ci2t --data-dir duong_dan\toi\val --beam 5
.\target\release\captcha-i2t.exe bench --model models\captcha_v2_int8.ci2t --iters 1000
```

### 4.5. Khởi chạy HTTP/1.1 REST API Server & Web Playground (`serve`)
Máy chủ API viết thuần trên `std::net` (không kéo thêm runtime cồng kềnh), hỗ trợ kết nối bền vững `Keep-Alive`, `CORS`, `Transfer-Encoding: chunked`, `Expect: 100-continue` và hồ luồng cố định tái sử dụng `ScratchArena` (0 cấp phát lại vùng nhớ suy luận trên mỗi request):

```powershell
# Cấu hình khóa Vision AI (tự động nạp từ file .env ở thư mục gốc)
Copy-Item .env.example .env
# Điền GEMINI_API_KEY=... (hoặc OPENAI_API_KEY / OLLAMA_MODEL) vào .env

# Bước 1 (Terminal 1 - hoặc chạy ngầm): Bật API Server ở chế độ Hybrid (Local 1.4ms + Vision AI Fallback)
cd C:\Captcha-I2T
.\start-api.ps1

# Hoặc gọi trực tiếp kèm cờ tự động thu thập mẫu khó do AI giải (--auto-collect):
.\target\release\captcha-i2t.exe serve `
  --model models\universal_int8.ci2t `
  --host 0.0.0.0 `
  --port 8080 `
  --workers 8 `
  --engine hybrid `
  --hybrid-threshold 0.93 `
  --auto-collect dataset_auto
```

#### Danh sách các Endpoint API

| Phương thức & Đường dẫn | Mô tả chức năng |
|---|---|
| `GET /` (hoặc `GET /ui`) | Giao diện Web Playground trực quan để tải ảnh kiểm thử ngay trên trình duyệt |
| `GET /health` | Kiểm tra trạng thái sống, thời gian chạy, tổng số ảnh đã xử lý và độ trễ trung bình (`avg_infer_us`) |
| `GET /v1/info` | Thông số chi tiết mô hình đang nạp (`quant_mode`, kích thước ảnh, bộ ký tự `charset`, dung lượng `ScratchArena`) |
| `GET /metrics` | Xuất số liệu giám sát chuẩn Prometheus (`requests_total`, `images_total`, `errors_total`, `infer_microseconds_total`) |
| `POST /v1/ocr` (bí danh `/ocr`, `/predict`) | Nhận dạng 1 ảnh — hỗ trợ cả 4 chuẩn payload: **JSON Base64**, **Multipart file upload**, **Raw binary PNG/JPEG** và **URL-encoded form** |
| `POST /v1/ocr/batch` (bí danh `/ocr/batch`) | Nhận dạng song song đa nhân một mảng nhiều ảnh Base64 trong 1 request duy nhất |

#### Ví dụ gọi API thực tế (chạy ở Terminal 2 khi Server đang mở cổng 8080)

```powershell
cd C:\Captcha-I2T

# Chạy script tự động kiểm thử tất cả định dạng trong 1 lệnh:
.\test-api.ps1

# 1) Chế độ Hybrid mặc định (ưu tiên Local 1.4ms, tự động gọi Gemini AI nếu ảnh lạ/khó)
curl.exe -X POST "http://127.0.0.1:8080/v1/ocr" -F "file=@examples/226md.png" -F "engine=hybrid"

# 2) Chỉ định trực tiếp Vision AI Zero-Shot (chuẩn xác tối đa trên mọi loại ảnh chưa từng train)
curl.exe -X POST "http://127.0.0.1:8080/v1/ocr" -F "file=@examples/226md.png" -F "engine=ai"

# 2) Gửi trực tiếp byte ảnh nhị phân thô (tốc độ cao nhất, không tốn chi phí mã hóa Base64)
curl.exe -X POST "http://127.0.0.1:8080/v1/ocr?beam=5&whitelist=2345678bcdefgmnpwxy" `
  -H "Content-Type: image/png" `
  --data-binary "@examples/3b4we.png"

# 3) Gửi JSON Base64 (PowerShell)
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("C:\Captcha-I2T\examples\226md.png"))
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/v1/ocr" `
  -ContentType "application/json" `
  -Body (@{ image = $b64; beam = 5 } | ConvertTo-Json)

# 4) Nhận dạng hàng loạt (Batch JSON song song đa nhân)
$b64_2 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("C:\Captcha-I2T\examples\3b4we.png"))
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/v1/ocr/batch" `
  -ContentType "application/json" `
  -Body (@{ images = @($b64, $b64_2); beam = 5 } | ConvertTo-Json)
```

## 5. Tích hợp trực tiếp làm thư viện Rust

```rust
use captcha_i2t::infer::{DecodeMode, Recognizer};
use std::path::Path;

fn nhan_dang() -> Result<(), String> {
    let rec = Recognizer::load(Path::new("models/captcha_v2_int8.ci2t"))?;
    // Khởi tạo vùng nhớ tạm 1 lần duy nhất (~1.2 - 1.6 MB), tái sử dụng 0 cấp phát heap
    let mut arena = rec.new_arena();

    let kq = rec.predict_file(
        Path::new("sample.png"),
        &mut arena,
        DecodeMode::BeamSearch { beam_width: 5 },
        None,
    )?;
    println!("Ket qua: {} (do tin cay: {:.4})", kq.text, kq.confidence);
    Ok(())
}
```

## 6. Kết quả thực nghiệm & Đo kiểm tài nguyên

Đo kiểm thực tế trên CPU **12th Gen Intel Core i3-12100F** (4 nhân / 8 luồng, `AVX2 + FMA`, không dùng GPU):

| Hạng mục đo kiểm | Cấu hình `nano` (`INT8`) | Cấu hình `lite` (`INT8` — `models/captcha_v2_int8.ci2t`) |
|---|---|---|
| Số tham số sau gộp đại số (`RepConv` fused) | `209,895` | `396,752` (huấn luyện: `453,040` kèm `GTC`) |
| Kích thước file mô hình `.ci2t` | **`226.08 KB`** | **`415.16 KB`** (`425,119` bytes) |
| Kích thước bộ nhớ tạm `ScratchArena` | **`1,272.37 KB`** (`0` alloc/call) | **`1,586.83 KB`** (`0` alloc/call) |
| Kích thước file thực thi độc lập `.exe` | `2.31 MB` | `2.31 MB` |
| Độ trễ đơn luồng (`Single-Thread p50 / mean`) | **`1.004 ms`** / `1.063 ms` | **`1.390 ms`** / `1.463 ms` |
| Thông lượng đa luồng (`8` luồng, in-memory) | **`4,043 ảnh/giây`** | **`2,806 ảnh/giây`** |
| HTTP/1.1 API (`POST /v1/ocr`, kèm giải nén PNG) | — | **`1.662 ms/req`** (1 client) / **`2,046 HTTP req/giây`** (8 clients đồng thời) |
| Tổng RAM tiến trình `serve` (`WorkingSet64`, 8 workers) | — | **`23.67 MB` – `25.64 MB`** (ổn định sau >1,200 HTTP requests) |
| Độ chính xác trên tập `captcha_images_v2` (`val`) | — | **`100.00%` (`104/104` chuỗi)** (`models/captcha_v2_int8.ci2t`) |
| Mô hình tổng quát đa phông `models/universal_int8.ci2t` | — | **`417.4 KB`**, `36` ký tự (`0-9a-z`), `18` phông chữ + bóng đổ + gạch chéo: **`98.85%` ký tự / `94.79%` chuỗi** (+ tầng 2 **Gemini 3.5 Flash-Lite** xử lý Zero-Shot mọi phông lạ) |

