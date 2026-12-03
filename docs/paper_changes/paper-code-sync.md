# Đồng bộ bài báo ↔ code (paper-code-sync)

Mục tiêu: mọi tham số trong bài báo `ESP32_CAM_Visually_Impaired_Paper_Scopus_v3 (1).docx` phải trùng với code
server (`server/app`) và firmware (`ESP32_CAM_AI_Button_Detect_OCR.ino`), để người đọc chạy lại được.

Nguyên tắc đã được user duyệt: **kết quả trong bài được tạo ra bằng code hiện tại**, nên khi lệch thì
**bài sửa theo code** (không đổi hành vi code). Code chỉ được sửa ở chỗ không làm đổi kết quả: xóa mục
chết, sửa tài liệu/cấu hình mẫu bị cũ, sửa lỗi tên lớp.

Ký hiệu cột *Quyết định*: ✅ khớp · 📝 sửa bài · 🔧 đã sửa code · ➕ bài nên bổ sung (tùy chọn).

---

## 1. Model Gemini — 🔧 code sửa theo bài (user xác nhận)

| Tham số | Bài | Code trước | Code sau | Quyết định |
|---|---|---|---|---|
| Model mô tả cảnh (Chức năng 2) | `gemini-2.5-flash-lite` | `gemini-3.5-flash-lite` | `gemini-2.5-flash-lite` (`server/app/core/config.py:72`) | 🔧 ✅ |
| Model OCR (Chức năng 3) | `gemini-2.5-flash-lite` | `gemini-3.1-flash-lite` | `gemini-2.5-flash-lite` (`config.py:132`) | 🔧 ✅ |

User xác nhận thí nghiệm dùng `gemini-2.5-flash-lite` cho cả hai chức năng, như bài đã ghi. Đã đổi giá trị
mặc định trong `config.py`, `server/.env.example` và README. Bài giữ nguyên model ID; nên ghi thêm ngày
truy cập API và `mediaResolution` (LOW cho mô tả cảnh, MEDIUM cho OCR).

---

## 2. Trọng số nguy hiểm ρ_c (phương trình 5) — 📝 sửa bài theo code, 🔧 dọn code

Bài mô tả 4 mức (1.00 / 0.85 / 0.75 / 0.60) theo nhóm, nhưng code chưa bao giờ dùng cách chia đó.
Giá trị thật (đã dùng khi tạo kết quả) cho đúng 25 prompt của detector:

| Nhóm | Lớp (prompt) | ρ_c trong code | ρ_c bài ghi |
|---|---|---|---|
| Người & phương tiện | person, motorcycle, car, bicycle, bus, truck | 1.00 | 1.00 ✅ |
| Vật cản vỉa hè | utility pole | 1.00 | 0.85 |
| | road barrier | 1.00 | 0.85 |
| | trash bin, bollard | 0.95 | 0.85 |
| | traffic cone | 0.90 | 0.85 |
| | flower pot | 0.80 | 0.85 |
| | potted plant | 0.75 | 0.85 |
| | fence | 0.70 (giá trị mặc định, trước đây không có trong bảng) | 0.85 |
| Công trình & điều hướng | stairs, staircase, door, crosswalk | 1.00 | 1.00 (crosswalk: 0.75) |
| | steps, traffic light, stop sign | 0.95 | steps 1.00; đèn/biển 0.75 |
| Tiện ích & động vật | dog | 1.00 | 0.60 |
| | chair | 0.90 | 0.60 |
| | bench, cat | 0.85 | 0.60 |
| Lớp không có trong bảng | — | 0.70 | — |

🔧 Code (`server/app/services/object_prioritization_service.py`):
- Bảng `CLASS_HAZARD_WEIGHTS` chỉ còn 25 prompt, xếp theo 4 nhóm. Đã xóa 21 mục COCO/thừa mà
  detector không bao giờ trả về (bed, tv, cup, train, horse, curb, garbage bin, pole, fire hydrant…).
- `fence` được ghi rõ là 0.70 (bằng giá trị mặc định cũ), hằng `DEFAULT_CLASS_HAZARD_WEIGHT = 0.70`.
- Đã kiểm chứng **không đổi hành vi**: so sánh code cũ và mới trên 20 000 cảnh ngẫu nhiên (1–5 object, 25 lớp),
  điểm ưu tiên và object được chọn trùng 100%.

📝 Bài, mục IV-B bước 3: thay câu liệt kê 4 mức bằng **bảng ρ_c ở trên** (hoặc câu rút gọn
"ρ_c ∈ [0.70, 1.00] per class, listed in Table X"). Lưu ý `potted plant` (0.75) và `flower pot` (0.80) là
hai prompt đồng nghĩa nhưng có trọng số khác nhau. Đây là điểm không nhất quán có sẵn; giữ nguyên để
không đổi kết quả, có thể sửa ở phiên bản sau rồi chạy lại đánh giá.

---

## 3. Danh sách lớp YOLO-World — 📝 sửa bài, 🔧 dọn code

| Tham số | Bài | Code | Quyết định |
|---|---|---|---|
| Số lớp | 25 | 25 prompt = 23 khái niệm + từ đồng nghĩa (stairs/staircase, potted plant/flower pot) | 📝 ghi rõ "25 text prompts (23 concepts incl. synonyms)" |
| Vật cản vỉa hè | trash cans, traffic cones, planters, barriers, fences, **guardrails**, utility poles | trash bin, traffic cone, potted plant, flower pot, road barrier, fence, **bollard**, utility pole | 📝 "guardrails" → "bollards" |
| Công trình | stairs, steps, doors, crosswalks, traffic lights, stop signs | + staircase | 📝 (nằm trong ghi chú từ đồng nghĩa) |
| Gộp hộp đồng nghĩa | "merged via IoU" | cùng nhãn tiếng Việt và IoU ≥ 0.50 (`object_detection_service.py`) | ➕ ghi ngưỡng 0.50 |

🔧 `server/app/services/yolo_world_service.py`: `YOLO_WORLD_CLASSES_BY_GROUP` trước đây liệt kê lớp không
tồn tại (garbage bin, curb, tree) và thiếu staircase/steps/bollard. Nay sinh trực tiếp từ
`VIETNAM_STREET_CLASSES`, theo đúng 4 nhóm 6 + 8 + 7 + 4. Hằng này không được dùng ở luồng xử lý chính.

---

## 4. Phát hiện, hướng, điểm ưu tiên, chọn object

| Tham số | Bài | Code | Vị trí | Quyết định |
|---|---|---|---|---|
| Ngưỡng tin cậy chung | 0.35 | 0.35 | `config.py` `CONFIDENCE_THRESHOLD` | ✅ |
| Ngưỡng stairs/steps | 0.07–0.08 | stairs/staircase 0.07, steps 0.08 | `object_detection_service.py` `CLASS_MIN_CONFIDENCE` | ✅ |
| Ngưỡng stop sign | 0.50 | 0.50 | `STOP_SIGN_MIN_CONFIDENCE` | ✅ |
| Lọc hộp tin cậy thấp | — | conf < 0.15 và diện tích < 4% và y2 < 0.5H thì bỏ | `_run_inference_sync` | ➕ |
| Hướng trái/phải | 0.33W / 0.67W | 0.33W / 0.67W | `determine_position` | ✅ |
| Trọng số 5 đặc trưng | 0.35/0.20/0.20/0.15/0.10 | giống bài | `config.py` `PRIORITY_WEIGHT_*` | ✅ |
| s_b (pt. 6), s_a = min(1, A/0.15), s_c, s_k | như bài | 0.20·(g/0.4) = 0.5g; giống bài | `calculate_priority_score` | ✅ |
| Edge penalty π_e | 0.55 | 0.55; "chạm mép" nghĩa là cách mép trái/phải ≤ max(3 px, 2.5%W) | `PRIORITY_EDGE_PENALTY` | ✅ ➕ ghi 2.5%W |
| Ngưỡng tối thiểu object đầu | — | 0.15 | `PRIORITY_MIN_THRESHOLD` | ➕ |
| Object thứ hai | ≥ 0.35 và ≥ 55% (cùng lớp ≥ 70%) | giống bài | `SECONDARY_*`, `SAME_CLASS_RELATIVE_RATIO` | ✅ |
| Luật giữ vật cản mặt đất | — | object trong hành lang giữa có y2 ≥ 0.70H được giữ, bỏ qua tỉ lệ 55%/70% | `select_top_candidates` | ➕ |
| Luật bỏ vật nhỏ ở xa | — | nếu object đầu nổi bật (y2 ≥ 0.70H hoặc diện tích ≥ 12%) thì bỏ ứng viên có y2 ≤ 0.45H và diện tích ≤ 3% | `select_top_candidates` | ➕ |
| Tối đa object được đọc | 2 | 2 | `MAX_SPOKEN_OBJECTS` | ✅ |

🔧 `.env.example` trước đây ghi trọng số 0.45 / 0.30 / 0.25 và thiếu `PRIORITY_WEIGHT_CONFIDENCE` /
`PRIORITY_WEIGHT_CORRIDOR`. Ai copy file này thành `.env` sẽ chạy khác bài. Đã sửa về
0.35/0.20/0.20/0.15/0.10 và thêm các tham số chọn object thứ hai.

🔧 Lỗi tên lớp: tập "vật dễ vấp" dùng `"pole"`, `"fire hydrant"`, `"suitcase"`, nhưng detector trả về
`"utility pole"` và không có hai lớp còn lại. Đã đổi thành hằng `TRIPPING_HAZARD_CLASSES` = {chair, dog, cat,
stairs, utility pole, stop sign}. **Không đổi kết quả thực tế:** với y2 ≥ 0.70H và tâm trong hành lang,
điểm cơ sở luôn ≥ ~0.45, nên mọi lớp có ρ_c ≥ 0.70 đều đạt điều kiện `s ≥ 0.30` sẵn. Đã kiểm chứng bằng
so sánh ngẫu nhiên và một ca dựng riêng với cột điện. Hệ quả cho bài: luật này thực chất là
"giữ mọi object trong hành lang giữa có y2 ≥ 0.70H".

---

## 5. Mô tả cảnh (Chức năng 2)

| Tham số | Bài | Code | Quyết định |
|---|---|---|---|
| Resize ảnh gửi Gemini | cạnh dài ≤ 1024 px | `thumbnail((1024,1024))`, JPEG q85 | ✅ |
| Số hint YOLO | ≤ 12 | `MAX_HINTS = 12` | ✅ |
| Giới hạn câu | ≤ 2 câu, ≤ 30 từ | ≤ 30 từ và ≤ 200 ký tự (số câu do prompt ràng buộc) | ✅ ➕ 200 ký tự |
| ID tham chiếu | ≤ 3 | `mentioned_ids` max 3, phải là ID hợp lệ | ✅ |
| Timeout | 12 s | `SCENE_AI_TIMEOUT_SECONDS=12` | ✅ |
| Dự phòng | câu mẫu từ YOLO | có (`process.py`) | ✅ |
| Media resolution | — | LOW | ➕ |

---

## 6. Đọc chữ (Chức năng 3)

| Tham số | Bài | Code | Quyết định |
|---|---|---|---|
| Resize ảnh gửi Gemini | 1536 px | `MAX_IMAGE_SIDE = 1536`, JPEG q90 | ✅ |
| Hedging | sau 4 s, "**up to three parallel backup requests**" | sau mỗi 4 s (hoặc lỗi tạm thời) gửi thêm 1 request, **tối đa 3 request tính cả request đầu** | 📝 "up to two backup requests (three in total)" |
| Timeout Gemini | 12 s | 12 s | ✅ |
| Lỗi không gửi lại | quota/invalid | HTTP 429 và 4xx không retry; 5xx/timeout/mạng thì retry | ✅ |
| EasyOCR | 1280 px, vi/en | `OCR_MAX_IMAGE_SIDE=1280` (phóng to tối đa 2×), `vi,en` | ✅ ➕ "upscaled ≤ 2×" |
| Bỏ chữ sát mép | 1% | `EDGE_MARGIN_RATIO = 0.01` (≥ 2 px) | ✅ |
| Gộp cùng dòng | 1.8× | `ROW_MAX_HEIGHT_RATIO = 1.8` | ✅ |
| Tách cột | > 2× chiều cao chữ | `COLUMN_GAP_FACTOR = 2.0` | ✅ |
| Tầng cỡ chữ | 0.75 / 0.25 | `OCR_TIER_MAIN_RATIO`, `OCR_TIER_SUB_RATIO` | ✅ |
| Ngưỡng đọc tầng Phụ | 0.50 | `OCR_SUB_MIN_CONFIDENCE=0.50` | ✅ |
| Ngưỡng EasyOCR | — | bỏ < 0.15; 0.15–0.30 coi là "mờ"; ≥ 0.30 đọc | ➕ |
| Gemini rõ/mờ → độ tin cậy | — | clear → 0.95, unclear → 0.25 | ➕ |
| Giới hạn từ | biển 20, nhãn 30 | 20 / 30 | ✅ |

🔧 README ghi timeout OCR 10 giây; đã sửa thành 12 giây cho khớp code.

---

## 7. TTS và server

| Tham số | Bài | Code | Quyết định |
|---|---|---|---|
| Engine | Edge-TTS, giọng nữ, gTTS dự phòng | `TTS_ENGINE=edge`, `vi-VN-HoaiMyNeural`, gTTS dự phòng | ✅ |
| Timeout TTS | 12 s | `TTS_TIMEOUT_SECONDS=12` | ✅ |
| Xóa audio | sau 30 phút | TTL 30 phút, worker dọn mỗi 10 phút, nên file bị xóa sau 30–40 phút | ✅ ➕ "after ≥30 min" |
| Giới hạn đồng thời | "concurrency limits" | 4 request suy luận, 3 TTS | ➕ |

🔧 Comment `config.py` ghi "HC-SR04", đã đổi thành "HY-SRF05" cho khớp phần cứng.

---

## 8. Firmware (`ESP32_CAM_AI_Button_Detect_OCR.ino`, chỉ đọc)

Tất cả tham số trong Bảng I, Bảng II và các mục III-D, IV-A, IV-E đều **khớp**:

| Tham số | Bài | Firmware | |
|---|---|---|---|
| TRIG / ECHO / buzzer | IO13 / IO14 / IO15 | 13 / 14 / 15 | ✅ |
| I2S BCLK / LRC / DIN | IO4 / IO2 / IO12 | 4 / 2 / 12 | ✅ |
| Nút bấm | GPIO3 | 3 (INPUT_PULLUP) | ✅ |
| LEDC buzzer | kênh 6, 2.7 kHz | `BUZZER_LEDC_CH 6`, 2700 Hz | ✅ |
| Chu kỳ đo | 60 ms | `SCAN_PERIOD_MS 60` (`vTaskDelayUntil`) | ✅ |
| Timeout ECHO | 25 ms | 25000 µs | ✅ |
| Khoảng đo, công thức | 2–200 cm, t/58 | giống bài | ✅ |
| Lọc | trung vị 3 mẫu | `median3` | ✅ |
| Ngưỡng / nhịp | ≥150 im; 100–150: 60/400 ms; 50–100: 60/120 ms; <50 liên tục | giống bài | ✅ |
| Tự tắt | dao động < 8 cm trong > 3 s; mức liên tục không tắt | giống bài | ✅ |
| Kiểm tra trong lúc nghỉ | 20 ms | 20 ms | ✅ |
| Camera | UXGA q10 (PSRAM) / 800×600 | UXGA q10 / SVGA **q12** | ✅ ➕ q12 |
| Xoay ảnh | 180° | vflip + hmirror | ✅ |
| Frame bỏ đi | 2 | 2, **mỗi frame chờ thêm 120 ms** | ✅ ➕ (~240 ms thuộc phần "capture" chưa đo trong Bảng VIII) |
| Nhấn đơn / giữ | đơn / 1.5 s | đơn (kích hoạt khi **nhả nút**, chống dội 40 ms) / giữ 1.5 s | ✅ ➕ |
| Timeout upload | 30 s | `http.setTimeout(30000)` | ✅ |
| Task cảnh báo | ưu tiên cao, chung 1 core, khởi động trước camera/Wi-Fi | sensor ưu tiên 3, buzzer ưu tiên 2, core 1; `initObstacleWarning()` gọi trước | ✅ |
| Giới hạn phát MP3 | — | 60 s | ➕ |

Lưu ý: log trong `setup()` ghi "GPIO16 ready", nhưng chân thật là GPIO3 (chỉ sai chữ trong log). File `.ino`
ghi cứng SSID, mật khẩu Wi-Fi và IP server. Phải thay bằng giá trị mẫu trước khi đưa vào repo
(việc của phiên repro-package).

---

## 9. Paste-ready English text for the manuscript

Quy tắc: nội dung bài **không** trích dẫn hay nhắc tới file markdown, README hay mã nguồn trong repo. Chỉ dùng
công bố thật. Các câu dưới đây thay thế đúng vị trí trong bài.

**(a) Section IV-B, step 1 (open-vocabulary detection) — replace the class list:**
> YOLO-World (small variant) is prompted with 25 Vietnamese street-scene text prompts across four groups:
> people and vehicles (person, motorcycle, car, bicycle, bus, truck); sidewalk obstacles (trash bin, traffic
> cone, potted plant, flower pot, road barrier, fence, bollard, utility pole); structures and navigation (stairs,
> staircase, steps, door, crosswalk, traffic light, stop sign); and amenities and animals (chair, bench, dog, cat).
> Stairs/staircase and potted plant/flower pot are synonym pairs, so the prompts cover 23 distinct concepts.
> Confidence thresholds are 0.35 in general, 0.07 for stairs and staircase, 0.08 for steps, and 0.50 for stop signs.
> Detections with the same Vietnamese label whose boxes overlap with IoU ≥ 0.50 are merged.

**(b) Section IV-B, step 3 (class hazard factor ρ_c) — replace the four-level sentence with:**
> The class hazard factor ρ_c ∈ (0, 1] is assigned per prompt: 1.00 for person, motorcycle, car, bicycle, bus,
> truck, utility pole, road barrier, stairs, staircase, door, crosswalk, and dog; 0.95 for trash bin, bollard,
> steps, traffic light, and stop sign; 0.90 for traffic cone and chair; 0.85 for bench and cat; 0.80 for flower
> pot; 0.75 for potted plant; and 0.70 for fence. Labels outside this table, which the detector does not emit,
> would default to 0.70.

**(c) Section IV-B, step 5 (scene description) — optional sentence to add after the model name:**
> Scene descriptions used Gemini 2.5 Flash-Lite (gemini-2.5-flash-lite) with media resolution LOW and a
> 1024-pixel long edge; text reading used the same model with media resolution MEDIUM and a 1536-pixel long edge.

**(d) Section IV-C, hedging — replace "up to three parallel backup requests" with:**
> After a 4 s stall or a transient error, up to two backup requests are launched in parallel, giving at most three
> requests in total, and the earliest successful reply is used.

**(e) Section IV-B, step 3 edge penalty — optional addition:**
> A box is treated as touching the frame edge when it lies within max(3 px, 2.5% of the frame width) of the left
> or right border.

**(f) Section IV-B, step 3 secondary-object selection — optional addition:**
> Objects below a minimum priority of 0.15 are discarded. A ground-level object in the central corridor
> (lower edge at or below 70% of the frame height) is always kept as the second object, and distant small boxes
> are suppressed when the primary object is prominent.

**(g) Section VIII (hardware, optional):**
> Each capture discards two frames and waits 120 ms after each, and a 60 s safety cap limits audio playback.
> Button presses are debounced for 40 ms; a short press is triggered on release.

**(h) Sections III/IV: no changes required for the Gemini model ID**, which already reads gemini-2.5-flash-lite.

## 9b. Tóm tắt các câu cần sửa trong bài (nội bộ)

1. **Model Gemini**: bài giữ nguyên `gemini-2.5-flash-lite`; code đã đổi mặc định theo bài.
2. **ρ_c** (IV-B bước 3): thay 4 mức 1.00/0.85/0.75/0.60 bằng bảng giá trị thật theo lớp (mục 2).
3. **Danh sách lớp** (IV-B bước 1): "guardrails" → "bollards"; ghi "25 prompts / 23 concepts incl. synonyms";
   ghi ngưỡng IoU 0.50 khi gộp đồng nghĩa.
4. **Hedging** (IV-C): "up to three parallel backup requests" → "up to two backup requests (three in total)".
5. Tùy chọn (➕): lề chạm mép 2.5%W, ngưỡng object đầu 0.15, luật giữ vật cản trong hành lang (y2 ≥ 0.70H),
   luật bỏ vật nhỏ ở xa, mediaResolution, giới hạn 200 ký tự cho câu mô tả, chi tiết firmware (q12, 2 × 120 ms, kích hoạt khi nhả nút).

## 10. Kiểm tra

- `server/tests`: **22 passed**. Môi trường test chỉ có các gói nhẹ, torch/ultralytics được thay bằng stub
  vì các test này không dùng detector.
- So sánh hành vi bảng ρ_c / chọn object trước và sau khi sửa: 0 khác biệt trên 20 000 cảnh ngẫu nhiên.
