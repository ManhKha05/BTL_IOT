# Offline TTS (Piper) – đề xuất sửa bài

Nguồn số liệu: `server/results/tts_bench/tts_bench_summary_20261203_134205.csv` (60 câu thực tế: 30 mô tả cảnh, 30 đọc chữ; 1 lần/câu; đo qua `tts_service.generate_speech`, tắt cache).
Script: `server/scripts/bench_tts.py`, bộ câu `server/scripts/tts_bench_sentences.csv`.

## 1. Kết quả benchmark

Máy đo: Intel Core i5-11400H (thế hệ 11), 12 luồng logic, CPU-only. **KHÁC** laptop i5-7200U / 12 GB trong bài.

| Engine | n | Median (s) | p95 (s) | Max (s) | Median RTF |
|---|---|---|---|---|---|
| Piper vi_VN-vais1000-medium (offline) | 60 | 0.168 | 0.353 | 0.517 | 0.062 |
| – nhận diện (30) / đọc chữ (30) | | 0.189 / 0.148 | 0.369 / 0.339 | | |
| Piper + cache (câu lặp) | 60 | 0.001 | 0.002 | 0.004 | – |
| gTTS (online) | 60 | 0.415 | 0.675 | 1062 | 0.082 |
| Edge-TTS (online, lượt 1) | 60 | 10.63 | 27.59 | 926.7 | 2.37 |

Lưu ý khi dùng số:
- **Chỉ dùng median/p95**, không dùng mean (mean Edge-TTS 27.2 s và gTTS 18.1 s bị ngoại lai 926 s / 1062 s làm lệch).
- Lượt Edge-TTS này **không sạch**: 22/60 lần Edge-TTS lỗi rồi rơi xuống gTTS (latency gồm cả các lần thử thất bại). Nguyên nhân tìm được: code cũ thêm tiền tố `... , ` vào câu, và giọng vi-VN của Edge-TTS trả "No audio was received" với tiền tố này. Đã sửa trong `tts_service.py` (Edge không dùng tiền tố nữa). Lượt chạy lại sau khi sửa chưa có file kết quả (bị ngắt giữa chừng; Edge vẫn chập chờn từ máy này). **Không nên trích số Edge-TTS của lượt này vào bài**; dùng số đã có trong bài (median 9.53 s / 3.02 s, đo trên máy i5-7200U) làm đối chứng, và chạy lại Edge bằng `python scripts/bench_tts.py --engines edge --label edge-fixed --no-cache-pass` trước khi nộp.
- Piper chỉ dùng được giọng `vi_VN-vais1000-medium` (hai giọng 25hours/vivos mất dấu thanh với espeak-ng mới). MMS-TTS chưa được tích hợp/đo.
- Chưa đo trên i5-7200U. Với RTF 0.06, kể cả máy chậm gấp 5 lần vẫn dưới 1 s, nhưng đó chỉ là suy luận; cần đo lại trên đúng máy trong bài.

## 2. Tương thích firmware

Firmware phát MP3 qua `AudioGeneratorMP3` (thư viện ESP8266Audio) → `AudioOutputI2S` → MAX98357A, nguồn `AudioFileSourceHTTPStream` + buffer 16 KB. File Piper là MP3 MPEG-2 Layer III, 22.05 kHz, mono, 48 kbps (nén bằng lameenc), cùng họ với MP3 gTTS (MPEG-2, mono) mà firmware đã phát được; phần khoảng lặng 0.8 s chèn ở miền PCM. Mới kiểm tra header và đọc code, **chưa thử trên thiết bị thật**.

## 3. Câu tiếng Anh dán vào bài

### 3.1 Mục "Speech Synthesis and Output" (thay đoạn hiện tại)

> Output text is synthesized into Vietnamese speech on the server by Piper [X], a VITS-based neural text-to-speech engine exported to ONNX and executed on the CPU through ONNX Runtime, using the single-speaker Vietnamese voice vais1000 (medium quality). The waveform is compressed to a 22.05 kHz mono MP3 (48 kbit/s) after 0.8 s of leading silence, which gives the MAX98357A amplifier and the I2S buffer time to settle, and is streamed to the speaker without buffering the whole file in RAM. Because synthesis runs locally, speech generation no longer depends on network conditions. Recently synthesized sentences, including fixed status messages such as the no-text and no-detection prompts, are served from a phrase cache keyed by engine, voice, speed, and text. If the local engine fails, the server falls back to Edge-TTS [15] and then to gTTS (12 s timeout).

[X] = repository Piper (rhasspy/piper, nay là OHF-Voice/piper1-gpl) hoặc công bố chính thức nếu có; chỉ trích dẫn repository/công bố thật, kiểm tra lại URL và ngày truy cập trước khi nộp. Giọng vais1000: trích nguồn dữ liệu/giấy phép đúng như model card của giọng.

### 3.2 Bảng VIII (thay dòng Edge-TTS bằng Piper; tính lại tổng server)

Giữ nguyên các dòng upload, YOLO-World/OCR, Gemini. Tổng = tổng median từng giai đoạn (cùng quy ước chú thích c của bài).

| Stage | Recognition (20 runs) | Text Reading (30 runs) |
|---|---|---|
| Wi-Fi upload (avg. payload) | 0.28 | 0.53 |
| Wi-Fi upload (UXGA max) | 0.97 | 0.97 |
| YOLO-World / OCR inference | 0.18 | 3.22 |
| Scene description (Gemini) | 7.55 | – |
| Offline speech synthesis (Piper) | 0.19 | 0.15 |
| Server-side total (sum of medians) | 7.92 | 3.37 |
| Total end-to-end (avg. / max) | ≥ 8.20 / 8.89 | ≥ 3.90 / 4.34 |

Tính toán: nhận diện 0.18 + 7.55 + 0.19 = 7.92 (trước đây 17.26); đọc chữ 3.22 + 0.15 = 3.37 (trước đây 6.24). End-to-end = tổng server + upload trung bình / UXGA (7.92+0.28=8.20; 7.92+0.97=8.89; 3.37+0.53=3.90; 3.37+0.97=4.34). Tỷ trọng TTS: 2.4% (0.19/7.92) và 4.5% (0.15/3.37).

Ghi chú dưới bảng (thêm): "Piper latency was measured on 60 sentences from the two functions on an Intel Core i5-11400H CPU (12 threads), not on the i5-7200U laptop used for the other stages; the other rows are from the original evaluation. Online Edge-TTS medians in the original evaluation were 9.53 s and 3.02 s."

Đoạn bình luận sau bảng (thay đoạn "Online Edge-TTS accounted for ~55%…"):

> Replacing online Edge-TTS with local Piper synthesis reduced the median speech-synthesis time to 0.19 s (recognition) and 0.15 s (text reading), with a 95th percentile of 0.37 s and 0.34 s and a maximum of 0.52 s over 60 sentences, versus a median of 9.53 s and 3.02 s and several runs above 20 s for Edge-TTS in the original evaluation. Speech synthesis therefore falls from 48–55% to 2–5% of server latency and no longer contributes a network-dependent tail; the remaining latency is dominated by the Gemini calls (7.55 s for scene description and 3.22 s for OCR). Repeated phrases are returned from the cache in about 1 ms.

### 3.3 Cách viết trung thực về máy đo (chọn một)

1. **Khuyến nghị:** chạy lại benchmark Piper trên i5-7200U và báo số đó trong Bảng VIII; nêu thêm máy i5-11400H trong ghi chú nếu muốn.
2. Nếu không kịp: báo rõ host của số Piper (như ghi chú ở 3.2), nói đây là cận trên ước lượng độ trễ cho máy cũ và không gộp thành "end-to-end đã đo trên cùng máy". Bảng cần ghi đúng chữ "≥" cho tổng.
3. Không trình bày tổng 7.92 s / 3.37 s như số đo trên một máy duy nhất.

### 3.4 Abstract (thay câu cuối về độ trễ)

> Compositional sums of per-stage server medians reach 7.92 s for obstacle recognition and 3.37 s for text reading after replacing online speech synthesis with local Piper synthesis (median 0.15–0.19 s, versus 3.02–9.53 s for online Edge-TTS), which reduces speech synthesis from 48%–55% to 2%–5% of server latency; remote vision-language calls are now the dominant cost, and domain-specific detector fine-tuning remains a primary optimization target.

Cũng đổi Keywords/giới thiệu nếu có chỗ nói TTS là điểm nghẽn chính; số liệu đóng góp trong phần mở đầu cần cập nhật tương ứng (17.26 → 7.92; 6.24 → 3.37).

### 3.5 Conclusion

Thay vế "identifying online speech synthesis (48%–55% …) … as the primary bottlenecks" bằng:

> … while showing that replacing online speech synthesis with local Piper synthesis cuts median synthesis time to 0.15–0.19 s and server-side totals to 7.92 s (recognition) and 3.37 s (text reading); remote Gemini inference and low zero-shot recall on cluttered sidewalk obstacles are now the primary bottlenecks.

Future work: bỏ mục (ii) "deploy local offline Vietnamese TTS and phrase caching" (đã làm); thay bằng "evaluate additional offline Vietnamese voices and a mean-opinion-score listening test with visually impaired users" (Piper hơi máy hơn Edge-TTS, chưa đánh giá chất lượng giọng).

### 3.6 Discussion / Limitations

> Offline synthesis trades some naturalness for latency and availability: the Piper voice is less expressive than the neural voices of Edge-TTS, and speech quality was not evaluated with listeners. Latency of the local engine was measured on a newer CPU than the one used for the remaining stages.

## 4. Thay đổi code (để người viết bài đối chiếu)

- `server/app/services/tts_service.py`: engine `piper` (+ cache, prewarm, dự phòng Edge→gTTS); Edge không còn tiền tố `... , `.
- `server/app/core/config.py`: khóa mới `PIPER_VOICE`, `PIPER_MODEL_DIR`, `PIPER_MP3_BITRATE`, `TTS_CACHE_*` (không đổi khóa có sẵn).
- `server/app/main.py`: nạp sẵn Piper và tạo cache câu cố định lúc khởi động.
- `requirements.txt`: `piper-tts`, `lameenc`; `server/.env.example` và `.gitignore` (thư mục giọng `server/models/piper/`).
- Tải giọng: `python -m piper.download_voices vi_VN-vais1000-medium --download-dir server/models/piper`, rồi đặt `TTS_ENGINE=piper` và `OCR_TTS_ENGINE=piper`.
- License: `piper-tts` GPL-3.0; `lameenc` LGPL-3.0; giấy phép dữ liệu giọng vais1000 cần kiểm tra theo model card trước khi nộp.
