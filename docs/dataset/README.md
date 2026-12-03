# HN-ChestCam — bộ ảnh vỉa hè Hà Nội từ camera đeo ngực

Bộ ảnh OV2640 (ESP32-CAM) chụp ở độ cao ngực trên vỉa hè Hà Nội, gán nhãn theo 23 lớp chuẩn ánh xạ từ 25 prompt YOLO-World, cộng 1 lớp `other_obstacle`.

| File | Nội dung |
|---|---|
| [collection_protocol.md](collection_protocol.md) | Cách thu ảnh: tuyến, khung giờ, độ cao, cách đi, metadata, quyền riêng tư |
| [annotation_guidelines.md](annotation_guidelines.md) | Bộ lớp, quy tắc vẽ hộp, độ đồng thuận, quy tắc "vật quan trọng nhất" (MIO) |
| [classes.yaml](classes.yaml) | Cấu hình YOLO + ánh xạ prompt → lớp + nhóm theo Bảng VI |
| [metadata_template.csv](metadata_template.csv) | Mẫu metadata mỗi ảnh |
| `tools/capture_server.py` | Nhận và lưu ảnh JPEG gốc từ firmware chưa sửa (chỉ dùng thư viện chuẩn) |
| `tools/anonymize.py` | Làm mờ mặt và biển số, xoá EXIF, xuất ảnh review và log |
| `tools/split_dataset.py` | `split` / `stats` / `agreement` / `remap` |

## Quy trình

1. Thu ảnh bằng `capture_server.py`, lưu vào ổ mã hoá (`collection_protocol.md`).
2. Điền `metadata.csv` và đánh dấu ảnh cần loại.
3. **Làm mờ** (§4 bên dưới).
4. Gán nhãn bằng CVAT, chạy `split_dataset.py agreement` trên 20% ảnh gán đôi, rồi chấm MIO trên tập test.
5. `split_dataset.py split` (chia theo lượt đi = phiên × tuyến, tỷ lệ 60/15/25), sau đó `stats`.

## 4. Làm mờ mặt và biển số

```powershell
pip install -r docs/dataset/tools/requirements.txt
python docs/dataset/tools/anonymize.py --in data/raw/S01 --out data/anon/S01 --yunet models/face_detection_yunet_2023mar.onnx --yolo-world server/models/yolov8s-worldv2.pt --person-heads
```

Quy tắc phát hành:
- (a) chạy script với YuNet + YOLO-World + `--person-heads`;
- (b) một người xem **100%** ảnh trong `_review/`; vùng bị sót thì ghi vào `manual.csv` rồi chạy lại với `--manual-boxes`;
- (c) người thứ hai kiểm tra ngẫu nhiên 10% ảnh;
- (d) chỉ ảnh trong `data/anon` mới được upload, chia sẻ hoặc gửi lên cloud.

Model YuNet lấy từ repo `opencv_zoo` (models/face_detection_yunet).

## License (đề xuất)

- Ảnh đã làm mờ + nhãn: **CC BY-NC 4.0**. Cấm dùng cho nhận dạng danh tính và giám sát người (ghi trong DATASHEET).
- Script: theo license của repo.
- Ảnh gốc: **không phát hành**.

## Còn thiếu (chưa viết)
`DATASHEET.md` (theo mẫu Datasheets for Datasets) — xem ghi chú bàn giao.
