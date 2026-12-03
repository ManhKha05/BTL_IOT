# detector-ablation: đề xuất thay đổi cho mục IV-B / Bảng VI (BẢN NHÁP, chưa có số liệu)

## Trạng thái
- Đã làm xong: `eval/detection/` gồm bảng ánh xạ lớp (`class_mapping.json`), metric mAP@0.5, mAP@0.5:0.95, P/R/F1 theo lớp/nhóm, recall không phân lớp và độ chính xác hướng (`metrics.py`, `evaluate.py`), script chạy model YOLO-World s/m và YOLOv8n COCO (`predict.py`), công cụ dựng lại tập 144 ảnh với seed cố định từ ROD test và COCO val2017 (`gt_tools.py`). Unit test chạy chỉ cần thư viện chuẩn: `python -m unittest discover -s eval/tests -t .` (10/10 test pass).
- Chưa làm: ablation priority (`eval/priority/`: công cụ gán nhãn HTML và `ablation.py`), script fine-tune, chạy với dữ liệu thật.
- Chưa có: vị trí 144 ảnh và nhãn cũ. Máy này chưa cài ultralytics/torch và chưa có file trọng số.

## Đề xuất phương pháp cho bài
1. **Ghép cặp:** ghép theo lớp, tham lam theo confidence, IoU ≥ 0.50. Tính AP theo kiểu COCO (nội suy 101 điểm). mAP@0.5:0.95 lấy trung bình trên IoU 0.50:0.05:0.95. P/R/F1 báo cáo tại ngưỡng production (0.35; riêng stairs 0.07, steps 0.08, stop sign 0.50).
2. **Ánh xạ lớp:** 25 prompt được gộp thành 22 lớp canonical. Các nhóm đồng nghĩa: stairs/staircase/steps, potted plant/flower pot. Ánh xạ nhãn ROD → canonical, có ghi chú các trường hợp mơ hồ (Guard rail → road barrier, Traffic Barrel → traffic cone, Traffic sign không ánh xạ). Bảng đầy đủ in ra bằng `gt_tools stats`.
3. **Baseline:** YOLOv8n COCO, báo cáo trên tập lớp chung với COCO; YOLO-World s và m; YOLO-World s sau fine-tune (nếu chạy được).
4. **Thay câu "direction accuracy 97.7%":** chỉ xét các box TP (IoU ≥ 0.5). So sánh vùng trái/giữa/phải (ngưỡng 0.33W và 0.67W, giống `determine_position`) của box dự đoán với vùng của box GT. Báo cáo n, accuracy, confusion matrix 3×3, và accuracy riêng cho các box có tâm cách biên vùng ≥ 5% W.

## Bảng VI mới (khung, điền số sau khi chạy)
| Model | mAP@0.5 | mAP@0.5:0.95 | mAP@0.5 (COCO-shared) | P | R | F1 | Class-agnostic R | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n (COCO) | | | | | | | | |
| YOLO-World-s (production) | | | | | | | | |
| YOLO-World-m | | | | | | | | |
