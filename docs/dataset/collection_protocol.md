# Giao thức thu ảnh — HN-ChestCam (bộ ảnh vỉa hè Hà Nội từ thiết bị đeo ngực)

> Mục tiêu: thu **300–500 ảnh** chụp bằng chính camera OV2640 của thiết bị, đeo ở ngực, khi đi bộ trên vỉa hè Hà Nội.
> Bộ ảnh dùng để (1) đo **khoảng cách miền** (domain gap) giữa ảnh public trong Bảng VI và ảnh thật của thiết bị,
> (2) làm tập test cố định cho phiên `detector-ablation` (ngưỡng, trọng số ưu tiên),
> (3) nếu đủ ảnh thì fine-tune YOLO-World.
>
> **Quy tắc vàng:** ảnh nào chưa qua bước làm mờ ở [README.md](README.md#4-làm-mờ-mặt-và-biển-số) thì **không** được đưa ra khỏi ổ đĩa của nhóm (kể cả Google Drive chung, Zalo, Messenger).

---

## 1. Cấu hình thiết bị (giữ nguyên trong suốt đợt thu)

| Thông số | Giá trị | Nguồn |
|---|---|---|
| Module | ESP32-CAM AI-Thinker + OV2640 | Bảng I |
| Độ phân giải | UXGA 1600×1200 (có PSRAM), JPEG quality 10 | firmware `initCamera()` |
| Dự phòng không PSRAM | SVGA 800×600, quality 12 → **loại khỏi dataset**, ghi vào log | firmware |
| Hướng ảnh | `vflip=1`, `hmirror=1` (xoay 180°, đúng chiều nhìn) | firmware |
| Khởi động | bỏ 2 frame warm-up, mỗi frame cách 120 ms | firmware |
| Ống kính | ống kính gốc theo module (ghi rõ góc nhìn nếu thay ống kính) | — |
| Vỏ | hộp đeo ngực như bài báo (~85×55×32 mm) | Mục III |

**Không** đổi độ phân giải, chất lượng JPEG, AWB/AEC hay ống kính giữa các buổi. Nếu bắt buộc phải đổi, tăng `device_config_id` trong metadata và ghi lý do.

### Cách lấy ảnh gốc (raw)

Server chính chỉ lưu ảnh *đã vẽ khung* (`save_annotated_image`), không dùng cho dataset được. Có hai cách:

1. **Khuyến nghị — `tools/capture_server.py`:** chạy trên laptop ở cùng cổng (8000) mà firmware đang trỏ tới (`SERVER_BASE`). Script nhận POST raw JPEG ở `/api/process/detect` và `/api/process/ocr`, lưu nguyên byte ảnh cùng file metadata JSON (thời gian, phiên, tuyến), rồi trả JSON `success=false` để firmware **không** phát âm thanh và không phải tắt/bật lại camera. Như vậy chụp liên tiếp được nhanh hơn.
   ```powershell
   python docs/dataset/tools/capture_server.py --out data/raw --session S01 --route R03 --operator A --mount-height-cm 128 --gait normal
   ```
   Bấm nút ngắn trên thiết bị = chụp 1 ảnh.
   Muốn có tiếng "đã chụp" thì thêm `--confirm-mp3 <file.mp3>`, nhưng mỗi lần phát firmware sẽ tắt/bật lại camera, nên chụp chậm hơn khoảng 1 s.
2. Chế độ chụp tự động theo chu kỳ (nếu sau này firmware có) — vẫn dùng `capture_server.py` để nhận.

**Tuyệt đối không** dùng điện thoại chụp thay: như vậy mất đúng thứ cần đo (cảm biến OV2640, góc ngực, rung khi đi).

---

## 2. Thiết kế lấy mẫu

### 2.1 Tuyến đường (8 tuyến, mỗi tuyến 300–600 m)

Mỗi tuyến được chọn cho một **kiểu vỉa hè**. Nhóm điền tên phố thật vào `routes.csv` (cột `route_id, district, street, start_gps, end_gps, type, notes`). Trong dataset công bố chỉ giữ `route_id`, quận và kiểu vỉa hè.

| route_id | Kiểu vỉa hè | Ví dụ khu vực (gợi ý) | Lớp cần thu nhiều |
|---|---|---|---|
| R01 | Phố cổ: hẹp, xe máy đỗ kín | Hoàn Kiếm | motorcycle, person, potted plant, chair |
| R02 | Trục đường lớn: vỉa hè rộng, cột điện | Nguyễn Trãi (gần PTIT), Thanh Xuân | utility pole, bollard, trash bin, bus |
| R03 | Khu chợ / hàng quán | chợ dân sinh gần ký túc xá | chair, person, other_obstacle |
| R04 | Trường học / cổng cơ quan | cổng PTIT, trường THCS | door, fence, road barrier, bicycle |
| R05 | Ngõ / ngách khu dân cư | ngõ Hà Đông, Thanh Xuân | motorcycle, dog, cat, steps |
| R06 | Nút giao có đèn + vạch sang đường | ngã tư lớn | crosswalk, traffic light, car |
| R07 | Công trình đang thi công | đoạn đang rào | traffic cone, road barrier, fence |
| R08 | Toà nhà / ga tàu: cầu thang, bậc thềm | ga Cát Linh – Hà Đông, nhà văn hoá | stairs, steps, door |

### 2.2 Khung thời gian và ánh sáng

| Mã | Khung giờ | Điều kiện | Tỷ lệ mục tiêu |
|---|---|---|---|
| T1 | 07:00–09:00 | sáng, nhiều người và xe | 30% |
| T2 | 11:00–14:00 | nắng gắt, bóng đổ mạnh | 30% |
| T3 | 16:30–18:00 | chiều muộn, ngược sáng | 25% |
| T4 | 18:30–20:00 | đèn đường, ánh sáng yếu | 15% |

Ghi thêm `weather` (nắng / âm u / mưa nhỏ / sau mưa, đường ướt). Không thu khi mưa to: thiết bị không chống nước.

### 2.3 Người đeo, độ cao và cách đi

- **Người đeo:** ít nhất 3 thành viên có chiều cao khác nhau (ví dụ 155 / 165 / 175 cm).
- **Độ cao camera** (đo từ mặt đất tới tâm ống kính bằng thước cuộn, ghi vào `mount_height_cm`). Hai mức:
  - H-low: dây đeo ngắn, camera ngang xương ức thấp (~110–120 cm);
  - H-high: ngang ngực trên (~125–140 cm).
- **Góc nghiêng:** đo bằng app thước thuỷ trên điện thoại áp vào mặt hộp, ghi `pitch_deg` (âm = chúi xuống). Mục tiêu 0° đến −10°.
- **Cách đi (gait):**
  - `normal`: đi đều 1,0–1,3 m/s, bấm chụp khi đang đi;
  - `slow_stop`: đi chậm, dừng lại trước vật cản rồi mới bấm (giống cách người khiếm thị dùng Chức năng 2).
- **Cách cầm:** hai tay buông tự nhiên, không chỉnh hộp ngay trước khi chụp.

### 2.4 Khi nào bấm chụp

Để tránh thiên lệch "chỉ chụp ảnh đẹp":

- **70% ảnh theo nhịp cố định:** cứ khoảng 15 bước (≈10 m) bấm một lần, có hay không có vật cản cũng bấm.
- **30% ảnh theo mục tiêu:** khi có vật cản hoặc cấu trúc thuộc lớp hiếm (stairs, steps, crosswalk, traffic cone, stop sign, dog, cat) cách 1–4 m phía trước.
- Ghi `capture_mode` = `interval` | `targeted`. Báo cáo kết quả riêng cho từng nhóm.

### 2.5 Cỡ mẫu và hạn mức

- Tổng mục tiêu: **400 ảnh giữ lại** sau khi lọc. Thường phải chụp khoảng 480 ảnh vì sẽ loại 10–20%.
- Mỗi tuyến 40–60 ảnh. Mỗi tổ hợp tuyến × khung giờ có ít nhất 8 ảnh. Không tuyến nào vượt 20% tổng số ảnh.
- **Hạn mức tối thiểu số đối tượng** (instance) cho mỗi lớp trong tập test: 30. Riêng stairs, steps, crosswalk, traffic cone: ít nhất 40, vì Bảng VI cho thấy recall nhóm *Structures* chỉ đạt 17,9%.
- Sau mỗi buổi thu, chạy `split_dataset.py stats` (sau khi đã có nhãn) hoặc đếm sơ bộ trên metadata, rồi điều chỉnh tuyến cho buổi sau.

### 2.6 Tiêu chí loại ảnh (ghi lý do vào `exclusion_reason`, không xoá file gốc)

- Nhoè chuyển động tới mức người chú thích không xác định được lớp của vật gần nhất.
- Bị che hơn 50% (tay, dây đeo, áo).
- Ảnh SVGA (thiết bị mất PSRAM) hoặc sai hướng.
- Ảnh trùng gần như hoàn toàn (đứng yên bấm 2 lần).
- Cảnh trong nhà riêng, hoặc người trong ảnh yêu cầu xoá (xem §4).

Ảnh tối, ngược sáng, hơi nhoè **vẫn giữ lại**: đó chính là điều kiện thật mà bài báo cần đo.

---

## 3. Metadata mỗi ảnh

`capture_server.py` tự sinh file `<image_id>.json`. Người thu bổ sung các cột còn lại vào `metadata.csv` (mẫu ở [metadata_template.csv](metadata_template.csv)).

| Trường | Ý nghĩa |
|---|---|
| `image_id` | `S01_R03_0007` (phiên_tuyến_số thứ tự) |
| `session_id`, `route_id`, `time_slot` | xem §2 |
| `timestamp_local` | do capture_server ghi |
| `operator_id` | mã người đeo A/B/C (không ghi tên) |
| `operator_height_cm`, `mount_height_cm`, `pitch_deg` | §2.3 |
| `gait`, `capture_mode` | §2.3, §2.4 |
| `weather`, `lighting` | `day` / `backlit` / `dusk` / `night_streetlight` |
| `device_config_id` | tăng khi đổi phần cứng hoặc cấu hình |
| `width`, `height`, `bytes` | đọc từ JPEG |
| `ultrasonic_cm` | (tuỳ chọn) khoảng cách siêu âm đọc từ Serial lúc chụp, để đối chiếu với nhãn khoảng cách |
| `exclusion_reason` | rỗng nếu giữ |

**Không lưu GPS từng ảnh** trong bản công bố. Toạ độ đầu/cuối tuyến chỉ nằm trong `routes.csv` nội bộ.

---

## 4. Quyền riêng tư khi thu

1. **Thông báo tại chỗ:** người đeo mang thẻ đeo/biển nhỏ ghi: *"Nhóm nghiên cứu PTIT — thu ảnh vỉa hè cho thiết bị hỗ trợ người khiếm thị. Ảnh sẽ được làm mờ mặt và biển số. Liên hệ: <email nhóm>"*.
2. Không chủ đích chụp cận mặt người; không chụp trẻ em làm chủ thể; không chụp vào trong nhà dân, cửa hàng, phòng khám.
3. Nếu có người phản đối: dừng chụp, xoá ngay ảnh của họ trước mặt họ (ghi `exclusion_reason=bystander_request` trong log, không lưu ảnh).
4. Ảnh gốc chỉ lưu ở **một** ổ mã hoá (BitLocker hoặc VeraCrypt) của trưởng nhóm. Ảnh gốc **không** gửi lên Gemini hay bất kỳ dịch vụ cloud nào trong quá trình xây dựng dataset.
5. Ảnh gốc được xoá sau khi bài báo được chấp nhận + 12 tháng. Chỉ giữ bản đã làm mờ.

Cơ sở pháp lý: Nghị định 13/2023/NĐ-CP về bảo vệ dữ liệu cá nhân (hình ảnh khuôn mặt là dữ liệu cá nhân cơ bản) và Luật Bảo vệ dữ liệu cá nhân 2025 (hiệu lực từ 01/01/2026). Nhóm cần hỏi lại phòng KHCN/pháp chế của Học viện để xác nhận yêu cầu cụ thể. Tài liệu này **không** phải tư vấn pháp lý.

---

## 5. Checklist mỗi buổi thu

- [ ] Sạc pin, kiểm tra PSRAM (log Serial báo UXGA)
- [ ] Laptop + hotspot, `capture_server.py` đang chạy đúng `--session/--route`
- [ ] Đo và ghi `mount_height_cm`, `pitch_deg` trước khi đi
- [ ] Đeo thẻ thông báo
- [ ] Chụp 1 ảnh thử ở điểm xuất phát, mở lên xem hướng và độ nét
- [ ] Kết thúc: chép `data/raw/<session>` vào ổ mã hoá, điền `metadata.csv`, ghi các sự cố
