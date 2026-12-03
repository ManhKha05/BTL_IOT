# Hướng dẫn gán nhãn — HN-ChestCam

Phiên bản: v1.0. Mọi thay đổi phải ghi vào §8 (changelog) và tăng số phiên bản.

## 1. Bộ lớp gán nhãn

Detector dùng **25 prompt** (`VIETNAM_STREET_CLASSES` trong `server/app/services/object_detection_service.py`). Trong đó có những prompt đồng nghĩa (`stairs`/`staircase`, `potted plant`/`flower pot`), mà server cũng gộp lại khi đọc tiếng Việt (`VIETNAMESE_LABELS`). Vì vậy nhãn được gán theo **23 lớp ngữ nghĩa chuẩn**, cộng 1 lớp phụ `other_obstacle`. Để chấm điểm detector, prompt được ánh xạ sang lớp chuẩn theo bảng dưới (cột "Prompt detector"). Ánh xạ này đã có sẵn trong `classes.yaml`.

| id | Lớp chuẩn | Prompt detector (gộp) | Nhóm (Bảng VI) | Tiếng Việt |
|---|---|---|---|---|
| 0 | person | person | People & vehicles | người |
| 1 | motorcycle | motorcycle | People & vehicles | xe máy |
| 2 | car | car | People & vehicles | ô tô |
| 3 | bicycle | bicycle | People & vehicles | xe đạp |
| 4 | bus | bus | People & vehicles | xe buýt |
| 5 | truck | truck | People & vehicles | xe tải |
| 6 | trash_bin | trash bin | Sidewalk obstacles | thùng rác |
| 7 | traffic_cone | traffic cone | Sidewalk obstacles | cọc tiêu |
| 8 | planter | potted plant, flower pot | Sidewalk obstacles | chậu cây |
| 9 | road_barrier | road barrier | Sidewalk obstacles | rào chắn |
| 10 | fence | fence | Sidewalk obstacles | hàng rào |
| 11 | bollard | bollard | Sidewalk obstacles | cột chắn |
| 12 | utility_pole | utility pole | Sidewalk obstacles | cột điện |
| 13 | stairs | stairs, staircase | Structures & navigation | cầu thang |
| 14 | steps | steps | Structures & navigation | bậc thềm |
| 15 | door | door | Structures & navigation | cửa |
| 16 | crosswalk | crosswalk | Structures & navigation | vạch sang đường |
| 17 | traffic_light | traffic light | Structures & navigation | đèn giao thông |
| 18 | stop_sign | stop sign | Structures & navigation | biển dừng |
| 19 | chair | chair | Amenities & animals | ghế |
| 20 | bench | bench | Amenities & animals | ghế dài |
| 21 | dog | dog | Amenities & animals | chó |
| 22 | cat | cat | Amenities & animals | mèo |
| 23 | other_obstacle | *(không có prompt)* | — (ngoài từ vựng) | vật cản khác |

> **Lưu ý về độ lệch giữa bài báo và code:** bài báo (Mục IV-B) liệt kê *guardrails* và gọi nhóm 2 là 7 lớp; code không có `guardrail` mà có `bollard`, `potted plant`/`flower pot`. Bảng trên **bám theo code**. Lan can/guardrail được gán là `fence` (xem §3). Phiên `paper-code-sync` đang lo việc thống nhất phần này.

`other_obstacle` dùng cho vật cản thật trên lối đi mà không thuộc lớp nào ở trên: xe đẩy hàng rong, gánh hàng, biển quảng cáo chữ A, đống vật liệu, ổ gà sâu, cây đổ, bậc nắp cống nhô lên. Lớp này **không** dùng để chấm điểm detector mà dùng để đo **tỷ lệ vật cản nằm ngoài từ vựng**, một con số quan trọng để biện luận vì sao vẫn cần cảm biến siêu âm.

## 2. Định dạng và công cụ

- **Định dạng xuất:** YOLO (`<id> <xc> <yc> <w> <h>`, chuẩn hoá 0–1), mỗi ảnh một file `.txt` cùng tên. Ảnh không có đối tượng vẫn phải có file `.txt` rỗng.
- **Công cụ khuyến nghị:** **CVAT** (cài bằng Docker trên máy nhóm, hoặc app.cvat.ai bản free). Chỉ upload ảnh **đã làm mờ** lên CVAT cloud. Ảnh gốc chỉ gán nhãn trên CVAT/Label Studio chạy local.
  - CVAT: tạo project với nhãn theo đúng thứ tự id ở trên, thêm thuộc tính (§5), export "YOLO 1.1".
  - Label Studio: template "Object Detection with Bounding Boxes", export "YOLO". **Kiểm tra lại thứ tự id** vì Label Studio sắp xếp lớp theo bảng chữ cái. Chạy `split_dataset.py remap --labels <thư mục> --from-names labelstudio_classes.txt` để đổi về đúng id.
- **Gán trước bằng máy (pre-label):** được phép chạy YOLO-World để gợi ý hộp, nhưng người gán nhãn phải duyệt **từng hộp**. Ghi `prelabel=yes` trong log project. Không dùng pre-label cho tập test nếu tập test dùng để so sánh chính YOLO-World, vì như vậy dễ thiên lệch theo detector. **Tập test phải gán tay từ đầu.**

## 3. Quy tắc vẽ hộp

1. **Hộp ôm sát** phần nhìn thấy của vật (không đoán phần bị che). Sai số chấp nhận được khoảng 2–3 px ở UXGA.
2. **Kích thước tối thiểu:** bỏ qua vật có cạnh ngắn dưới **20 px** ở ảnh 1600×1200 (≈1,25% chiều rộng). Ở khoảng cách đó vật không liên quan tới an toàn và gần như không gán được ổn định.
3. **Bị che:** vẫn gán nếu nhìn thấy ít nhất khoảng 25% và vẫn nhận ra được lớp. Đánh dấu thuộc tính `occluded`.
4. **Bị cắt mép ảnh:** vẫn gán, đánh dấu `truncated` (liên quan tới hệ số phạt mép π_e = 0,55 trong công thức ưu tiên).
5. **Đám đông / hàng xe máy dày đặc:** gán từng chiếc nếu tách được. Nếu không tách được (quá 8 chiếc chồng lên nhau) thì vẽ **một hộp nhóm** và đánh `group=true`. Hộp nhóm được loại khỏi phép tính AP (giống `iscrowd` của COCO).
6. **Người ngồi trên xe máy/xe đạp:** gán **cả hai**, hộp người và hộp xe riêng. Bước ghép "person riding a motorcycle" là của server, không phải của nhãn.
7. **Phản chiếu, hình in trên poster, người trong màn hình:** **không** gán.

### Các cặp lớp dễ nhầm

| Cặp | Quy tắc |
|---|---|
| stairs vs steps | **stairs**: từ 4 bậc trở lên, hoặc có tay vịn. **steps**: 1–3 bậc, bậc thềm trước nhà/cửa hàng, mép vỉa hè cao trên 10 cm. |
| fence vs road_barrier | **fence**: cố định (tường rào sắt, lưới B40, lan can/guardrail). **road_barrier**: di động hoặc tạm thời (rào nhựa thi công, barie, rào sắt di động). |
| bollard vs utility_pole | **bollard**: cột thấp dưới ~1,2 m chặn xe. **utility_pole**: cột điện, cột đèn, cột viễn thông cao. |
| planter vs other_obstacle | Chậu, bồn cây di động hoặc xây trên vỉa hè → `planter`. Gốc cây xanh trồng dưới đất **không** gán (code không có lớp `tree`). Nếu thân cây chắn lối đi thì gán `other_obstacle`, thuộc tính `subtype=tree`. |
| chair vs bench | `bench`: chỗ ngồi dài cho từ 2 người trở lên. Ghế nhựa quán trà đá, ghế đẩu → `chair`. |
| trash_bin | Gồm thùng rác công cộng, xe gom rác đẩy tay. Túi rác để dưới đất → `other_obstacle`. |
| door | Chỉ gán cửa ra vào thật (cửa kính, cửa cuốn đang mở/đóng) nằm trong khoảng 5 m. Cửa sổ thì không gán. |
| crosswalk | Hộp ôm phần vạch nhìn thấy trên ảnh. Vạch mờ vẫn gán, đánh `occluded` nếu bị xe che. |

## 4. Gán nhãn hai lượt và độ đồng thuận

- Mỗi ảnh được **một người gán** và **một người khác duyệt**.
- **20% ảnh** (chọn ngẫu nhiên, phân tầng theo tuyến) được **hai người gán độc lập**. Trên tập đó tính:
  - mức đồng thuận về hộp: tỷ lệ cặp hộp ghép được với IoU ≥ 0,5 và cùng lớp (F1 giữa hai người gán);
  - mức đồng thuận về lớp cho các cặp hộp đã ghép: **Cohen's κ**;
  - mức đồng thuận về "vật quan trọng nhất" (§6): **Cohen's κ** (hoặc Fleiss' κ nếu có từ 3 người chấm trở lên).
- Ngưỡng chấp nhận: F1 hộp ≥ 0,85 và κ lớp ≥ 0,80. Nếu không đạt thì họp thống nhất, sửa guideline (§8), rồi gán lại lô đó.
- Báo cáo các con số này trong bài (xem `docs/paper_changes/dataset-userstudy.md`).

## 5. Thuộc tính bổ sung cho mỗi hộp

| Thuộc tính | Giá trị | Dùng cho |
|---|---|---|
| `occluded` | bool | phân tích recall theo mức che |
| `truncated` | bool | đối chiếu với hệ số phạt mép π_e |
| `group` | bool | loại khỏi AP |
| `in_path` | bool — vật nằm trong **hành lang đi tới**: phần đáy hộp nằm giữa 0,33W–0,67W **và** người chú thích đánh giá là vật nằm trên lối đi của người đeo | đánh giá tính năng chỉ hướng/hành lang |
| `distance_bin` | `near` (<1,5 m) / `mid` (1,5–4 m) / `far` (>4 m), ước lượng bằng mắt | đối chiếu với vùng cảnh báo siêu âm 150 cm |
| `subtype` | chữ tự do (chỉ cho `other_obstacle`) | thống kê vật ngoài từ vựng |

YOLO txt không chứa được thuộc tính, nên thuộc tính được lưu trong file export CVAT XML / Label Studio JSON và chuyển thành `attributes.csv` (`image_id, box_idx, class_id, occluded, truncated, group, in_path, distance_bin, subtype`).

## 6. Quy tắc chấm "vật quan trọng nhất" (MIO — most important object)

> **Dùng chung với phiên `detector-ablation`.** Mọi thay đổi quy tắc phải được hai phiên thống nhất.

Mục đích: tạo **nhãn vàng do người chấm** cho câu hỏi "nếu chỉ được nói một vật, thiết bị nên nói vật nào?". Nhãn này dùng để đo **top-1 / top-2 agreement** của công thức ưu tiên (5)–(6) và để làm ablation trọng số/ngưỡng. Người chấm **không** được xem đầu ra của thuật toán khi chấm.

**Đặt mình vào vị trí** người khiếm thị đang đi thẳng với tốc độ ~1 m/s, đang dùng gậy trắng, vừa bấm nút hỏi. Chọn **một** hộp là MIO, và tuỳ chọn chọn thêm **một** hộp là MIO-2, theo thứ tự ưu tiên sau:

1. **Nguy hiểm tức thời trên lối đi:** vật trong hành lang (`in_path=true`) ở khoảng cách `near`, nhất là khi có thể gây ngã (stairs, steps đi xuống, `other_obstacle` sát mặt đất) hoặc đang chuyển động về phía người đeo (xe máy, xe đạp, ô tô đang chạy).
2. **Vật cản trên lối đi ở khoảng cách `mid`**, ưu tiên vật **gậy trắng khó phát hiện**: vật treo hoặc nhô ngang ngực/đầu (barie nâng, cành cây, biển), vật thấp nhưng rộng.
3. **Điểm điều hướng hữu ích** khi lối đi trống: crosswalk, traffic light, door, stairs ở phía trước.
4. **Vật ngoài hành lang** (trái/phải) chỉ được chọn khi lối đi hoàn toàn trống, và chọn vật gần nhất.
5. Hoà điểm: chọn vật **gần hơn**, rồi tới vật **lớn hơn** trên ảnh.

Các trường hợp đặc biệt:
- Ảnh **không có vật đáng nói** thì ghi `MIO=none`. Thuật toán đúng khi nó cũng không nói gì, hoặc chỉ nói vật có điểm thấp hơn ngưỡng 0,35.
- Nếu MIO là `other_obstacle` (ngoài từ vựng) thì ghi nhận riêng. Detector không thể đúng ở các ảnh này; báo cáo tỷ lệ của chúng.
- Hộp `group` có thể là MIO (ví dụ "hàng xe máy đỗ kín vỉa hè").

**Lưu kết quả** vào `mio_labels.csv`: `image_id, rater_id, mio_box_idx, mio2_box_idx, confidence(1-3), note`. `box_idx` là thứ tự dòng (bắt đầu từ 0) trong file YOLO txt của ảnh.

**Chỉ số chính (detector-ablation tính):**
- *Top-1 MIO accuracy:* vật thuật toán nói đầu tiên trùng MIO, tức IoU ≥ 0,5 với hộp MIO và cùng lớp chuẩn;
- *Top-2 hit:* MIO nằm trong hai vật được nói;
- *None accuracy:* với ảnh `MIO=none`;
- tính riêng hai trường hợp: dùng **hộp ground-truth** làm đầu vào (cô lập công thức ưu tiên) và dùng **hộp của detector** (đo cả chuỗi xử lý).

Tối thiểu **2 người chấm** MIO trên toàn bộ tập test. Báo cáo κ giữa hai người. Ảnh hai người chấm khác nhau thì người thứ ba phân xử; giữ cả nhãn gốc để tính κ.

## 7. Quy trình làm việc đề xuất

1. Làm mờ (§4 của README), sau đó tạo project CVAT, nạp ảnh đã làm mờ theo lô 50 ảnh.
2. Buổi hiệu chỉnh: cả nhóm cùng gán 20 ảnh, so sánh, sửa guideline.
3. Gán nhãn chính và duyệt chéo.
4. Gán độc lập 20% ảnh, tính κ (`split_dataset.py agreement --a <thư mục A> --b <thư mục B>`).
5. Chấm MIO trên tập test.
6. `split_dataset.py split` chia tập, sinh thống kê, đóng băng phiên bản `v1.0`.

## 8. Changelog
- v1.0 (2026-12): bản đầu tiên.
