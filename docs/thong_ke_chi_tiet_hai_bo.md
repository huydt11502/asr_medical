# Thống kê tổng quan VietMed-L và ViMD

Thống kê trên hai phiên bản dữ liệu đã tải. VietMed dùng train/dev/test; ViMD dùng train/valid/test. Tổng thời lượng VietMed tính từ cột `duration`, ViMD tính từ số mẫu và tần số lấy mẫu của audio. Lấy hai chữ số thập phân nên tổng các ô có thể chênh số làm tròn.

Nguồn dữ liệu: [VietMed](https://huggingface.co/datasets/leduckhai/VietMed), [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset). Mã và dữ liệu tổng hợp: `scripts/dataset_overview.py`, `results/tables/dataset_overview.json`.

## VietMed-L

| Chỉ tiêu | Train | Dev / valid | Test | Tổng |
| --- | --- | --- | --- | --- |
| Số câu | 2.773 | 2.912 | 3.437 | 9.122 |
| Số giờ | 4,80 | 4,96 | 6,02 | 15,78 |
| Mã người nói duy nhất | 13 | 21 | 27 | 61 |
| Token cách khoảng trắng (v0.1) | 68.776 | 70.546 | 77.492 | 216.814 |
| Token duy nhất (v0.1) | 1.741 | 1.998 | 2.120 | 2.815 |

**Độ dài đoạn âm thanh**, toàn bộ các tập:

| Khoảng thời lượng | Số câu | Tỷ lệ |
| --- | --- | --- |
| <5 | 121 | 1,33% |
| 5-<10 | 8.965 | 98,28% |
| 10-<20 | 35 | 0,38% |
| >=20 | 1 | 0,01% |

**Nhãn giọng / vùng** theo dữ liệu gốc:

| Nhãn gốc | Train | Dev / valid | Test | Tổng câu | Tỷ lệ câu | Tổng giờ |
| --- | --- | --- | --- | --- | --- | --- |
| South East | 1.406 | 1.133 | 750 | 3.289 | 36,06% | 5,63 |
| North | 1.246 | 1.323 | 693 | 3.262 | 35,76% | 5,66 |
| South West | 0 | 340 | 1.164 | 1.504 | 16,49% | 2,61 |
| South Central Coast | 0 | 0 | 809 | 809 | 8,87% | 1,42 |
| Central Highland | 121 | 116 | 0 | 237 | 2,60% | 0,41 |
| North Central Coast | 0 | 0 | 21 | 21 | 0,23% | 0,04 |

**Điều kiện ghi âm** theo dữ liệu gốc:

| Nhãn gốc | Train | Dev | Test | Tổng câu | Tỷ lệ câu | Tổng giờ |
| --- | --- | --- | --- | --- | --- | --- |
| Tel | 1.188 | 1.479 | 607 | 3.274 | 35,89% | 5,56 |
| Consultation | 1.585 | 458 | 446 | 2.489 | 27,29% | 4,34 |
| Talkshow | 0 | 143 | 730 | 873 | 9,57% | 1,53 |
| Book | 0 | 832 | 0 | 832 | 9,12% | 1,47 |
| Podcast | 0 | 0 | 766 | 766 | 8,40% | 1,33 |
| Lectures | 0 | 0 | 384 | 384 | 4,21% | 0,69 |
| News | 0 | 0 | 312 | 312 | 3,42% | 0,54 |
| Diagnosis | 0 | 0 | 192 | 192 | 2,10% | 0,33 |

**Nhãn giới tính** là số câu, không phải số người nói:

| Nhãn gốc | Train | Dev / valid | Test | Tổng câu |
| --- | --- | --- | --- | --- |
| Female | 818 | 982 | 2.322 | 4.122 |
| Male | 1.955 | 1.930 | 1.115 | 5.000 |

## ViMD

| Chỉ tiêu | Train | Dev / valid | Test | Tổng |
| --- | --- | --- | --- | --- |
| Số câu | 15.023 | 1.900 | 2.026 | 18.949 |
| Số giờ | 81,43 | 10,26 | 10,87 | 102,56 |
| Mã người nói duy nhất | 10.291 | 1.320 | 1.344 | 12.953 |
| Token cách khoảng trắng (v0.1) | 981.391 | 125.305 | 132.471 | 1.239.167 |
| Token duy nhất (v0.1) | 4.812 | 2.660 | 2.723 | 5.155 |

**Độ dài đoạn âm thanh**, toàn bộ các tập:

| Khoảng thời lượng | Số câu | Tỷ lệ |
| --- | --- | --- |
| <5 | 173 | 0,91% |
| 5-<10 | 1.171 | 6,18% |
| 10-<20 | 8.654 | 45,67% |
| >=20 | 8.951 | 47,24% |

**Nhãn giọng / vùng** theo dữ liệu gốc:

| Nhãn gốc | Train | Dev / valid | Test | Tổng câu | Tỷ lệ câu | Tổng giờ |
| --- | --- | --- | --- | --- | --- | --- |
| North | 5.913 | 752 | 783 | 7.448 | 39,31% | 40,59 |
| Central | 4.705 | 602 | 623 | 5.930 | 31,29% | 31,47 |
| South | 4.405 | 546 | 620 | 5.571 | 29,40% | 30,50 |

**Điều kiện ghi âm:** bản ViMD này không có cột điều kiện ghi âm tương ứng VietMed; nguồn được mô tả là bản tin của đài tỉnh/thành. Không tự suy ra số liệu về nhiễu hay thiết bị.

**Nhãn giới tính** là số câu, không phải số người nói:

| Nhãn gốc | Train | Dev / valid | Test | Tổng câu |
| --- | --- | --- | --- | --- |
| 0 | 4.209 | 540 | 596 | 5.345 |
| 1 | 10.814 | 1.360 | 1.430 | 13.604 |

## Cách hiểu và giới hạn

- **Số người nói:** đếm giá trị `speaker_name` (VietMed) hoặc `speakerID` (ViMD). Cột tổng là số mã duy nhất trên ba tập, không cộng máy móc các số của từng tập. Cần kiểm tra ý nghĩa và chất lượng mã trước khi kết luận số người thật.

- **Token** là phần tử tách bằng khoảng trắng sau chuẩn hóa v0.1; trong tiếng Việt thường gần với âm tiết, không nhất thiết là “từ” đã tách bằng bộ tách từ. Do quy tắc và phiên bản có thể khác, không đồng nhất số token duy nhất của báo cáo này với số “unique-word” trong bài ViMD.

- Nhãn giới tính ViMD được dataset card mô tả: `0` là nữ, `1` là nam. Đây là nhãn được cung cấp, bảng đếm số câu chứ không đếm số người.

- **Tỷ lệ vùng/điều kiện** tính trên số câu, không phải tỷ lệ số người nói hoặc thời lượng. Nhãn vùng ViMD là nhãn sẵn có của bộ dữ liệu; nhãn VietMed gồm 6 nhóm và chưa tự gom về 3 miền.

- **ViMD có 2 mã speakerID trùng giữa valid và test**; không thấy mã trùng giữa train–valid hoặc train–test. Đây là đối chiếu mã, cần kiểm tra nguyên nhân và xác nhận có phải cùng người thật trước khi kết luận rò rỉ.

- Giờ theo vùng ViMD được cộng trực tiếp từ thời lượng từng đoạn âm thanh.

- Chưa coi 12 ứng viên tại `data/terms/medical_terms_draft.csv` là danh sách đầy đủ các thuật ngữ y khoa.
