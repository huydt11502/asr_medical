# Rà soát v1 theo R1 đã nộp và hướng dẫn G2

Phạm vi: báo cáo R1 đã nộp, hướng dẫn G2 và mã/kết quả tuần 1. R1 là tài liệu lịch sử đã nộp; các đính chính dưới đây không thay đổi file đã gửi hoặc kết quả gốc.

## Đính chính và giới hạn

- R1 ghi “20 câu có WER > 75%”. File `worst20.json` của lần chạy lưu riêng cho thấy đó là **20 câu có WER theo câu cao nhất** sau v0.1: cao nhất bằng 75%, không có câu nào lớn hơn 75%. Không suy ra tất cả 20 câu vượt ngưỡng. Xem [nhận xét 20 câu](phan_tich_20_cau_test_r1.md).
- R1 đánh dấu mục thống kê dữ liệu là “Đạt” nhưng cũng ghi chưa thống kê thuật ngữ y khoa. Với đầy đủ yêu cầu mục này, tình trạng chính xác hơn là **Một phần**. Danh sách 12 từ chỉ là ví dụ, không phải MTER; xem [data/terms](../../data/terms/README.md).
- Mục tóm tắt VietMed trong R1 ghi năm 2023 và arXiv `2309.15869`; cần sửa trích dẫn khi dùng lại. Bài VietMed là Khai Le-Duc (2024), LREC-COLING 2024; đối chiếu [bài gốc](https://aclanthology.org/2024.lrec-main.1509/).
- Nhận định R1 rằng chưa có nhãn để trích xuất thông tin y khoa cần cập nhật: G2 dẫn VietMed-NER, có nhãn thực thể trên câu VietMed. Repo chưa tải/đối chiếu bộ này và chưa tính MTER.
- 11,91% là WER sau chuẩn hóa v0.1 của **200 câu đầu**, không phải WER toàn bộ VietMed-test. Không dùng mẫu test để chọn mô hình, điều chỉnh tham số hay xây dựng quy tắc chuẩn hóa. So sánh chênh lệch giọng cần xem bảng chéo với người nói và điều kiện ghi: trong pilot, giọng và điều kiện ghi trùng khít.
- Hai `speakerID` ViMD trùng giữa valid và test là trùng mã, chưa đủ bằng chứng kết luận cùng người; cần kiểm tra thêm.
- `requirements.txt` chỉ khai báo các thư viện cần cho thống kê và pilot đã đưa vào repo; chưa khai báo `peft` và `accelerate` cho tinh chỉnh. R1 ghi đã chuẩn bị môi trường Colab/Kaggle; repo hiện tại chưa đủ bằng chứng để xác nhận hai môi trường đó hoặc phần LoRA đã được kiểm thử.

## File theo câu và khả năng tái lập

Lần chạy R1 gốc lưu `predictions.json` gồm ID, câu chuẩn, câu dự đoán và WER theo câu. Script [export_r1_predictions.py](../../scripts/export_r1_predictions.py) ghép thêm metadata từ VietMed-test đúng revision, kiểm tra câu chuẩn, rồi xuất JSONL mới ở ngoài repo. Không sửa file gốc và không chạy lại mô hình. Repo hiện chỉ chứa chỉ số tổng hợp; file theo câu chưa được nộp qua GitHub.

G2 yêu cầu nộp dự đoán theo câu. Cần thống nhất với Thầy cách chia sẻ file chứa transcript trong repo private hoặc kênh riêng sau khi kiểm tra điều kiện chia sẻ. Không xem bản pilot này là output cho các mô hình toàn tập tuần 2.

Mã pilot và hàm chuẩn hóa còn khớp SHA-256 trong cấu hình lần chạy, nhưng lúc chạy gốc chưa có commit. Mô hình lần chạy mới lấy revision mặc định, cần đối chiếu revision đã ghi. Script pilot chưa xử lý an toàn toàn bộ câu dài hơn 30 giây và chưa chạy theo lô; không dùng làm pipeline toàn tập khi chưa sửa và kiểm thử.

## Hướng tuần 2 theo G2

1. Thống kê bảng chéo VietMed-test theo giọng, người nói, điều kiện ghi để biết giới hạn so sánh.
2. Xây dựng và kiểm thử chuẩn hóa v0.2 từ train/dev; ghi phiên bản, áp dụng như nhau cho câu chuẩn và câu dự đoán.
3. Xây dựng pipeline baseline có xử lý audio dài, chạy theo lô và lưu dự đoán/metadata: ba mô hình trên toàn bộ VietMed-test và tập con ViMD theo G2.
4. Đọc giấy phép VietMed-NER, đối chiếu câu với VietMed-L test; dùng tám loại nhãn G2 quy định để tính MTER, kiểm tay và tránh rò rỉ test vào danh sách gợi ý.
5. Ghi bằng chứng, cấu hình, thời gian, kết quả và việc chưa xong vào R2; nộp trước 20:00 ngày 27/12/2026 theo G2.
