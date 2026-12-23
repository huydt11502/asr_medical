# Quy tắc chuẩn hóa chữ

Phiên bản hiện tại: v0.1 (xem `src/thesis_asr/text/normalize.py`).
- Unicode NFC, chữ thường, bỏ dấu câu, gộp khoảng trắng.
- Chưa xử lý: số, ngày tháng, đơn vị, viết tắt y khoa. G2 yêu cầu xây dựng v0.2 trong tuần 2; quy tắc phải lấy từ train/dev, không dùng test để điều chỉnh.
Mọi con số WER ghi kèm phiên bản này; chỉ so sánh các mô hình dưới cùng phiên bản.

## Nguồn và phạm vi

- G1 mục 2.1 và 4.6 yêu cầu nêu quy tắc và so sánh dưới cùng quy tắc; mục 4.5 gợi ý chữ thường, bỏ dấu câu và chuẩn hóa số/đơn vị/viết tắt. Việc so sánh chữ thường, bỏ dấu câu cũng được bàn trong [bài PhoASR](https://arxiv.org/html/2603.14779).
- **v0.1 là quy ước tạm của repo**, không phải bản chép nguyên quy tắc PhoASR, cũng chưa phải quy ước cuối đã được Thầy duyệt. Unicode NFC dùng để thống nhất ký tự có dấu dựng sẵn và tổ hợp.
- Hàm thay ký tự khớp `[^\w\s]` bằng khoảng trắng, thay `_` bằng khoảng trắng, rồi gộp khoảng trắng. Vì vậy dấu nối trong `COVID-19` tách thành `covid 19`; số và chữ viết tắt vẫn chưa được chuẩn hóa về dạng đọc.
- Hàm áp dụng như nhau lên **câu tham chiếu và câu dự đoán** trước khi tính WER/CER. Lượt gốc không gọi hàm này; cách `jiwer` xử lý khoảng trắng phụ thuộc phiên bản thư viện.
