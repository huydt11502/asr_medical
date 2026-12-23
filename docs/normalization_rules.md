# Quy tắc chuẩn hóa chữ

Phiên bản lịch sử R1: v0.1 (xem `src/thesis_asr/text/normalize.py`). Baseline tuần 2 dùng v0.2 bên dưới.
- Unicode NFC, chữ thường, bỏ dấu câu, gộp khoảng trắng.
- Chưa xử lý: số, ngày tháng, đơn vị, viết tắt y khoa. G2 yêu cầu xây dựng v0.2 trong tuần 2; quy tắc phải lấy từ train/dev, không dùng test để điều chỉnh.
Mọi con số WER ghi kèm phiên bản chuẩn hóa; chỉ so sánh các mô hình dưới cùng phiên bản.

## Nguồn và phạm vi

- G1 mục 2.1 và 4.6 yêu cầu nêu quy tắc và so sánh dưới cùng quy tắc; mục 4.5 gợi ý chữ thường, bỏ dấu câu và chuẩn hóa số/đơn vị/viết tắt. Việc so sánh chữ thường, bỏ dấu câu cũng được bàn trong [bài PhoASR](https://arxiv.org/html/2603.14779).
- **v0.1 là quy ước tạm của repo**, không phải bản chép nguyên quy tắc PhoASR, cũng chưa phải quy ước cuối đã được Thầy duyệt. Unicode NFC dùng để thống nhất ký tự có dấu dựng sẵn và tổ hợp.
- Hàm thay ký tự khớp `[^\w\s]` bằng khoảng trắng, thay `_` bằng khoảng trắng, rồi gộp khoảng trắng. Vì vậy dấu nối trong `COVID-19` tách thành `covid 19`; số và chữ viết tắt vẫn chưa được chuẩn hóa về dạng đọc.
- Hàm áp dụng như nhau lên **câu tham chiếu và câu dự đoán** trước khi tính WER/CER. Lượt gốc không gọi hàm này; cách `jiwer` xử lý khoảng trắng phụ thuộc phiên bản thư viện.

## v0.2: quy ước cho baseline tuần 2

Mã ở `src/thesis_asr/text/normalize_v02.py`, áp dụng giống nhau cho tham chiếu và dự đoán; v0.1 được giữ nguyên để truy vết R1. Quy tắc được xác định từ hướng dẫn G2 và thống kê transcript train/dev, không dùng test để lựa chọn:

1. Unicode NFC, chữ thường. Với âm tiết kết thúc bằng `oà/oá/oả/oã/oạ` hoặc `uỳ/uý/uỷ/uỹ/uỵ`, chuyển dấu sang nguyên âm đầu, ví dụ `hoà` → `hòa`, `thuỷ` → `thủy`. Không đổi các từ như `ngoài`. Quy tắc này chưa bao phủ mọi biến thể vị trí dấu thanh.
2. Số nguyên dưới một triệu đọc thành chữ, ví dụ `2` → `hai`; số lẻ giữ `lẻ`. Các số bắt đầu bằng 0 được đọc từng chữ số. Một dấu chấm hoặc phẩy giữa hai nhóm số được quy ước là dấu thập phân, ví dụ `37,5` → `ba mươi bảy phẩy năm`. Nhiều dấu phân cách được tách thành các nhóm; số từ một triệu trở lên giữ chữ số. Cách này có thể không phản ánh đúng dấu phân cách hàng nghìn, ngày tháng hoặc mã; cần ghi nhận giới hạn khi diễn giải kết quả.
3. `ô xy` → `oxy`: G2 nêu cặp biến thể; `oxy` xuất hiện trong train/dev. Chưa mở rộng tự động các viết tắt hay đơn vị như `mg`: chưa thấy `mg` trong thống kê train/dev và không nên đoán cách đọc trong từng ngữ cảnh.
4. Thay dấu câu bằng khoảng trắng, gộp khoảng trắng như v0.1. Giữ tiếng đệm như `ờ`, `à`, `ừm` trong chỉ số chính. WER tính theo đơn vị cách nhau bởi khoảng trắng; CER của `jiwer` tính cả khoảng trắng.

Đây là v0.2 giới hạn đã công bố cho lượt baseline, không khẳng định xử lý đầy đủ mọi cách đọc số, đơn vị hoặc dấu thanh. Nếu thay đổi quy tắc sau khi chốt, phải đặt phiên bản mới và ghi lại lý do; không sửa theo lỗi quan sát trên test.
