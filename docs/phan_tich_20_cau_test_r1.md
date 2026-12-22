# Nhận xét sơ bộ 20 câu VietMed-test có WER cao

Nguồn: lần chạy E1-test-200, 200 câu **đầu theo thứ tự** của VietMed-test; xếp hạng theo WER từng câu sau chuẩn hóa v0.1. Danh sách đầy đủ gồm câu tham chiếu và dự đoán nằm trong thư mục output riêng ngoài repo (`worst20.json`); xem README để chạy lại. Không đăng transcript công khai khi chưa xác minh điều kiện chia sẻ.

Đã đọc 20 cặp văn bản; **chưa nghe lại từng đoạn âm thanh**. Các nhận xét dưới đây chỉ mô tả khác biệt so với transcript, chưa khẳng định nguyên nhân hay transcript nào đúng hơn âm thanh:

- Thuật ngữ hoặc tên nước ngoài bị nhận dạng khác đáng kể: `progesterone` (câu `utt_id_test_000182`), `estrogen` và `progesterone` (`000195`).
- Một số cụm y khoa bị sai: `thuyên tắc huyết khối tĩnh mạch` (`000076`), `thuyên tắc phổi` (`000059`), `loạn kinh/rong kinh/rong huyết` (`000190`), `que cấy tránh thai` (`000194`, `000186`).
- Có khác biệt do lược bớt hoặc chèn thêm cụm từ trong một số câu, ví dụ `000192`, `000113`, `000173`; cần nghe lại để xác định nguyên nhân.
- Có trường hợp `oxy`/`ô xy` (`000082`), quy ước viết khác có thể tác động WER. v0.1 chưa xử lý thống nhất dạng viết này.
- Hai dự đoán `000182`, `000003` chứa chuỗi `unk` ở đầu; cần kiểm tra lại dữ liệu và giải mã trước khi diễn giải.

Giới hạn: WER theo từng câu phụ thuộc số token của câu, nên câu ngắn dễ có WER cao. Mẫu 200 câu đầu không nhất thiết đại diện cho toàn bộ test. Đây là phân tích mô tả phục vụ R1; không dùng kết quả test để chọn mô hình hay điều chỉnh siêu tham số.
