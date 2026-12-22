# Nguồn dữ liệu (điền khi tải)

| Bộ | Nguồn | Giấy phép | Ngày tải | Phiên bản | Ghi chú |
|---|---|---|---|---|---|
| VietMed | huggingface.co/datasets/leduckhai/VietMed | MIT theo dataset card | 15/12/2026 | `3cec171fa8653db0549783a47268f8680014df84` | VietMed-L: khoảng 16 giờ, train/dev/test của tác giả |
| ViMD | huggingface.co/datasets/nguyendv02/ViMD_Dataset | CC BY-NC-ND 4.0 theo dataset card | 17/12/2026 | `3a5b30157034e7eadd5c75fae1a820c6f9383398` | Đọc điều khoản trước khi sử dụng hoặc chia sẻ |

Quy tắc: không đưa âm thanh hoặc transcript vào repo. Danh sách chia tập chỉ chứa ID.

VietMed đã tải qua `datasets`, ViMD qua Hugging Face CLI; các script tải ở đây trỏ tới đúng revision đã thống kê. Script ViMD sử dụng cùng phương thức tải snapshot và đã kiểm tra với cache có sẵn; chưa thử tải lại toàn bộ từ đầu. Xem README và kiểm tra dung lượng trước khi tải.
