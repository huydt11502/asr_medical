# Baseline tuần 2: VietMed

`scripts/baseline_vietmed.py` chạy zero-shot PhoWhisper-small, PhoWhisper-medium hoặc wav2vec2-base-vi-vlsp2020 trên một khoảng liên tiếp của VietMed. `--split test` không có `--count` và `--offset` chọn toàn bộ test. Dữ liệu và kết quả theo câu lưu ngoài repo.

- Whisper: tiếng Việt, transcribe, không timestamp, greedy `num_beams=1`, tối đa 225 token mới. Wav2vec2: CTC greedy không dùng language model. Cả hai chạy fp32 trên GPU.
- Audio được chuyển về mono 16 kHz. Để tránh cắt mất nội dung dài, Whisper chia đoạn liên tiếp tối đa 30 giây; CTC chia tối đa 15 giây; không chồng lấn, nối chữ theo thứ tự. Phương pháp này có thể gây lỗi tại điểm nối; cần kiểm tra và ghi khi so sánh.
- Xuất ID, người nói, giọng, điều kiện ghi, ICD-10, thời lượng, câu chuẩn/dự đoán và bản chuẩn hóa v0.1. Kết quả có `config.json`, `predictions.jsonl`, `metrics.json`, ghi mã SHA-256, revision, thông số và RTF suy luận. Nếu bản mã chép sang máy chạy không có `.git`, tham số `--code-commit` ghi commit nguồn do người chạy khai báo; vẫn cần đối chiếu SHA-256.
- Các số v0.1 là tạm thời; G2 yêu cầu quy tắc v0.2 xây dựng từ train/dev, áp dụng thống nhất rồi tính lại trên các file dự đoán. Hiện chưa có v0.2, MTER, khoảng tin cậy hay phân tích theo nhóm.
- ViMD chưa được chạy bằng script này. Cần chọn và lưu tập con test cân bằng theo G2, sau đó dùng cùng cấu hình đánh giá để so sánh. Không điều chỉnh mô hình dựa trên test.
- Mỗi lượt tạo thư mục mới; nếu bị gián đoạn, file JSONL đã ghi vẫn còn, có thể chạy phần còn lại với `--offset` và `--count` vào thư mục mới rồi kiểm tra ID, ghép kết quả trước khi tính toàn tập.

Chạy thử trên dev trước khi chạy test; model PhoWhisper yêu cầu quyền truy cập Hugging Face. `--batch-size` là số câu/đoạn mỗi lượt, chỉnh theo bộ nhớ GPU dựa trên thử nghiệm dev, ghi lại trong config.
