# Nhận dạng tiếng nói tiếng Việt trong lĩnh vực y tế

Khóa luận đánh giá nhận dạng tiếng nói y tế theo giọng vùng miền và thuật ngữ y khoa. Repo hiện ghi lại công việc **tuần 1**: thống kê VietMed-L và ViMD, chuẩn hóa văn bản và chạy thử PhoWhisper-small. Tinh chỉnh LoRA, MTER và các thí nghiệm tiếp theo chưa được triển khai trong repo này.

## Dữ liệu và kết quả ban đầu

- [VietMed](https://huggingface.co/datasets/leduckhai/VietMed): dữ liệu tiếng nói y tế; dùng các tập train/dev/test của tác giả.
- [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset): dữ liệu đa phương ngữ; đọc kỹ giấy phép CC BY-NC-ND 4.0 trước khi sử dụng hoặc chia sẻ.
- [Bảng thống kê hai bộ](docs/thong_ke_chi_tiet_hai_bo.md). Những con số được tính trên phiên bản dữ liệu ghi trong `results/tables/dataset_overview.json`.
- Pilot **200 câu đầu VietMed-test**, PhoWhisper-small không tinh chỉnh: WER/CER gốc **15,06% / 8,38%**; WER/CER sau chuẩn hóa v0.1 **11,91% / 7,55%**. Mẫu chỉ có 5 mã người nói và 2 nhãn giọng, không đại diện toàn bộ test.
- [Nhật ký thí nghiệm](results/experiments.csv), [cấu hình, chỉ số và log pilot](results/runs/E1-test-200-20261220/). Lần chạy ban đầu chưa có commit Git; cấu hình ghi hash của mã và quy tắc chuẩn hóa để đối chiếu. Dữ liệu huấn luyện của baseline cần kiểm tra trước khi khẳng định không có rò rỉ tập test.

## Cấu trúc

```text
data/       Hướng dẫn, script tải và danh sách thuật ngữ thử nghiệm
docs/       Quy tắc đánh giá, thống kê và ghi chú phân tích lỗi
notebooks/  Notebook thống kê và xem kết quả tuần 1
results/    Nhật ký, cấu hình, log và kết quả tổng hợp
scripts/    Mã chạy pilot và thống kê
src/        Chuẩn hóa văn bản và WER/CER dùng chung
tests/      Kiểm thử các hàm đánh giá
```

Không đưa audio, transcript, dự đoán, token hoặc output notebook chứa transcript vào repo. Dữ liệu và kết quả từng câu nên lưu trong thư mục bên ngoài repo.

## Chuẩn bị môi trường

Ví dụ dưới đây dùng Python 3.12 trên Linux/Colab và GPU NVIDIA. Phiên bản CUDA của PyTorch cần phù hợp với GPU/driver thực tế. Pilot đã chạy trên Tesla P40 với PyTorch 2.6.0+cu124; các máy khác chưa được kiểm chứng.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install -e .
```

Trên Windows, kích hoạt môi trường bằng `.venv\Scripts\Activate.ps1`. Kiểm tra `python -c "import torch; print(torch.cuda.is_available())"`: script pilot yêu cầu CUDA và sẽ dừng nếu không có GPU tương thích. Việc cài trên Colab hoặc môi trường khác có thể cần điều chỉnh theo phiên bản có sẵn.

Mô hình [vinai/PhoWhisper-small](https://huggingface.co/vinai/PhoWhisper-small) yêu cầu quyền truy cập Hugging Face. Đăng nhập bằng tài khoản đã được cấp quyền, ví dụ `hf auth login`; không đưa token vào repo hoặc notebook.

## Xem notebook

1. Mở `notebooks/06_thong_ke_tong_quan_hai_bo.ipynb` để xem thống kê tổng hợp; không cần tải audio ViMD.
2. Mở `notebooks/05_R1_thong_ke_va_pilot_test.ipynb` để xem VietMed, kết quả pilot và quy tắc chuẩn hóa. Nếu chưa có transcript dự đoán, notebook hiển thị số tổng hợp đã lưu; để tính lại và xem 20 câu, chạy pilot và trỏ `ASR_TEST_RUN` đến thư mục kết quả ngoài repo.

Notebook `05` dùng biến môi trường `ASR_DATA_ROOT` làm nơi chứa cache VietMed; mặc định là thư mục `_data` cạnh repo. Ví dụ trên Linux:

```bash
export ASR_DATA_ROOT="$HOME/asr_data"
export ASR_TEST_RUN="$HOME/asr_runs/pilot_test_200"
jupyter notebook
```

Chọn kernel của môi trường vừa cài. Trên Windows, có thể đặt các biến tương ứng bằng PowerShell hoặc sửa đường dẫn trong phiên notebook. Nếu kernel chưa có Jupyter, cài `jupyter` vào môi trường đang dùng.

## Chạy lại pilot

Sau khi đọc giấy phép dữ liệu và xác thực Hugging Face:

```bash
python scripts/pilot_vietmed_test.py \
  --count 200 \
  --cache "$HOME/asr_data/vietmed" \
  --output "$HOME/asr_runs/pilot_test_200"
```

Thư mục output **phải chưa tồn tại**. Script chọn 200 dòng đầu tập test theo thứ tự bộ dữ liệu, nạp PhoWhisper-small, rồi ghi `config.json`, `metrics.json`, `predictions.json` và `worst20.json`. Hai file dự đoán chứa transcript và phải để ngoài repo. Lưu console log riêng nếu cần báo cáo một lần chạy mới.

Script cố định phiên bản VietMed; tên mô hình được nạp từ revision mặc định của Hugging Face. Đối chiếu `model_revision` và hash trong cấu hình lần chạy mới với [cấu hình ban đầu](results/runs/E1-test-200-20261220/config.json); nếu revision khác, không coi là cùng thiết lập. Kết quả ban đầu có thể khác khi phần cứng hoặc phiên bản thay đổi.

Để tải và tự thống kê ViMD cần khoảng trống lớn: dữ liệu nguồn khoảng 56 GiB, cache xử lý có thể cần thêm. Ví dụ:

```bash
export HF_HOME="$HOME/asr_data/huggingface"
hf download nguyendv02/ViMD_Dataset --repo-type dataset
# Lệnh trên in đường dẫn snapshot; thay <VIMD_SNAPSHOT> bằng đường dẫn đó.
python scripts/dataset_overview.py \
  --vietmed-cache "$HOME/asr_data/vietmed" \
  --vimd-snapshot "<VIMD_SNAPSHOT>" \
  --output "$HOME/asr_data/dataset_overview.json"
python scripts/check_vimd_speaker_overlap.py "<VIMD_SNAPSHOT>" --output "$HOME/asr_data/speaker_overlap_vimd.json"
```

## Kiểm thử và lưu ý

```bash
python -m pytest
```

[Quy tắc chuẩn hóa v0.1](docs/normalization_rules.md) là quy ước tạm, chưa xử lý đầy đủ số, đơn vị và viết tắt. WER/CER chỉ so sánh dưới cùng quy tắc. Danh sách thuật ngữ trong `data/terms/` là bản thử chưa kiểm định; chưa dùng làm MTER. Hai mã `speakerID` ViMD trùng giữa valid–test cần kiểm tra thêm trước khi kết luận về người nói.
