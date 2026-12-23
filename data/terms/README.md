Danh sách thuật ngữ y khoa (medical_terms.csv): cột term, category (bệnh/thuốc/triệu chứng/giải phẫu/thủ thuật), source.

`medical_terms_draft.csv` là danh sách nhỏ để thử đếm, chủ yếu do AI đề xuất, **chưa được chuyên gia kiểm định và không đầy đủ**. Số đếm chỉ phản ánh các ứng viên đó, không thể gọi là danh sách thuật ngữ thường gặp nhất của toàn bộ VietMed. Cần đối chiếu nguồn hợp pháp và người có chuyên môn trước khi dùng làm từ điển đánh giá MTER.

Theo G2 mục 4.2, danh sách 12 từ này chỉ là ví dụ; hướng chính là dùng nhãn thực thể VietMed-NER, kiểm tra giấy phép và mức độ khớp với VietMed-L test trước khi tính MTER. Nhãn test chỉ dùng để đánh giá; danh sách gợi ý cho mô hình phải lấy từ train/dev và nguồn được phép, không lấy từ test. Repo chưa triển khai các bước này.
