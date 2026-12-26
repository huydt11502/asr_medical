"""Conservative, provisional context rules for reviewing ASR substitutions."""


def draft_label(reference_words, index, predicted_unit):
    """Return a tentative category and its basis; never infer a medication name."""
    word = reference_words[index]
    previous = reference_words[index - 1] if index else ""
    following = reference_words[index + 1] if index + 1 < len(reference_words) else ""
    nearby = set(reference_words[max(0, index - 3):index + 4])

    if (word, predicted_unit) == ("khỏe", "khoẻ"):
        return "khác cách viết", "dấu thanh ở vị trí khác trong cùng cách viết thông dụng"
    if (word, predicted_unit) == ("milimet", "mm"):
        return "khác cách viết", "tên đơn vị và ký hiệu; cần kiểm tra ngữ cảnh"
    if word in {"ờ", "ừm", "à"} and predicted_unit in {"ờ", "ừm", "à"}:
        return "tiếng đệm", "hai âm tiết thường được dùng làm tiếng đệm; cần đối chiếu audio"

    if ((word == "cung" and previous == "tử") or
            (word == "tử" and following == "cung") or
            (word == "loãng" and following == "xương") or
            (word == "huyết" and following == "áp") or
            (word == "buồng" and following == "trứng") or
            (word == "kinh" and (previous == "chu" or following == "nguyệt"))):
        return "thuật ngữ", "âm tiết nằm trong cụm y khoa có trong câu chuẩn"
    if word == "vòng" and "tránh" in nearby and "thai" in nearby:
        return "thuật ngữ", "ngữ cảnh có cụm vòng tránh thai"
    if word == "tránh" and "vòng" in nearby and "thai" in nearby:
        return "thuật ngữ", "ngữ cảnh có cụm vòng tránh thai"
    if word == "cấy" and nearby.intersection({"răng", "implant", "ghép"}):
        return "thuật ngữ", "ngữ cảnh cấy liên quan răng, implant hoặc ghép"
    if word == "implant" and nearby.intersection({"răng", "cấy", "xương", "hàm", "trụ"}):
        return "thuật ngữ", "implant xuất hiện gần từ ngữ nha khoa"
    if word == "xương" and nearby.intersection({"loãng", "tiêu", "ghép", "gãy", "mật", "tạo"}):
        return "thuật ngữ", "xương xuất hiện trong cụm y khoa cụ thể"
    if word in {"vắcxin", "canxi", "vitamin"} and nearby.intersection(
            {"tiêm", "uống", "bổ", "thiếu", "phòng", "liều", "thuốc", "d", "c", "k"}):
        return "thuật ngữ", "có ngữ cảnh phòng bệnh hoặc bổ sung; cần kiểm tra"

    if word in {"các", "mà", "và", "sẽ", "là", "nó", "đó", "thì", "cái", "có"}:
        return "từ thường", "từ thông dụng hoặc hư từ; vẫn cần đọc cả câu"
    return "chưa chắc", "quy tắc hiện tại không đủ căn cứ xác định theo ngữ cảnh"
