"""Revise provisional error-review labels without changing WER normalization."""

import re


def revised_label(event, raw_prediction):
    """Apply narrowly scoped, unverified rules to one normalized alignment event."""
    reference = event["reference_normalized"].split()
    prediction = event["prediction_normalized"].split()
    i = int(event["reference_index_0based"])
    j = int(event["prediction_index_0based"])
    ref, hyp = event["reference_unit"], event["predicted_unit"]
    if reference[i] != ref or prediction[j] != hyp:
        raise ValueError("Event positions do not match normalized context")
    before_ref = reference[max(0, i - 8):i]
    after_ref = reference[i + 1:i + 9]
    before_hyp = prediction[max(0, j - 2):j]
    next_ref = reference[i + 1] if i + 1 < len(reference) else ""
    next_hyp = prediction[j + 1] if j + 1 < len(prediction) else ""

    if hyp == "unk":
        marker = "<unk> trong dự đoán thô" if re.search(r"<unk>", raw_prediction, re.I) else "unk dạng chữ trong dự đoán thô"
        return "chưa chắc", "Có dấu unk; cần kiểm tra cách giải mã và nghe câu", marker
    if ref == "vitamin" and hyp == "min":
        if before_hyp == ["vi", "ta"]:
            return "khác cách viết", "Cụm dự đoán là vi ta min; cách phân loại này chưa được nghe kiểm", ""
        return "chưa chắc", "vitamin được căn chỉnh với min nhưng không thấy đủ cụm vi ta min", ""
    if ref == "canxi" and hyp == "xi":
        if before_hyp[-1:] == ["can"]:
            return "khác cách viết", "Cụm dự đoán là can xi; cần xác nhận quy ước cách viết", ""
        if before_hyp[-1:] in (["ta"], ["cơn"]):
            return "thuật ngữ", "Dự đoán không khớp cách viết can xi; cần nghe trước khi kết luận nghe sai", ""
        return "chưa chắc", "Cần đối chiếu cụm dự đoán quanh xi với audio", ""
    if ref == "d" and hyp == "đê" and before_ref[-1:] == ["vitamin"]:
        return "khác cách viết", "Chữ d sau vitamin và dạng viết đê; chưa xác nhận cách đọc trong audio", ""
    if ref == "cảm" and hyp == "cám" and next_ref == "ơn" and next_hyp == "ơn":
        return "khác cách viết", "Biến thể cảm ơn / cám ơn trong ngữ cảnh câu", ""
    if ref == "implant" and hyp == "lan" and before_hyp[-1:] == ["im"]:
        return "chưa chắc", "implant / im lan có thể là phiên âm hoặc nhận dạng sai; cần nghe", ""
    if ref == "xương" and hyp == "sương":
        return "thuật ngữ", "xương được gợi ý là cơ quan; chưa đối chiếu nhãn VietMed-NER", ""
    if ref == "khối" and before_ref[-1:] == ["huyết"]:
        return "thuật ngữ", "Có cụm huyết khối; chưa đối chiếu nhãn VietMed-NER", ""
    if ref == "huyết" and next_ref == "khối":
        return "thuật ngữ", "Có cụm huyết khối; chưa đối chiếu nhãn VietMed-NER", ""
    if ref == "xơ" and before_ref[-1:] == ["u"]:
        return "thuật ngữ", "Có cụm u xơ; chưa đối chiếu nhãn VietMed-NER", ""
    if ref == "cấy" and ((after_ref[:2] == ["ốc", "tai"]) or
                          ("que" in before_ref and "thai" in after_ref) or
                          ("chân" in after_ref and "răng" in after_ref)):
        return "thuật ngữ", "Cấy trong ngữ cảnh y khoa; chưa đối chiếu nhãn VietMed-NER", ""
    if ref == "buồng" and after_ref[:2] == ["tử", "cung"]:
        return "thuật ngữ", "Có cụm buồng tử cung; chưa đối chiếu nhãn VietMed-NER", ""
    return event["draft_category"], event["draft_reason"], ""
