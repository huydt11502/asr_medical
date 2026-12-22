from thesis_asr.text.normalize import normalize

def test_lower_and_punct():
    assert normalize("Bệnh nhân, bị Tăng huyết áp!") == "bệnh nhân bị tăng huyết áp"

def test_spaces():
    assert normalize("  a   b  ") == "a b"

def test_nfc():
    # "ệ" dạng tổ hợp và dạng dựng sẵn phải cho cùng kết quả
    assert normalize("be\u0323\u0302nh") == normalize("bệnh")
