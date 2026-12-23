from thesis_asr.text.normalize import normalize

def test_lower_and_punct():
    assert normalize("Bệnh nhân, bị Tăng huyết áp!") == "bệnh nhân bị tăng huyết áp"

def test_spaces():
    assert normalize("  a   b  ") == "a b"

def test_nfc():
    # Composed and decomposed forms must produce the same result.
    assert normalize("be\u0323\u0302nh") == normalize("bệnh")
