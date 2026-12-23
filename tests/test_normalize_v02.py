from thesis_asr.text.normalize_v02 import normalize_v02


def test_tone_and_unicode():
    assert normalize_v02("Hoà, THUỶ!") == "hòa thủy"
    assert normalize_v02("ngoài hoà") == "ngoài hòa"
    assert normalize_v02("ho\u0300a") == "hòa"


def test_numbers_decimals_and_ambiguity():
    assert normalize_v02("2 và 37,5") == "hai và ba mươi bảy phẩy năm"
    assert normalize_v02("105, 2021") == "một trăm lẻ năm hai nghìn không trăm hai mươi mốt"
    assert normalize_v02("01") == "không một"
    assert normalize_v02("1,000") == "một phẩy không không không"
    assert normalize_v02(normalize_v02("37,5 và 01")) == normalize_v02("37,5 và 01")


def test_medical_word_and_fillers():
    assert normalize_v02("Ờ, ô xy và OXY") == "ờ oxy và oxy"
    assert normalize_v02("mg ADHD") == "mg adhd"
