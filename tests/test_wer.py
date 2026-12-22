from thesis_asr.metrics.wer_cer import wer

def test_example_from_guide():
    ref = ["bệnh nhân bị tăng huyết áp độ hai"]
    hyp = ["bệnh nhân bị tăng huyết áp độ hay"]
    assert abs(wer(ref, hyp) - 1 / 8) < 1e-9

def test_perfect():
    assert wer(["xin chào"], ["Xin chào."]) == 0.0
