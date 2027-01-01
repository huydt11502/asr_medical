"""Regression checks for Whisper waveform padding and CTC single-clip inference."""
import numpy as np
import torch

from scripts.baseline_vietmed import decode_batch


class FakeTensor:
    def to(self, device):
        return self


class Processor:
    def __init__(self):
        self.calls = []

    def __call__(self, value, **kwargs):
        self.calls.append((value, kwargs))
        return {'input_values': FakeTensor()}

    def batch_decode(self, ids, skip_special_tokens):
        return ['word'] * ids

    def decode(self, ids):
        return 'word'


class CTCLogits:
    def argmax(self, dim):
        return [[1]]


class CTC:
    def __init__(self): self.calls = 0
    def __call__(self, **inputs):
        self.calls += 1
        assert 'attention_mask' not in inputs
        return type('Result', (), {'logits': CTCLogits()})()


class Whisper:
    def __init__(self): self.kwargs = []
    def generate(self, **kwargs):
        self.kwargs.append(kwargs)
        return 2


def test_whisper_pads_waveform_to_maximum_and_uses_440_tokens(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    processor, model = Processor(), Whisper()
    decoded, _ = decode_batch(model, processor, [np.ones(16000), np.ones(32000)], 'small', 16, [(1, 2)])
    assert decoded == [['word'], ['word']]
    assert processor.calls[0][1]['padding'] == 'max_length'
    assert processor.calls[0][1]['return_attention_mask'] is True
    assert model.kwargs[0]['max_new_tokens'] == 440


def test_ctc_never_batches_or_chunks_and_does_not_request_mask(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    processor, model = Processor(), CTC()
    long_clip = np.ones(16000 * 20)
    decoded, _ = decode_batch(model, processor, [long_clip, np.ones(16000)], 'ctc', 16, None)
    assert decoded == [['word'], ['word']]
    assert model.calls == 2
    assert len(processor.calls[0][0]) == len(long_clip)
    assert all(call[1]['padding'] is False and call[1]['return_attention_mask'] is False for call in processor.calls)
