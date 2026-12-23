"""WER/CER using v0.1 by default; WER tokens are whitespace-separated syllables."""
from typing import List
import jiwer
from thesis_asr.text.normalize import normalize

def wer(refs: List[str], hyps: List[str], do_normalize: bool = True) -> float:
    if do_normalize:
        refs = [normalize(r) for r in refs]
        hyps = [normalize(h) for h in hyps]
    return jiwer.wer(refs, hyps)

def cer(refs: List[str], hyps: List[str], do_normalize: bool = True) -> float:
    if do_normalize:
        refs = [normalize(r) for r in refs]
        hyps = [normalize(h) for h in hyps]
    return jiwer.cer(refs, hyps)
