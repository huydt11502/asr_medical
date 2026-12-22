"""Pilot VietMed test; outputs (including transcripts) stay outside the repo."""
import argparse
import hashlib
import io
import json
import platform
import sys
import time
from pathlib import Path

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
import transformers
from datasets import Audio, load_dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thesis_asr.text.normalize import NORMALIZE_VERSION, normalize

MODEL = "vinai/PhoWhisper-small"
DATA_REVISION = "3cec171fa8653db0549783a47268f8680014df84"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        dataset = load_dataset("leduckhai/VietMed", revision=DATA_REVISION, split="test", cache_dir=str(args.cache))
        dataset = dataset.cast_column("audio", Audio(decode=False))
        if not 1 <= args.count <= len(dataset):
            raise ValueError("Invalid sample count")
        processor = AutoProcessor.from_pretrained(MODEL)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL).to("cuda").eval()
        forced_ids = processor.get_decoder_prompt_ids(language="vi", task="transcribe")
        rows = []
        for i in range(args.count):
            row = dataset[i]
            a = row["audio"]
            source = io.BytesIO(a["bytes"]) if a["bytes"] is not None else a["path"]
            signal, sr = sf.read(source, dtype="float32")
            if signal.ndim > 1:
                signal = signal.mean(axis=1)
            if sr != 16000:
                signal = librosa.resample(signal, orig_sr=sr, target_sr=16000)
            inputs = processor(signal, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.inference_mode():
                tokens = model.generate(**inputs, forced_decoder_ids=forced_ids, num_beams=1)
            hyp = processor.batch_decode(tokens, skip_special_tokens=True)[0]
            ref = row["text"]
            nr, nh = normalize(ref), normalize(hyp)
            rows.append({"id": row["utterance_id"], "reference": ref, "prediction": hyp,
                         "wer_normalized": jiwer.wer(nr, nh) if nr else None})
            if (i + 1) % 10 == 0 or i + 1 == args.count:
                print(f"Completed {i + 1}/{args.count}", flush=True)
        refs, hyps = [r["reference"] for r in rows], [r["prediction"] for r in rows]
        nr, nh = list(map(normalize, refs)), list(map(normalize, hyps))
        metrics = {"wer_raw": jiwer.wer(refs, hyps), "cer_raw": jiwer.cer(refs, hyps),
                   "wer_normalized": jiwer.wer(nr, nh), "cer_normalized": jiwer.cer(nr, nh)}
        config = {"split": "test", "selection": "first rows in dataset order", "count": args.count,
                  "dataset_revision": DATA_REVISION, "model": MODEL,
                  "model_revision": getattr(model.config, "_commit_hash", None), "num_beams": 1,
                  "normalization_version": NORMALIZE_VERSION, "python": platform.python_version(),
                  "torch": torch.__version__, "transformers": transformers.__version__,
                  "gpu": torch.cuda.get_device_name(0), "elapsed_seconds": time.time() - start,
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "normalize_sha256": hashlib.sha256(Path(normalize.__code__.co_filename).read_bytes()).hexdigest(),
                  "git_commit": None, "note": "Local repo not initialized; commit pending. Week 1 test baseline; model and decoding fixed before test."}
        (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (args.output / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        ranked = sorted((r for r in rows if r["wer_normalized"] is not None), key=lambda r: r["wer_normalized"], reverse=True)[:20]
        (args.output / "worst20.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(metrics), flush=True)
    except Exception as exc:
        (args.output / "failure.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
