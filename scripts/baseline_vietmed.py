"""Run fixed, zero-shot VietMed inference; write each prediction outside the repo."""
import argparse
from collections import OrderedDict
import hashlib
import io
import json
import platform
import subprocess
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
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, Wav2Vec2ForCTC, Wav2Vec2Processor
from transformers.modeling_outputs import CausalLMOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thesis_asr.text.normalize_v02 import NORMALIZE_VERSION, normalize_v02 as normalize
from thesis_asr.text.normalize import normalize as normalize_v01

DATA_REVISION = "3cec171fa8653db0549783a47268f8680014df84"
MODELS = {"small": "vinai/PhoWhisper-small", "medium": "vinai/PhoWhisper-medium",
          "ctc": "nguyenvulebinh/wav2vec2-base-vi-vlsp2020"}
MODEL_REVISIONS = {"small": "a86b604c346caf7148c37512eafe783a16420adb",
                   "medium": "55a7e3eb6c906de891f8f06a107754427dd3be79",
                   "ctc": "50a30dadb3ec98a0d4cdb1eb1ea315aff538f7c2"}


class VietWav2Vec2ForCTC(Wav2Vec2ForCTC):
    """Inference architecture from the model author's model_handling.py.

    The published checkpoint has a three-layer feature_transform that the
    standard Transformers Wav2Vec2ForCTC does not contain.
    """
    def __init__(self, config):
        super().__init__(config)
        layers = OrderedDict()
        for i in range(1, 4):
            layers[f"linear{i}"] = torch.nn.Linear(config.hidden_size, config.hidden_size)
            layers[f"bn{i}"] = torch.nn.BatchNorm1d(config.hidden_size)
            layers[f"activation{i}"] = torch.nn.LeakyReLU()
            layers[f"drop{i}"] = torch.nn.Dropout(config.final_dropout)
        self.feature_transform = torch.nn.Sequential(layers)
        self.post_init()

    def forward(self, input_values, attention_mask=None):
        states = self.wav2vec2(input_values, attention_mask=attention_mask)[0]
        states = self.dropout(states)
        batch, frames, features = states.shape
        states = self.feature_transform(states.reshape(batch * frames, features))
        return CausalLMOutput(logits=self.lm_head(states.reshape(batch, frames, features)))


def chunks(signal, sample_rate=16000, seconds=30):
    """Split long utterances without dropping samples; join predictions in order."""
    size = sample_rate * seconds
    if len(signal) == 0:
        raise ValueError("Empty audio")
    return [signal[i:i + size] for i in range(0, len(signal), size)]


def read_audio(row):
    audio = row["audio"]
    source = io.BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
    signal, rate = sf.read(source, dtype="float32")
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if rate != 16000:
        signal = librosa.resample(signal, orig_sr=rate, target_sr=16000)
    return signal


def git_provenance():
    """Require an actual clean checkout and record its commit and status."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Run from a Git checkout with a committed clean working tree") from exc
    if status:
        raise RuntimeError("Commit changes before inference; git status --porcelain is not empty")
    return {"git_commit": commit, "git_status_porcelain": status}


def decode_batch(model, processor, sounds, model_kind, batch_size, forced_ids):
    """Whisper pads waveform to 30 s; group-normalized CTC runs one whole clip at a time."""
    segments, mapping = [], []
    for index, sound in enumerate(sounds):
        parts = [sound] if model_kind == "ctc" else chunks(sound, seconds=30)
        if not len(sound):
            raise ValueError("Empty audio")
        for part in parts:
            segments.append(part)
            mapping.append(index)
    decoded = [[] for _ in sounds]
    elapsed = 0.0
    effective_batch = 1 if model_kind == "ctc" else batch_size
    for offset in range(0, len(segments), effective_batch):
        batch = segments[offset:offset + effective_batch]
        if model_kind == "ctc":
            inputs = processor(batch[0], sampling_rate=16000, return_tensors="pt", padding=False,
                               return_attention_mask=False)
        else:
            inputs = processor(batch, sampling_rate=16000, return_tensors="pt", padding="max_length",
                               return_attention_mask=True)
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            if model_kind == "ctc":
                ids = model(**inputs).logits.argmax(dim=-1)
                texts = [processor.decode(ids[0])]
            else:
                ids = model.generate(**inputs, forced_decoder_ids=forced_ids, num_beams=1, max_new_tokens=440)
                texts = processor.batch_decode(ids, skip_special_tokens=True)
        torch.cuda.synchronize()
        elapsed += time.monotonic() - t0
        for j, text in enumerate(texts):
            decoded[mapping[offset + j]].append(text.strip())
    return decoded, elapsed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--count", type=int, default=None)
    p.add_argument("--offset", type=int, default=0)
    args = p.parse_args()
    if args.batch_size < 1 or args.offset < 0 or (args.count is not None and args.count < 1):
        p.error("count and batch size must be positive; offset cannot be negative")
    if args.output.resolve().is_relative_to(ROOT):
        p.error("output with transcripts must be outside the repository")
    provenance = git_provenance()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    data = load_dataset("leduckhai/VietMed", revision=DATA_REVISION, split=args.split, cache_dir=args.cache)
    data = data.cast_column("audio", Audio(decode=False))
    if args.offset >= len(data) or (args.count and args.offset + args.count > len(data)):
        raise ValueError("offset and count exceed split length")
    n = args.count or len(data) - args.offset
    name = MODELS[args.model]
    processor_cls = Wav2Vec2Processor if args.model == "ctc" else AutoProcessor
    processor = processor_cls.from_pretrained(name, revision=MODEL_REVISIONS[args.model])
    cls = VietWav2Vec2ForCTC if args.model == "ctc" else AutoModelForSpeechSeq2Seq
    model, loading = cls.from_pretrained(name, revision=MODEL_REVISIONS[args.model], torch_dtype=torch.float32, output_loading_info=True)
    if loading["missing_keys"] or loading["unexpected_keys"] or loading["mismatched_keys"]:
        raise RuntimeError(f"Checkpoint weights did not load exactly: {loading}")
    model = model.to("cuda").eval()
    forced_ids = None if args.model == "ctc" else processor.get_decoder_prompt_ids(language="vi", task="transcribe")
    config = {"model": name, "model_revision": getattr(model.config, "_commit_hash", None),
              "dataset_revision": DATA_REVISION, "split": args.split, "selection": "first rows in dataset order",
              "count": n, "offset": args.offset, "input_group_size": args.batch_size,
              "batch_size": 1 if args.model == "ctc" else args.batch_size, "dtype": "float32", "sample_rate": 16000,
              "whisper_chunk_seconds": 30, "ctc_chunk_seconds": None, "chunk_overlap_seconds": 0,
              "padding": "none, one full clip at a time" if args.model == "ctc" else "waveform max_length 30 seconds",
              "decoding": "greedy CTC without language model" if args.model == "ctc" else
                          "Vietnamese transcribe, no timestamps, num_beams=1, max_new_tokens=440",
              "normalization_version": NORMALIZE_VERSION, "python": platform.python_version(),
              "torch": torch.__version__, "transformers": transformers.__version__,
              "gpu": torch.cuda.get_device_name(0), **provenance,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "normalize_sha256": hashlib.sha256(Path(normalize.__code__.co_filename).read_bytes()).hexdigest(),
              "normalize_v01_base_sha256": hashlib.sha256(Path(normalize_v01.__code__.co_filename).read_bytes()).hexdigest()}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    predictions, audio_seconds, infer_seconds = [], 0.0, 0.0
    pipeline_start = time.monotonic()
    with (args.output / "predictions.jsonl").open("x", encoding="utf-8") as output:
        for first in range(0, n, args.batch_size):
            rows = [data[args.offset + i] for i in range(first, min(first + args.batch_size, n))]
            sounds = [read_audio(row) for row in rows]
            audio_seconds += sum(len(x) / 16000 for x in sounds)
            decoded, duration = decode_batch(model, processor, sounds, args.model, args.batch_size, forced_ids)
            infer_seconds += duration
            for row, texts in zip(rows, decoded):
                ref, hyp = row["text"], " ".join(texts).strip()
                result = {"id": row["utterance_id"], "speaker": row["speaker_name"], "accent": row["accent"],
                          "recording_condition": row["rec_condition"], "icd10": row["icd10_code"],
                          "duration_seconds": row["duration"], "reference": ref, "prediction": hyp,
                          "reference_normalized": normalize(ref), "prediction_normalized": normalize(hyp),
                          "normalization_version": NORMALIZE_VERSION, "segments": len(texts)}
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                predictions.append(result)
            output.flush()
            print(f"{args.model} {args.split}: {min(first + args.batch_size, n)}/{n}", flush=True)
    pipeline_seconds = time.monotonic() - pipeline_start
    refs = [r["reference"] for r in predictions]
    hyps = [r["prediction"] for r in predictions]
    nr = [r["reference_normalized"] for r in predictions]
    nh = [r["prediction_normalized"] for r in predictions]
    metrics = {"rows": n, "wer_raw": jiwer.wer(refs, hyps), "cer_raw": jiwer.cer(refs, hyps),
               "wer_v02": jiwer.wer(nr, nh), "cer_v02": jiwer.cer(nr, nh),
               "audio_seconds_decoded": audio_seconds, "inference_seconds": infer_seconds,
               "rtf_inference": infer_seconds / audio_seconds, "pipeline_seconds": pipeline_seconds,
               "rtf_pipeline": pipeline_seconds / audio_seconds, "elapsed_seconds": time.monotonic() - start,
               "predictions_sha256": hashlib.sha256((args.output / "predictions.jsonl").read_bytes()).hexdigest()}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
