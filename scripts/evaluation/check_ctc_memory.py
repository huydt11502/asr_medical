"""Measure unchunked CTC memory on a 50-second clip assembled from dev audio."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import transformers
from datasets import Audio, load_dataset
from transformers import Wav2Vec2Processor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from baseline_vietmed import (DATA_REVISION, MODELS, MODEL_REVISIONS,
                              VietWav2Vec2ForCTC, decode_batch, git_provenance, read_audio)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.resolve().is_relative_to(ROOT):
        p.error('Output must be outside the repository')
    if args.output.exists(): p.error('Output already exists')
    provenance = git_provenance()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    data = load_dataset('leduckhai/VietMed', revision=DATA_REVISION, split='dev', cache_dir=args.cache)
    data = data.cast_column('audio', Audio(decode=False))
    samples, total = [], 0
    for index in range(len(data)):
        sound = read_audio(data[index])
        if len(sound):
            samples.append(sound)
            total += len(sound)
        if total >= 50 * 16000: break
    if total < 50 * 16000: raise RuntimeError('Not enough dev audio')
    signal = np.concatenate(samples)[:50 * 16000]
    torch.cuda.reset_peak_memory_stats()
    free_before, total_bytes = torch.cuda.mem_get_info()
    processor = Wav2Vec2Processor.from_pretrained(MODELS['ctc'], revision=MODEL_REVISIONS['ctc'], local_files_only=True)
    model, loading = VietWav2Vec2ForCTC.from_pretrained(MODELS['ctc'], revision=MODEL_REVISIONS['ctc'],
        torch_dtype=torch.float32, output_loading_info=True, local_files_only=True)
    if any(loading[k] for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys')):
        raise RuntimeError('Checkpoint did not load exactly')
    model = model.to('cuda').eval()
    started = time.monotonic()
    decoded, inference_seconds = decode_batch(model, processor, [signal], 'ctc', 1, None)
    elapsed = time.monotonic() - started
    free_after, _ = torch.cuda.mem_get_info()
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    result = {'status': 'completed', 'dataset_revision': DATA_REVISION, 'split': 'dev',
              'clip_source': 'concatenated dev clips, first 50 seconds; audio not saved',
              'source_clips': len(samples), 'duration_seconds': len(signal) / 16000,
              'model': MODELS['ctc'], 'model_revision': MODEL_REVISIONS['ctc'],
              'precision': 'float32', 'effective_batch_size': 1, 'segments': len(decoded[0]),
              'gpu': torch.cuda.get_device_name(0), 'gpu_total_bytes': total_bytes,
              'gpu_free_before_bytes': free_before, 'gpu_free_after_bytes': free_after,
              'peak_allocated_bytes': peak_allocated, 'peak_reserved_bytes': peak_reserved,
              'elapsed_seconds': elapsed, 'inference_seconds': inference_seconds,
              'transformers': transformers.__version__, 'torch': torch.__version__,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **provenance}
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
