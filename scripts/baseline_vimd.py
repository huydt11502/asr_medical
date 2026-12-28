"""Run the frozen three-model baseline on the balanced ViMD test subset."""
import argparse
import csv
import hashlib
import io
import json
import platform
import time
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, Wav2Vec2Processor

from baseline_vietmed import (MODELS, NORMALIZE_VERSION, VietWav2Vec2ForCTC,
                              chunks, normalize, normalize_v01, read_audio)

ROOT = Path(__file__).resolve().parents[1]
REVISION = '3a5b30157034e7eadd5c75fae1a820c6f9383398'
MODEL_REVISIONS = {
    'small': 'a86b604c346caf7148c37512eafe783a16420adb',
    'medium': '55a7e3eb6c906de891f8f06a107754427dd3be79',
    'ctc': '50a30dadb3ec98a0d4cdb1eb1ea315aff538f7c2',
}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def selected_rows(directory, selected):
    found = set()
    for path in sorted(directory.glob('test-*.parquet')):
        parquet = pq.ParquetFile(path)
        # Read metadata first so only row groups containing selected audio are loaded.
        for group in range(parquet.num_row_groups):
            metadata = parquet.read_row_group(group, columns=['filename']).to_pylist()
            if not any(row['filename'] in selected for row in metadata):
                continue
            for batch in parquet.iter_batches(batch_size=8, row_groups=[group], columns=['filename', 'region', 'speakerID', 'text', 'audio']):
                for row in batch.to_pylist():
                    key = row['filename']
                    if key not in selected:
                        continue
                    if key in found or row['region'] != selected[key]:
                        raise ValueError(f'Duplicate ID or wrong region: {key}')
                    found.add(key)
                    yield row
    if found != set(selected):
        raise ValueError(f'Missing selected IDs: {len(set(selected) - found)}')

def score(rows):
    refs = [x['reference'] for x in rows]
    hyps = [x['prediction'] for x in rows]
    nr = [x['reference_normalized'] for x in rows]
    nh = [x['prediction_normalized'] for x in rows]
    return {'rows': len(rows), 'wer_raw': jiwer.wer(refs, hyps),
            'cer_raw': jiwer.cer(refs, hyps), 'wer_v02': jiwer.wer(nr, nh),
            'cer_v02': jiwer.cer(nr, nh)}

def run(args):
    with args.ids.open(encoding='utf-8-sig', newline='') as f:
        entries = list(csv.DictReader(f))
    selected = {r['id']: r['region'] for r in entries}
    if len(entries) != 1116 or len(selected) != 1116 or any(list(selected.values()).count(r) != 372 for r in ('North', 'Central', 'South')):
        raise ValueError('Selection must have 1,116 unique IDs, 372 per region')
    args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    start = time.monotonic()
    name, revision = MODELS[args.model], MODEL_REVISIONS[args.model]
    processor_cls = Wav2Vec2Processor if args.model == 'ctc' else AutoProcessor
    processor = processor_cls.from_pretrained(name, revision=revision, local_files_only=True)
    cls = VietWav2Vec2ForCTC if args.model == 'ctc' else AutoModelForSpeechSeq2Seq
    model, loading = cls.from_pretrained(name, revision=revision, local_files_only=True,
                                         torch_dtype=torch.float32, output_loading_info=True)
    if any(loading[k] for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys')):
        raise RuntimeError(f'Checkpoint weights did not load exactly: {loading}')
    model = model.to('cuda').eval()
    forced_ids = None if args.model == 'ctc' else processor.get_decoder_prompt_ids(language='vi', task='transcribe')
    config = {'model': name, 'model_revision': revision, 'dataset': 'nguyendv02/ViMD_Dataset',
              'dataset_revision': REVISION, 'split': 'test', 'count': len(selected),
              'selection_sha256': digest(args.ids), 'batch_size': 4, 'dtype': 'float32',
              'sample_rate': 16000, 'whisper_chunk_seconds': 30, 'ctc_chunk_seconds': 15,
              'chunk_overlap_seconds': 0, 'decoding': 'greedy CTC without language model' if args.model == 'ctc' else 'Vietnamese transcribe, no timestamps, num_beams=1, max_new_tokens=225',
              'normalization_version': NORMALIZE_VERSION, 'python': platform.python_version(),
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'gpu': torch.cuda.get_device_name(0), 'script_sha256': digest(__file__),
              'shared_baseline_sha256': digest(ROOT / 'scripts/baseline_vietmed.py'),
              'normalize_sha256': digest(normalize.__code__.co_filename),
              'normalize_v01_base_sha256': digest(normalize_v01.__code__.co_filename)}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    predictions, audio_seconds, infer_seconds = [], 0.0, 0.0
    iterator = iter(selected_rows(args.data, selected))
    with (args.output / 'predictions.jsonl').open('x', encoding='utf-8') as output:
        while True:
            rows = []
            for _ in range(4):
                row = next(iterator, None)
                if row is None:
                    break
                rows.append(row)
            if not rows:
                break
            sounds = [read_audio(row) for row in rows]
            audio_seconds += sum(len(x) / 16000 for x in sounds)
            segments, mapping = [], []
            for index, sound in enumerate(sounds):
                for part in chunks(sound, seconds=15 if args.model == 'ctc' else 30):
                    segments.append(part)
                    mapping.append(index)
            decoded = [[] for _ in rows]
            for offset in range(0, len(segments), 4):
                batch = segments[offset:offset + 4]
                inputs = processor(batch, sampling_rate=16000, return_tensors='pt', padding=True, return_attention_mask=True)
                inputs = {k: v.to('cuda') for k, v in inputs.items()}
                torch.cuda.synchronize()
                t0 = time.monotonic()
                with torch.inference_mode():
                    if args.model == 'ctc':
                        logits = model(**inputs).logits
                        lengths = model._get_feat_extract_output_lengths(inputs['attention_mask'].sum(-1)).cpu().tolist()
                        ids = logits.argmax(dim=-1)
                        texts = [processor.decode(ids[i, :int(length)]) for i, length in enumerate(lengths)]
                    else:
                        ids = model.generate(**inputs, forced_decoder_ids=forced_ids, num_beams=1, max_new_tokens=225)
                        texts = processor.batch_decode(ids, skip_special_tokens=True)
                torch.cuda.synchronize()
                infer_seconds += time.monotonic() - t0
                for j, text in enumerate(texts):
                    decoded[mapping[offset + j]].append(text.strip())
            for row, texts in zip(rows, decoded):
                ref, hyp = row['text'], ' '.join(texts).strip()
                result = {'id': row['filename'], 'speaker': row['speakerID'], 'region': row['region'],
                          'reference': ref, 'prediction': hyp, 'reference_normalized': normalize(ref),
                          'prediction_normalized': normalize(hyp), 'normalization_version': NORMALIZE_VERSION,
                          'segments': len(texts)}
                output.write(json.dumps(result, ensure_ascii=False) + '\n')
                predictions.append(result)
            output.flush()
            print(f'{args.model}: {len(predictions)}/{len(selected)}', flush=True)
    if len(predictions) != len(selected) or len({r['speaker'] for r in predictions}) != len(selected):
        raise ValueError('Unexpected number of rows or speakers')
    metrics = {'overall': score(predictions), 'by_region': {region: score([r for r in predictions if r['region'] == region]) for region in ('North', 'Central', 'South')},
               'audio_seconds_decoded': audio_seconds, 'inference_seconds': infer_seconds,
               'rtf_inference': infer_seconds / audio_seconds, 'elapsed_seconds': time.monotonic() - start}
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics), flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODEL_REVISIONS, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--ids', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
