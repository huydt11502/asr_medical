"""Build aggregate dataset statistics. No raw audio or transcripts are exported."""
import argparse
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from thesis_asr.text.normalize import normalize

VIETMED_REV = '3cec171fa8653db0549783a47268f8680014df84'
VIMD_REV = '3a5b30157034e7eadd5c75fae1a820c6f9383398'


def new_acc():
    return {'rows': 0, 'seconds': 0.0, 'missing_duration': 0, 'durations': [],
            'speakers': set(), 'tokens': 0, 'vocab': set(), 'regions': defaultdict(lambda: [0, 0.0]),
            'conditions': defaultdict(lambda: [0, 0.0]), 'genders': Counter()}


def add(acc, duration, speaker, region, condition, gender, text):
    acc['rows'] += 1
    if speaker is not None and str(speaker).strip(): acc['speakers'].add(str(speaker))
    tokens = normalize(text or '').split()
    acc['tokens'] += len(tokens)
    acc['vocab'].update(tokens)
    duration = float(duration) if duration is not None else None
    if duration is None or not np.isfinite(duration) or duration < 0:
        acc['missing_duration'] += 1
        duration = None
    else:
        acc['seconds'] += duration
        acc['durations'].append(duration)
    for name, value in [('regions', region), ('conditions', condition)]:
        if value is not None:
            entry = acc[name][str(value)]
            entry[0] += 1
            entry[1] += duration or 0
    if gender is not None: acc['genders'][str(gender)] += 1


def finish(acc):
    lengths = np.asarray(acc['durations'], dtype=float)
    bins = {'<5': int((lengths < 5).sum()), '5-<10': int(((lengths >= 5) & (lengths < 10)).sum()),
            '10-<20': int(((lengths >= 10) & (lengths < 20)).sum()), '>=20': int((lengths >= 20).sum())}
    return {'rows': acc['rows'], 'hours': acc['seconds'] / 3600,
            'duration_missing': acc['missing_duration'], 'speaker_ids': len(acc['speakers']),
            'tokens_whitespace_v01': acc['tokens'], 'unique_tokens_v01': len(acc['vocab']),
            'duration_seconds': {'min': float(lengths.min()) if len(lengths) else None,
                                 'mean': float(lengths.mean()) if len(lengths) else None,
                                 'median': float(np.median(lengths)) if len(lengths) else None,
                                 'max': float(lengths.max()) if len(lengths) else None, 'bins': bins},
            'regions': {k: {'rows': v[0], 'hours': v[1] / 3600} for k, v in sorted(acc['regions'].items())},
            'conditions': {k: {'rows': v[0], 'hours': v[1] / 3600} for k, v in sorted(acc['conditions'].items())},
            'gender_labels': dict(acc['genders'])}


def vietmed(cache):
    ds = load_dataset('leduckhai/VietMed', revision=VIETMED_REV, cache_dir=str(cache))
    all_data = new_acc()
    result = {}
    for split in ('train', 'dev', 'test'):
        acc = new_acc()
        columns = ['duration', 'speaker_name', 'accent', 'rec_condition', 'gender', 'text']
        for row in ds[split].select_columns(columns):
            values = (row['duration'], row['speaker_name'], row['accent'], row['rec_condition'], row['gender'], row['text'])
            add(acc, *values); add(all_data, *values)
        result[split] = finish(acc)
    result['total'] = finish(all_data)
    return result


def vimd(snapshot):
    parts = defaultdict(list)
    for path in (snapshot / 'data').glob('*.parquet'):
        m = re.fullmatch(r'(.+)-(\d+)-of-(\d+)\.parquet', path.name)
        if m: parts[m.group(1)].append((int(m.group(2)), int(m.group(3)), path))
    if set(parts) != {'train', 'valid', 'test'}: raise RuntimeError('Missing split')
    for split, files in parts.items():
        total = files[0][1]
        if {x[0] for x in files} != set(range(total)) or any(x[1] != total for x in files):
            raise RuntimeError(f'Incomplete split: {split}')
    all_data = new_acc()
    result = {}
    for split in ('train', 'valid', 'test'):
        acc = new_acc()
        for i, total, path in sorted(parts[split]):
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=8, columns=['region', 'speakerID', 'gender', 'text', 'audio']):
                for row in batch.to_pylist():
                    audio = row['audio']
                    try:
                        src = io.BytesIO(audio['bytes']) if audio['bytes'] is not None else audio['path']
                        info = sf.info(src)
                        duration = info.frames / info.samplerate
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ZeroDivisionError):
                        duration = None
                    values = (duration, row['speakerID'], row['region'], None, row['gender'], row['text'])
                    add(acc, *values); add(all_data, *values)
            if (i + 1) % 10 == 0 or i + 1 == total:
                print(f'{split}: {i+1}/{total} shards', flush=True)
        result[split] = finish(acc)
    result['total'] = finish(all_data)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--vietmed-cache', type=Path, required=True)
    p.add_argument('--vimd-snapshot', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = {'vietmed': vietmed(args.vietmed_cache), 'vimd': vimd(args.vimd_snapshot),
              'methods': {'speaker': 'unique nonempty identifiers; total deduplicated across splits',
                          'tokens': 'v0.1 normalized whitespace tokens; not linguistically segmented Vietnamese words',
                          'duration': 'VietMed duration column; ViMD audio frames/sample rate',
                          'vietmed_revision': VIETMED_REV, 'vimd_revision': VIMD_REV}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved', args.output, flush=True)


if __name__ == '__main__': main()
