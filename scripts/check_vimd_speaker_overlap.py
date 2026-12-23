"""Count shared ViMD speaker IDs across splits without exporting identities."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path, help='ViMD Hugging Face snapshot directory')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = defaultdict(list)
    for path in (args.snapshot / 'data').glob('*.parquet'):
        match = re.fullmatch(r'(train|valid|test)-(\d+)-of-(\d+)\.parquet', path.name)
        if match:
            paths[match.group(1)].append((int(match.group(2)), int(match.group(3)), path))
    if set(paths) != {'train', 'valid', 'test'}:
        raise RuntimeError('Missing train, valid or test split')
    groups = {}
    for split, files in paths.items():
        expected = files[0][1]
        if {i for i, _, _ in files} != set(range(expected)) or any(n != expected for _, n, _ in files):
            raise RuntimeError(f'The {split} split is missing files')
        ids = set()
        for _, _, path in sorted(files):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=['speakerID']):
                ids.update(str(x) for x in batch.column(0).to_pylist() if x is not None and str(x).strip())
        groups[split] = ids
    result = {f'{a}_{b}': len(groups[a] & groups[b]) for a, b in [('train', 'valid'), ('train', 'test'), ('valid', 'test')]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
