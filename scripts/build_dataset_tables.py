"""Render dataset statistics computed by dataset_overview.py as Markdown."""
import argparse
import json
from pathlib import Path


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding='utf-8'))
    overlap_file = args.input.parent / 'speaker_overlap_vimd.json'
    overlap = json.loads(overlap_file.read_text(encoding='utf-8')) if overlap_file.exists() else None
    result = ['# VietMed-L and ViMD dataset statistics',
              'VietMed uses train/dev/test; ViMD uses train/valid/test. VietMed duration comes from the dataset metadata; ViMD duration is derived from audio sample counts and sample rates. Rounded totals may differ.',
              f'Sources: [VietMed](https://huggingface.co/datasets/leduckhai/VietMed), [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset). Data: `{args.input.as_posix()}`; code: `scripts/dataset_overview.py`.']
    for name in ('vietmed', 'vimd'):
        dataset = data[name]
        splits = ['train', 'dev' if name == 'vietmed' else 'valid', 'test', 'total']
        result.append('## ' + ('VietMed-L' if name == 'vietmed' else 'ViMD'))
        rows = []
        for label, key in [('Utterances', 'rows'), ('Hours', 'hours'), ('Unique speaker IDs', 'speaker_ids'),
                           ('Whitespace tokens (v0.1)', 'tokens_whitespace_v01'), ('Unique tokens (v0.1)', 'unique_tokens_v01')]:
            values = [dataset[s][key] for s in splits]
            rows.append([label] + [f'{v:,.2f}' if key == 'hours' else f'{v:,}' for v in values])
        result.append(table(['Metric', 'Train', 'Dev / valid', 'Test', 'Total'], rows))
        bins = dataset['total']['duration_seconds']['bins']
        total = dataset['total']['rows']
        result.append('**Utterance duration**, all splits:')
        result.append(table(['Duration (seconds)', 'Utterances', 'Share'],
                            [[k, f'{bins[k]:,}', f'{100 * bins[k] / total:.2f}%'] for k in ['<5', '5-<10', '10-<20', '>=20']]))
        regions = []
        for label, value in sorted(dataset['total']['regions'].items(), key=lambda x: -x[1]['rows']):
            counts = [dataset[s]['regions'].get(label, {}).get('rows', 0) for s in splits[:3]]
            hours = f"{value['hours']:.2f}" if value['hours'] is not None else 'Not available'
            regions.append([label, *[f'{n:,}' for n in counts], f"{value['rows']:,}", f"{100 * value['rows'] / total:.2f}%", hours])
        result.append('**Accent / region labels** from the dataset:')
        result.append(table(['Label', 'Train', 'Dev / valid', 'Test', 'Total', 'Share', 'Hours'], regions))
        if dataset['total']['conditions']:
            rows = []
            for label, value in sorted(dataset['total']['conditions'].items(), key=lambda x: -x[1]['rows']):
                counts = [dataset[s]['conditions'].get(label, {}).get('rows', 0) for s in splits[:3]]
                rows.append([label, *[f'{n:,}' for n in counts], f"{value['rows']:,}", f"{100 * value['rows'] / total:.2f}%", f"{value['hours']:.2f}"])
            result.append('**Recording conditions** from the dataset:')
            result.append(table(['Label', 'Train', 'Dev', 'Test', 'Total', 'Share', 'Hours'], rows))
        else:
            result.append('**Recording conditions:** ViMD has no equivalent metadata column; its sources are described as provincial news broadcasts. Do not infer noise or equipment statistics.')
        result.append('**Gender labels** count utterances, not individual speakers:')
        rows = [[label, *[f"{dataset[s]['gender_labels'].get(label, 0):,}" for s in splits[:3]], f'{value:,}']
                for label, value in sorted(dataset['total']['gender_labels'].items())]
        result.append(table(['Label', 'Train', 'Dev / valid', 'Test', 'Total'], rows))
    result.extend(['## Interpretation and limitations',
                   '- Speaker counts use unique dataset IDs, not verified individuals. Total IDs are deduplicated across splits.',
                   '- Tokens are separated by whitespace after v0.1 normalization. They are not necessarily segmented Vietnamese words.',
                   '- ViMD gender labels are 0 = female and 1 = male according to its dataset card; counts refer to utterances.',
                   '- Region and recording-condition shares are based on utterance counts, not speakers or audio duration.',
                   (f"- ViMD speaker ID overlap: train–valid {overlap['train_valid']}, train–test {overlap['train_test']}, valid–test {overlap['valid_test']}. Matching IDs require further verification before concluding they represent the same individual." if overlap else '- ViMD speaker overlap has not been checked.'),
                   '- ViMD regional duration is derived from individual audio durations.' if all(v['hours'] is not None for v in data['vimd']['total']['regions'].values()) else '- ViMD regional durations are unavailable.',
                   '- Medical terminology has not yet been validated; G2 recommends VietMed-NER.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n\n'.join(result) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
