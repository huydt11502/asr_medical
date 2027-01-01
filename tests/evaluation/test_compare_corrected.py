import json

import pytest

from scripts.evaluation.compare_corrected import calculate, load
from scripts.evaluation.analyze_vietmed import validate_config


def test_calculate_uses_corpus_error_counts():
    rows = [
        {'reference': 'one two', 'prediction': 'one three', 'reference_normalized': 'one two', 'prediction_normalized': 'one three'},
        {'reference': 'a', 'prediction': 'a', 'reference_normalized': 'a', 'prediction_normalized': 'a'},
    ]
    scores = calculate(rows)
    assert scores['wer_v02'] == pytest.approx(1 / 3)
    assert scores['wer_raw'] == pytest.approx(1 / 3)


def test_load_rejects_duplicate_ids(tmp_path):
    row = json.dumps({'id': 'same'})
    (tmp_path / 'predictions.jsonl').write_text(row + '\n' + row + '\n', encoding='utf8')
    with pytest.raises(ValueError, match='Duplicate'):
        load(tmp_path)


def test_corrected_ctc_config_requires_effective_batch_one(tmp_path):
    config = {'model': 'nguyenvulebinh/wav2vec2-base-vi-vlsp2020',
              'dataset_revision': '3cec171fa8653db0549783a47268f8680014df84',
              'split': 'test', 'batch_size': 1, 'normalization_version': 'v0.2'}
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config), encoding='utf8')
    validate_config(path, 'wav2vec2', ctc_batch_size=1)
    with pytest.raises(ValueError):
        validate_config(path, 'wav2vec2')
