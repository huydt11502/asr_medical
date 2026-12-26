import numpy as np
import pytest
import json
import tempfile
from pathlib import Path

from scripts.evaluation.analyze_vietmed import DATA_REVISION, validate_config
from thesis_asr.metrics.analysis import (bootstrap_rates, counts, has_adjacent_repeated_ngram,
                                        percentile_interval, rate, substitution_pairs)


def test_word_errors_and_substitution_alignment():
    result = counts("a b c d", "a x c extra d", "word")
    assert result == {"hits": 3, "substitutions": 1, "deletions": 0,
                      "insertions": 1, "reference_units": 4}
    assert rate(result) == 0.5
    assert substitution_pairs("a b c d", "a x c extra d") == {("b", "x"): 1}


def test_characters_include_space_and_empty_reference_is_not_silently_scored():
    result = counts("a b", "ab", "character")
    assert result["reference_units"] == 3
    assert result["deletions"] == 1
    assert rate(result) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        rate(counts("", "extra", "word"))
    with pytest.raises(ValueError):
        counts("a", "b", "invalid")


def test_cluster_bootstrap_pools_units_instead_of_averaging_speaker_rates():
    # Speaker 1 has 1/2 errors, speaker 2 has 1/10; resampling both gives 2/12.
    clusters = [[1, 2], [1, 10]]
    samples = np.array([[0, 1], [0, 0], [1, 1]])
    assert bootstrap_rates(clusters, samples).tolist() == pytest.approx([2 / 12, 0.5, 0.1])
    assert percentile_interval(np.array([0.1, 0.2, 0.3]), confidence=0.5) == pytest.approx([0.15, 0.25])


def test_repeated_trigram_is_only_an_explicit_screening_rule():
    assert has_adjacent_repeated_ngram("một hai ba một hai ba")
    assert not has_adjacent_repeated_ngram("một hai ba một hai")


def test_config_validation_checks_each_part():
    part = {"model": "vinai/PhoWhisper-medium", "dataset_revision": DATA_REVISION,
            "split": "test", "batch_size": 4, "normalization_version": "v0.2"}
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "config.json"
        path.write_text(json.dumps({"part_configs": [part, part]}), encoding="utf-8")
        validate_config(path, "medium")
        path.write_text(json.dumps({"part_configs": [part, {**part, "batch_size": 16}]}), encoding="utf-8")
        with pytest.raises(ValueError):
            validate_config(path, "medium")
