import io

import numpy as np
import soundfile as sf

from scripts.evaluation.ner_alignment import (audio_anchors, audio_key, candidate_pool, cross_method_coverage, eligible_audio,
                                              text_summary, whole_audio_matches)


def test_text_matches_count_duplicate_ambiguity():
    l_rows = [{"text": "A"}, {"text": "a"}, {"text": "b"}]
    ner = {"train": [], "validation": [], "test": [{"text": "a"}, {"text": "b"}]}
    summary, _ = text_summary(l_rows, ner, str.lower)
    assert summary["l_rows_with_any_match"] == 3
    assert summary["by_ner_split"]["test"]["l_rows_one_to_one_by_text"] == 1
    assert summary["by_ner_split"]["test"]["l_rows_ambiguous_by_text"] == 2


def test_audio_requires_full_match_after_anchors():
    x = np.linspace(-0.2, 0.2, 1024, dtype=np.float32).reshape(-1, 1)
    near = x + np.float32(0.00002)
    assert audio_key(x, 8000) == audio_key(near, 8000)
    assert np.max(np.abs(audio_anchors(x) - audio_anchors(near))) < 0.0001
    assert whole_audio_matches(x, near)[0]
    changed = near.copy()
    changed[1] += 0.01  # An anchor-only comparison can miss this difference.
    assert not whole_audio_matches(x, changed)[0]
    assert not whole_audio_matches(x, near[:-1])[0]


def test_silent_audio_is_not_used_as_identity():
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(8000, dtype=np.float32), 8000, format="WAV")
    decoded, reason = eligible_audio({"bytes": buffer.getvalue()})
    assert decoded is None and reason == "silent_or_near_silent"
    assert eligible_audio(None)[1] == "missing_audio"


def test_fuzzy_duration_pool_keeps_unknown_durations():
    rows = [{"normalized": "a", "duration": 6.0}, {"normalized": "b", "duration": 10.0},
            {"normalized": "c", "duration": None}, {"normalized": "", "duration": 6.0}]
    assert candidate_pool(rows, 6.0) == {0: "a", 2: "c"}
    assert candidate_pool(rows, None) == {0: "a", 1: "b", 2: "c"}


def test_cross_method_coverage_does_not_double_count():
    rows = [{"utterance_id": str(i), "text": t} for i, t in enumerate(["a", "b", "c", "d"])]
    index = {"a": [("test", 0)], "b": [("test", 1)]}
    audio = [{"vietmed_id": "0", "ner_split": "test"}, {"vietmed_id": "2", "ner_split": "test"}]
    fuzzy = [{"vietmed_id": "2", "ner_split": "test"}, {"vietmed_id": "3", "ner_split": "test"}]
    result = cross_method_coverage(rows, index, audio, fuzzy)
    assert result["audio_or_normalized_text"] == 3
    assert result["fuzzy_candidates_without_audio_or_exact_text"] == 1
    assert result["no_audio_exact_text_or_fuzzy_candidate"] == 0
