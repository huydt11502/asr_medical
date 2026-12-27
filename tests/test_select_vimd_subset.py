import pytest

from scripts.select_vimd_subset import choose


def test_balanced_speakers_deterministic_and_excluded():
    rows = [
        {"region": "North", "speakerID": "n1", "filename": "n1a"},
        {"region": "North", "speakerID": "n1", "filename": "n1b"},
        {"region": "North", "speakerID": "n2", "filename": "n2"},
        {"region": "Central", "speakerID": "c1", "filename": "c1"},
        {"region": "Central", "speakerID": "c2", "filename": "c2"},
        {"region": "South", "speakerID": "s1", "filename": "s1"},
        {"region": "South", "speakerID": "s2", "filename": "s2"},
    ]
    result, stats = choose(rows, {"c2"}, 42)
    assert len(result) == 3
    assert {r["region"] for r in result} == {"North", "Central", "South"}
    assert "c2" not in {r["_speaker"] for r in result}
    assert stats["excluded_test_utterances_by_region"]["Central"] == 1
    assert choose(list(reversed(rows)), {"c2"}, 42)[0] == result


def test_duplicate_file_identifier_is_rejected():
    rows = [{"region": region, "speakerID": region, "filename": "same"} for region in ("North", "Central", "South")]
    with pytest.raises(ValueError, match="not unique"):
        choose(rows, set(), 42)
