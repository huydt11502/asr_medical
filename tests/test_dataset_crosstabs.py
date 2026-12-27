import pytest

from scripts.dataset_crosstabs import accumulator, add, finish, label, merge_vimd_timing


def test_counts_distinct_ids_duration_and_missing_values():
    acc = accumulator()
    add(acc, "a", 2.0)
    add(acc, "a", 31.0)
    add(acc, "b", None)
    add(acc, None, -1)
    result = finish(acc)
    assert result["utterances"] == 4
    assert result["speakers"] == 2
    assert result["missing_speaker"] == 1
    assert result["duration_missing"] == 2
    assert result["min_seconds"] == 2.0
    assert result["mean_seconds"] == 16.5
    assert result["max_seconds"] == 31.0
    assert result["over_30_seconds"] == 1


def test_missing_group_is_explicit():
    assert label(None) == "[missing]"
    assert label("  ") == "[missing]"
    assert label("North") == "North"


def test_reuse_durations_requires_matching_metadata():
    result = {
        "splits": {"test": {"utterances": 2, "speakers": 1}},
        "tables": {"region": [{"split": "test", "group": "North", "utterances": 2}]},
    }
    old = {"methods": {"vimd_revision": "3a5b30157034e7eadd5c75fae1a820c6f9383398"},
           "vimd": {"test": {"rows": 2, "speaker_ids": 1, "duration_missing": 0, "hours": 1.0,
                             "duration_seconds": {"min": 1, "mean": 2, "max": 3},
                             "regions": {"North": {"rows": 2, "hours": 1.0}}}}}
    combined = merge_vimd_timing(result, old)
    assert combined["tables"]["region"][0]["hours"] == 1.0
    assert combined["splits"]["test"]["over_30_seconds"] is None
    old["vimd"]["test"]["regions"]["North"]["rows"] = 3
    with pytest.raises(ValueError, match="regional"):
        merge_vimd_timing(result, old)
