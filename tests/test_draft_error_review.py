from collections import Counter

from scripts.draft_error_review import extract_occurrences, listening_queue
from thesis_asr.metrics.draft_labels import draft_label


def test_context_changes_label_for_same_substitution():
    assert draft_label(["tử", "cung"], 1, "công")[0] == "thuật ngữ"
    assert draft_label(["cung", "cấp"], 0, "công")[0] == "chưa chắc"
    assert draft_label(["khỏe"], 0, "khoẻ")[0] == "khác cách viết"
    assert draft_label(["à"], 0, "ờ")[0] == "tiếng đệm"


def test_each_top_pair_occurrence_retains_its_own_context():
    rows = [
        {"id": "u1", "reference_normalized": "tử cung", "prediction_normalized": "tử công"},
        {"id": "u2", "reference_normalized": "cung cấp", "prediction_normalized": "công cấp"},
    ]
    events = extract_occurrences("small", rows, Counter({("cung", "công"): 2}))
    assert len(events) == 2
    assert [event["draft_category"] for event in events] == ["thuật ngữ", "chưa chắc"]
    assert [event["id"] for event in events] == ["u1", "u2"]


def test_listening_queue_groups_models_and_leaves_already_heard_last():
    ids = ["utt_id_test_000865", "utt_id_test_000001"]
    data = {m: [{"id": i, "duration_seconds": 5, "reference": "a", "prediction": "b"} for i in ids]
            for m in ("small", "medium", "wav2vec2")}
    candidates = {
        "small": [{"id": ids[0], "adjacent_repeated_trigram": "False", "length_at_least_twice": "True"},
                  {"id": ids[1], "adjacent_repeated_trigram": "True", "length_at_least_twice": "False"}],
        "medium": [{"id": ids[1], "adjacent_repeated_trigram": "True", "length_at_least_twice": "False"}],
        "wav2vec2": [],
    }
    queue = listening_queue(data, candidates)
    assert [row["id"] for row in queue] == [ids[1], ids[0]]
    assert queue[0]["repeat_models"] == "small, medium"
    assert queue[1]["priority_rank"] == 5
