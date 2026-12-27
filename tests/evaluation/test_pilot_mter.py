from scripts.evaluation.pilot_mter import (
    crop_prediction, match_spans, normalize_labeled_words, score_spans,
)


def test_multisyllable_term_is_one_error_and_internal_insertion_is_wrong():
    spans = [{"l_start": 1, "l_end": 3}, {"l_start": 4, "l_end": 6}]
    reference = "x dau dau va buon non"
    assert score_spans(reference, "x dau dau va buon ngu", spans) == [True, False]
    assert score_spans(reference, "x dau rat dau va buon non", spans) == [False, True]
    assert score_spans(reference, reference, spans) == [True, True]


def test_span_matching_rejects_partial_and_repeated_terms():
    source = "x dau dau va buon non".split()
    reference = "x dau dau hom nay dau dau".split()
    spans = [{"kind": "DISEASESYMTOM", "start": 1, "end": 3},
             {"kind": "DISEASESYMTOM", "start": 4, "end": 6}]
    accepted, rejected, _ = match_spans(source, reference, spans)
    assert not accepted
    assert len(rejected) == 2


def test_word_normalization_and_bio_are_checked_before_transfer():
    result, error = normalize_labeled_words(["abc", "def"], ["B-ORGAN", "I-ORGAN"], "abc def")
    assert error is None
    assert result[1] == [{"kind": "ORGAN", "start": 0, "end": 2}]
    _, error = normalize_labeled_words(["abc"], ["I-ORGAN"], "abc")
    assert error == "invalid_bio"
    _, error = normalize_labeled_words(["abc"], ["B-ORGAN"], "other")
    assert error == "per_word_normalization_mismatch"


def test_cropped_prediction_excludes_outside_text_and_keeps_internal_insertion():
    assert crop_prediction("x dau dau y", "x dau rat dau y", 1, 3) == "dau rat dau"
    assert crop_prediction("x dau dau y", "x dau dau y", 1, 3) == "dau dau"
