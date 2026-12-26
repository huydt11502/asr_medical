"""Speaker-cluster bootstrap and utterance-level ASR error analysis."""

from collections import Counter

import jiwer
import numpy as np


def counts(reference, hypothesis, unit="word"):
    """Return edit counts and the number of reference units, as used by jiwer."""
    if unit not in ("word", "character"):
        raise ValueError("unit must be word or character")
    process = jiwer.process_words if unit == "word" else jiwer.process_characters
    result = process(reference, hypothesis)
    return {
        "hits": result.hits,
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
        "reference_units": result.hits + result.substitutions + result.deletions,
    }


def rate(totals):
    denominator = totals["reference_units"]
    if denominator == 0:
        raise ValueError("Cannot compute a corpus error rate without reference units")
    return (totals["substitutions"] + totals["deletions"] + totals["insertions"]) / denominator


def substitution_pairs(reference, hypothesis):
    """Count aligned word substitutions; alignment ties follow the installed jiwer."""
    result = jiwer.process_words(reference, hypothesis)
    pairs = Counter()
    for chunk in result.alignments[0]:
        if chunk.type == "substitute":
            source = result.references[0][chunk.ref_start_idx:chunk.ref_end_idx]
            target = result.hypotheses[0][chunk.hyp_start_idx:chunk.hyp_end_idx]
            if len(source) != len(target):
                raise ValueError("Unexpected unequal substitution alignment")
            pairs.update(zip(source, target))
    return pairs


def has_adjacent_repeated_ngram(text, n=3):
    """Flag repeated adjacent n-grams; this is a screening rule, not a diagnosis."""
    words = text.split()
    return any(words[i:i + n] == words[i + n:i + 2 * n] for i in range(len(words) - 2 * n + 1))


def bootstrap_rates(speaker_counts, sample_indices):
    """Pool error and reference-unit counts after resampling speakers with replacement."""
    values = np.asarray(speaker_counts, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) == 0:
        raise ValueError("speaker_counts must contain [errors, reference_units] per speaker")
    sampled = values[sample_indices].sum(axis=1)
    if np.any(sampled[:, 1] == 0):
        raise ValueError("A bootstrap sample has no reference units")
    return sampled[:, 0] / sampled[:, 1]


def percentile_interval(values, confidence=0.95):
    tail = (1.0 - confidence) * 50
    low, high = np.percentile(values, [tail, 100 - tail])
    return [float(low), float(high)]
