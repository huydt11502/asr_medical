# Text normalization rules

**Version history:** v0.1 is implemented in `src/thesis_asr/text/normalize.py` and was committed in `a07033e` after the R1 pilot. v0.2 is in `src/thesis_asr/text/normalize_v02.py` and was added in `085b82f` for week 2. Later documentation-only changes to v0.1 alter the file hash; use the original commit for exact byte-level reproduction.

## v0.1 — R1 pilot

Apply Unicode NFC, lowercase, replace punctuation and underscores with spaces, then collapse whitespace. Numbers, dates, units and medical abbreviations are not normalized. The same rule applies to references and predictions; raw scores do not call it. `COVID-19` becomes `covid 19`.

This is a provisional project convention, not an exact copy of another paper's normalizer or a final approved convention. Always state the version with WER/CER and compare models under the same rule.

## v0.2 — week 2 baseline

Built from G2 and train/dev inspection, without selecting rules from test errors. The same normalizer applies to both reference and prediction:

1. Unicode NFC and lowercase. Convert final `oà/oá/oả/oã/oạ` and `uỳ/uý/uỷ/uỹ/uỵ` forms to the chosen tone placement, for example `hoà` → `hòa` and `thuỷ` → `thủy`. This does not cover every Vietnamese tone-placement variant.
2. Spell integers below one million, for example `2` → `hai`; read leading zeros digit by digit. A single period or comma between number groups is interpreted as a decimal separator, e.g. `37,5` → `ba mươi bảy phẩy năm`. Multiple separators are split into groups; numbers of one million or more remain digits. Thousands separators, dates and identifiers may therefore be misinterpreted.
3. Map `ô xy` → `oxy`, an example given in G2; `oxy` appeared in train/dev. Abbreviations and units such as `mg` are not expanded automatically without evidence and a context-specific convention.
4. Apply v0.1 punctuation and whitespace rules. Keep fillers such as `ờ`, `à` and `ừm` in the main score. WER uses whitespace-separated units; the `jiwer` CER calculation includes spaces.

This is a **limited v0.2**, not complete coverage of numbers, units, abbreviations or tone placement. If the rule changes, assign a new version and record why; do not silently modify it in response to test-set errors.
