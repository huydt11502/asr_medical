# Preliminary analysis of 20 high-WER VietMed test utterances

Source: the first 200 test utterances in dataset order from the E1 pilot, ranked by utterance-level WER after v0.1 normalization. Full references and predictions are stored outside Git in `worst20.json`. Do not publish transcripts without verifying sharing terms.

The 20 text pairs were inspected; the individual audio clips have **not** been reviewed. The notes describe differences from the reference and do not establish the cause or which transcript better matches the audio.

- Foreign medical terms differ, including `progesterone` (`utt_id_test_000182`) and `estrogen` / `progesterone` (`000195`).
- Multi-syllable medical expressions differ, including `thuyên tắc huyết khối tĩnh mạch` (`000076`), `thuyên tắc phổi` (`000059`), `loạn kinh/rong kinh/rong huyết` (`000190`) and `que cấy tránh thai` (`000194`, `000186`).
- Some utterances contain insertions or omissions, including `000192`, `000113` and `000173`; listen to the audio before inferring a cause.
- `oxy` / `ô xy` (`000082`) is a spelling variation that v0.1 does not resolve.
- Predictions `000182` and `000003` start with `unk`; inspect the data and decoding before interpreting this.

Utterance-level WER is sensitive to transcript length. The first 200 utterances need not represent all of test. These are descriptive R1 observations; test results must not be used to select a model or tune hyperparameters.
