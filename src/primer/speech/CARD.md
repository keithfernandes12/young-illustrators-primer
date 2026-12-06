# Model card: read-aloud ASR (speech, stage 8)

**Proposed, pending team approval, and not yet registrable.** Numbers are from a 6 Dec 2026 re-run on
a MacBook (Apple MPS) against real Speechocean762 audio, 500 test clips (280 children aged 6-8, 220
adults). **That run was not logged to MLflow** (`--no-mlflow`; output in
`.local-data/speech/final-numfix/` on the owner's machine only), so no MLflow run carries these numbers
or the `best_available` tag yet, and `register.py` cannot register the result. **Only three of the
twelve configured candidates were re-measured** after the digit fix: `whisper-small-en`,
`distil-small-en-guarded` and `wav2vec2-base-960h`. Among those three, no candidate meets the 0.25
WER target, and `distil-small-en-guarded` was the `best_available`. The other nine (the guarded and
prompted Whisper variants, base, tiny, distil unguarded, large-v3-turbo) have only 14 Nov numbers,
which overstate WER, so this card makes no claim against them.

**To close this (a person):** with the MLflow tunnel open (`docs/runbooks/mlflow-server.md`), re-run
the grid with logging on, `python -m primer.speech.train --out .local-data/speech/release
--no-sensitivity` (add `--only` for each candidate to leave out the two large-v3-turbo ones on a laptop,
and say so here). Then replace these numbers with that run's and cite its run ids.

**Numbers corrected on 6 Dec 2026.** The 14 Nov figures (WER 0.476 baseline, 0.335 chosen) were too
high: Whisper writes spoken numbers as digits ("2648" for "two six four eight"), which matched no page
word. `alignment.normalize` now spells digits out; the Metrics and Slices tables were re-measured with it.

| Field | Value |
|---|---|
| Stage | speech: read-aloud ASR and misread detection |
| Purpose | Listen to a child read a page and report the words they misread or skipped, so the next story can adapt. Optional, switched on by the parent (scoping §5.4) |
| Owner | Kush Patel (KAN-44) |
| Candidates | `configs/speech_baseline.yaml`: Whisper tiny/base/small (English), distil-small, large-v3-turbo, each with decoding variants; wav2vec2-base-960h (CTC) |
| Baseline (frozen configuration) | `whisper-small-en`: `openai/whisper-small.en`, greedy, no prompt. Revision: _pin a commit sha before registration_ |
| Selected | `distil-small-en-guarded`: `distil-whisper/distil-small.en`, greedy, no prompt, at most 6 tokens per second of audio, no repeated 3-token runs. Revision: _pin before registration_ |
| Evaluation data | Speechocean762 test split (`hf:mispeech/speechocean762`), CC BY 4.0, read in full only (completeness = 10), with synthetic misreads. Revision: _pin before registration_ |
| What is registered | The configuration (`recognizer.json`), not the weights; weights come from Hugging Face at the pinned revision |

## Metrics

The shared contract has no ASR key, so nothing here is gated by `golden-gate`; `register.py` checks
the WER target itself.

| Metric | Meaning | Target | Baseline (`whisper-small-en`) | Chosen (`distil-small-en-guarded`) |
|---|---|---|---|---|
| `asr_wer` | Word error rate against what was actually said | ≤ 0.25 (scoping §7) | 0.416 | 0.291 |
| `asr_misread_precision` | Of the words flagged as misread, the share that were | — | 0.405 | 0.387 |
| `asr_misread_recall` | Of the words misread, the share flagged | — | 0.997 | 0.997 |
| `asr_misread_f1` | What selection ranks by | — | 0.576 | 0.557 |
| `asr_runaway_rate` | Share of clips where the model invented far more words than were said | 0 | 0.002 | 0.000 |
| `asr_rtf` | Transcription time over audio time, on the machine it ran on | ≤ 0.5 | 0.124 | 0.083 |

wav2vec2-base-960h on the same clips: WER 0.572, misread F1 0.386; ruled out.

**Why distil-small-en-guarded although its misread F1 is lower.** The baseline's F1 is 0.019 higher
(0.576 vs 0.557), but it is rejected by the bias filter: its WER is 0.758 for children aged 6-8 against
0.150 for adults, a gap of 0.607 over the 0.5 limit. The chosen model's gap is 0.266, its WER on
children 0.440, and it never ran away. **Note for later promotions:** under the `promotion` rule an F1
drop over 0.01 blocks a switch, so had the baseline been in production this model could not have
replaced it. Nothing was in production, so the first registration is not affected.

**Why selection ranks by misread F1 and not by WER.** Whisper's language model tends to output the
word that *should* have been read, which lowers WER and hides exactly the errors this stage exists
to find. Prompting Whisper with the page text makes this stronger. The `-prompted` candidates
measure that trade-off directly.

**Whisper hallucinates on young children.** On one 4 s clip of a 6-year-old reading "Lilly likes
biscuit", unguarded Whisper small wrote "ni" 443 times, which alone took the 50-clip WER from about
0.29 to 1.93. The guards (`max_tokens_per_second`, `no_repeat_ngram_size`) cut it to 0.34;
distil-small-en never looped. Runaways are reported as `asr_runaway_rate` so they cannot hide in WER.

**Earlier 500-clip run of the decoding variants, unguarded, before the number fix (14 Nov; WER overstated)** (WER / misread F1): small 0.476 / 0.514, small beam 5
0.470 / 0.532, small prompted 0.347 / 0.440, base 0.384 / 0.479, tiny 0.515 / 0.438. Prompting lowers
WER and lowers F1: it hides misreads. These WERs include runaways.

**How misreads are labelled.** A correctly read clip becomes a labelled misread by changing the page
text, not the audio (`data.with_synthetic_misreads`). This measures whether the pipeline catches a
reader saying a different word than the page. It does **not** measure partial or mispronounced
words, which real children produce and synthetic labels do not. Because the substituted page word
is never in the audio, recall is near 1.0 for every model; precision (false alarms) is what
separates them.

## Slices

`age_band` (3-5, 6-8, 9-12, 13-17, adult) and `gender` from Speechocean762's speaker metadata. A
slice under 100 clips is reported but not judged (`primer.data.bias.SMALL_SLICE`).

| Slice | n | Baseline `asr_wer` | Chosen `asr_wer` |
|---|---|---|---|
| age 6-8 | 280 | 0.758 | 0.440 |
| adult | 220 | 0.150 | 0.174 |
| female | 300 | 0.206 | 0.240 |
| male | 200 | 0.818 | 0.388 |

**Age is the disparity.** The chosen model is 2.5x worse on 6-8-year-olds than on adults (gap 0.266),
down from 5x for the baseline (gap 0.607), which the 0.5 gap limit in `selection` now rejects. Mitigations: the runaway guards (in place); lenient
alignment so near-misses are not marked wrong (in place); evaluate and, if needed, fine-tune on
children's speech once MyST arrives (not done). Read-aloud stays optional and parent-enabled.

**The gender gap is mostly age.** Of the 200 male clips, 160 are children aged 6-8 (80%); of the 300
female clips, 120 are (40%). Boys' higher WER follows from that, so it is not reported as a gender
effect. A fair gender comparison needs WER by gender within each age band, which was not run.

**Accent cannot be measured on this data**: every Speechocean762 speaker's first language is
Mandarin. That is the slice scoping §9 worries about most; it needs MyST or Common Voice.

## Sensitivity

On the chosen candidate (`train.py --sensitivity-on distil-small-en-guarded`): white noise at 20, 10 and 5 dB SNR, and speed ×0.9 and ×1.1
(`sensitivity.py`). Decoding sensitivity (beam 1 vs 5, page prompt on vs off) comes from the
candidate grid.

| Perturbation | `asr_wer` | change vs clean |
|---|---|---|
| _not yet run: no candidate was selected, so the run skipped it_ | | |

## Mitigations and trade-offs

- **Lenient alignment.** Case, punctuation and near-misses (difflib ratio ≥ 0.8) count as correct, so
  accents and young speech are not marked wrong. 0.8 is a guess until measured on children.
- **Inserted words are never counted against the child.**
- **Runaway guards.** Output capped at 6 tokens per second of audio and no repeated 3-token runs,
  so an unclear clip cannot flag a whole page.
- **Privacy.** Audio is processed in memory and discarded; no waveform, transcript or child
  identifier is logged or sent to MLflow. Only aggregate metrics and settings are.

## Known limitations

- Not children reading stories: short prompts, Mandarin-L1 speakers. MyST access is KAN-101.
- Synthetic misreads only; real misreading (partial words, sounding out) is not covered.
- No phoneme-level check yet (KAN-44's proposal); wav2vec2 is the closest candidate to it.
- Speechocean762 is read from Hugging Face directly, not through `primer-data`.
