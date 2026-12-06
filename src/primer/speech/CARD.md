# Model card: read-aloud ASR (speech, stage 8)

**Proposed, pending team approval.** Every number below is from MLflow (experiment `yip-speech`): one
`train.py` batch of eight candidates on 6 Dec 2026, run on a MacBook (Apple MPS) against 500
Speechocean762 test clips (280 children aged 6-8, 220 adults, 2,759 reference words), all scored by
the same code (`scoring_sha256` `77a47024…`) from a clean tree (`git_dirty=false`). **No candidate meets
the 0.25 WER target**, so `train.py` selected none; `whisper-small-en-guarded` is its
`best_available`, served as a labelled demo (`gate_passing=false`), not as a pass.

The runs record commit `a21617b`, a local integration of `main` with #112, #113 and #114 (the code
`main` holds once they merge); it is not on GitHub. Their `scoring_sha256` (`77a47024…`) matches the
scoring files on #112's head 8c9278d, and is what `register.py` checks.

**The registered run is `7880ba8a`**, a re-run of the baseline and the chosen model after #114 pinned
`openai/whisper-small.en` to Hub commit `e8727524…` (#114's commit `35c6037`; `register.py` refuses a run
that loaded `main`). It reproduced the grid exactly: WER 0.260, misread F1 0.576, age gap 0.250.

**Numbers corrected on 6 Dec 2026.** The 14 Nov figures were too high: Whisper writes spoken numbers
as digits ("2648" for "two six four eight"), which matched no page word. `alignment.normalize` now
spells digits out, and every number on this card was measured with it.

| Field | Value |
|---|---|
| Stage | speech: read-aloud ASR and misread detection |
| Purpose | Listen to a child read a page and report the words they misread or skipped, so the next story can adapt. Optional, switched on by the parent (scoping §5.4) |
| Owner | Kush Patel (KAN-44) |
| Candidates | `configs/speech_baseline.yaml`; eight measured (below). Not measured: `whisper-small-en-beam5` (2.5x the compute, and beam 5 did not help on 14 Nov), `whisper-base-en` unguarded (its guarded form is the fair comparison), and both `large-v3-turbo` (too heavy for a laptop) |
| Baseline (frozen configuration) | `whisper-small-en`: `openai/whisper-small.en`, greedy, no prompt, no guards |
| Chosen | `whisper-small-en-guarded`: the same checkpoint, greedy, no prompt, at most 6 tokens per second of audio, no repeated 3-token runs, pinned to Hub commit `e8727524…` (#114) |
| Evaluation data | Speechocean762 test split (`hf:mispeech/speechocean762@main/test`), CC BY 4.0, read in full only (completeness = 10), with synthetic misreads. The dataset revision is not pinned yet (KAN-112) |
| What is registered | The configuration (`recognizer.json`), not the weights; the deploy packages the weights at the pinned revision with a SHA-256 manifest the worker checks |

## Metrics

The shared contract has no ASR key, so nothing here is gated by `golden-gate`; `register.py` checks
the WER target itself.

| Candidate (MLflow run) | `asr_wer` | misread precision | misread F1 | runaway rate | age gap | RTF | selection |
|---|---|---|---|---|---|---|---|
| **whisper-small-en-guarded** (`f5d9914c`) | **0.260** | 0.405 | **0.576** | 0.002 | 0.250 | 0.071 | **best available** |
| distil-small-en (`6a2b4f22`) | 0.290 | 0.386 | 0.557 | 0.000 | 0.264 | 0.057 | |
| distil-small-en-guarded (`e2e6c116`) | 0.291 | 0.387 | 0.557 | 0.000 | 0.266 | 0.058 | |
| whisper-base-en-guarded (`030d0c06`) | 0.326 | 0.361 | 0.531 | 0.000 | 0.196 | 0.024 | |
| whisper-small-en-prompted (`7500a1ea`) | 0.347 | 0.283 | 0.440 | 0.000 | 0.039 | 0.073 | |
| whisper-small-en, baseline (`9555e40f`) | 0.416 | 0.405 | 0.576 | 0.002 | 0.607 | 0.117 | rejected: age gap over 0.5 |
| whisper-tiny-en (`4346af63`) | 0.472 | 0.307 | 0.470 | 0.002 | 0.359 | 0.015 | |
| wav2vec2-base-960h (`abfaa73d`) | 0.572 | 0.239 | 0.386 | 0.000 | 0.230 | 0.009 | |

Misread recall is 0.997-1.000 for every candidate (see "How misreads are labelled"). Every candidate
but the baseline fails only the WER target. RTF is transcription time over audio time on the laptop.

**Why whisper-small-en-guarded.** Selection ranks by misread F1, and among candidates passing the
speed and bias filters it is highest (0.576), with the lowest WER (0.260) and a smaller age gap than
distil (0.250 against 0.266). The guards are what make it eligible: the same checkpoint unguarded is
the baseline, whose loops on young children put its age gap at 0.607. Its costs against distil: one
runaway clip in 500 (the length cap stopped the loop, but the clip still invented more words than
were said), about 20% slower, and 244M parameters against 166M.

**An earlier pick was wrong for want of measurement.** Until this batch, the card named
`distil-small-en-guarded`, on a `--no-mlflow` re-measure of only three candidates. The full logged
grid (#112, review finding F2) found the guarded Whisper ahead.

**Why selection ranks by misread F1 and not by WER.** Whisper's language model tends to output the
word that *should* have been read, which lowers WER and hides exactly the errors this stage exists to
find. Prompting Whisper with the page text makes this stronger: the prompted candidate has the
smallest age gap (0.039) but the second-worst F1 (0.440). It hides children's misreads evenly.

**Whisper hallucinates on young children.** On one 4 s clip of a 6-year-old reading "Lilly likes
biscuit", unguarded Whisper small wrote "ni" 443 times. The guards (`max_tokens_per_second`,
`no_repeat_ngram_size`) are why the guarded model's WER is 0.260 against the same checkpoint's 0.416.
Runaways are reported as `asr_runaway_rate`, so they cannot hide in WER.

**How misreads are labelled.** A correctly read clip becomes a labelled misread by changing the page
text, not the audio (`data.with_synthetic_misreads`). This measures whether the pipeline catches a
reader saying a different word than the page. It does **not** measure partial or mispronounced words,
which real children produce and synthetic labels do not. Because the substituted page word is never in
the audio, recall is near 1.0 for every model; precision (false alarms) is what separates them.

## Slices

`age_band` (3-5, 6-8, 9-12, 13-17, adult) and `gender` from Speechocean762's speaker metadata. A slice
under 100 clips is reported but not judged (`primer.data.bias.SMALL_SLICE`).

| Slice | n | Baseline `asr_wer` | Chosen `asr_wer` |
|---|---|---|---|
| age 6-8 | 280 | 0.758 | 0.400 |
| adult | 220 | 0.150 | 0.150 |
| female | 300 | 0.206 | 0.206 |
| male | 200 | 0.818 | 0.362 |

**Age is the disparity.** The chosen model is 2.7x worse on 6-8-year-olds than on adults (gap 0.250),
down from 5x for the baseline (gap 0.607), which the 0.5 gap limit in `selection` rejects. The guards
help children only: adults are 0.150 with or without them. Mitigations: the runaway guards (in place);
lenient alignment so near-misses are not marked wrong (in place); evaluate and, if needed, fine-tune on
children's speech once MyST arrives (not done). Read-aloud stays optional and parent-enabled.

**The gender gap is mostly age.** Of the 200 male clips, 160 are children aged 6-8 (80%); of the 300
female clips, 120 are (40%). Boys' higher WER follows from that, so it is not reported as a gender
effect. A fair gender comparison needs WER by gender within each age band, which was not run.

**Accent cannot be measured on this data**: every Speechocean762 speaker's first language is
Mandarin. That is the slice scoping §9 worries about most; it needs MyST or Common Voice.

## Sensitivity

`train.py --sensitivity-on whisper-small-en-guarded` adds white noise at 20, 10 and 5 dB SNR and
changes speed to x0.9 and x1.1 (`sensitivity.py`). It was not run: six more passes over 500 clips
overheated the laptop (KAN-115). Decoding sensitivity is in the grid above: beam 1 against 5 (14 Nov),
page prompt on against off, guards on against off.

| Perturbation | `asr_wer` | change vs clean |
|---|---|---|
| _not yet run (KAN-115)_ | | |

## Mitigations and trade-offs

- **Lenient alignment.** Case, punctuation and near-misses (difflib ratio ≥ 0.8) count as correct, so
  accents and young speech are not marked wrong. 0.8 is a guess until measured on children.
- **Inserted words are never counted against the child.**
- **Runaway guards.** Output capped at 6 tokens per second of audio and no repeated 3-token runs, so
  an unclear clip cannot flag a whole page.
- **Privacy.** Audio is processed in memory and discarded; no waveform, transcript or child identifier
  is logged or sent to MLflow. Only aggregate metrics and settings are.

## Known limitations

- Not children reading stories: short prompts, Mandarin-L1 speakers. MyST access is KAN-101.
- Synthetic misreads only; real misreading (partial words, sounding out) is not covered.
- No phoneme-level check yet (KAN-113).
- Speechocean762 is read from Hugging Face directly, not through `primer-data`, at an unpinned
  revision (KAN-112).
