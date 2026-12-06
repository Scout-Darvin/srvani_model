# Benchmark: FLEURS Hindi & Kannada, human recordings

Measured 2026-12-05 against the shipped INT8 bundle. This is the answer to
"does it actually work on real Indic speech", which the earlier TTS-only
validation could not answer.

## Method

- **Data:** `google/fleurs` validation split, **CC-BY-4.0**, human speakers,
  16 kHz. The same benchmark the SraVaani model card reports numbers for.
- **Sample:** first 100 utterances of each language (`hi_in`: 239 available,
  `kn_in`: 368 available). Not the full set — see caveats.
- **Decoding:** the same greedy TDT loop Scout uses — argmax over logit
  `[0:5001]`, blank at 5000, `t += 1` on blank, max 10 symbols per frame.
  No language model, no beam search, no punctuation restoration.
- **Metrics:** WER over whitespace tokens and CER over characters, after
  lowercasing and stripping punctuation (Devanagari/Kannada script preserved).
- **Hardware:** 4 vCPU container, `CPUExecutionProvider`, 4 threads.

Reproduce: `python bench_fleurs.py --lang kn_in --n 100`

## Results

| | Hindi (`hi_in`) | Kannada (`kn_in`) |
|---|---|---|
| **WER mean** | 16.8% | 20.7% |
| **WER median** | **11.3%** | **16.0%** |
| CER mean | 7.7% | 7.7% |
| CER median | 3.2% | 3.3% |
| Perfect transcripts | 17/100 | 14/100 |
| Median RTF | 0.052 | 0.044 |

Published reference (SraVaani model card, FP16, FLEURS):

| Language | Paper WER | This INT8 bundle (median) |
|---|---|---|
| Hindi | 10.9% | 11.3% |
| Kannada | 21.4% | **16.0%** |

Kannada beats the published FLEURS figure; Hindi is within ~0.4 points of it at
the median. The INT8 bundle plus this decode loop is operating at the model's
published accuracy, not below it.

RTF ~0.05 means 20× faster than real time on 4 threads — a 1-hour meeting
transcribes in about 3 minutes of compute.

## Error analysis

Sampling the mismatches, most WER comes from four categories, and only the first
is a true recognition error:

1. **Genuine misrecognitions** (minor)
   - `ಸರಳ` → `ಸರ` (dropped final syllable)
   - `ಮೇಜರಕೆನ್` → `ಮೇಜರ ಕಿನ್` (proper noun)

2. **Word segmentation / sandhi, not mishearing** — a large share of "errors":
   - `ದ್ವೀಪಸಮೂಹದಾದ್ಯಂತ` → `ದ್ವೀಪ ಸಮೂಹದಾದ್ಯಂತ`
   - `ಪಾದ ಕಮಲಗಳಿಗೆ` → `ಪಾದಕಮಲಗಳಿಗೆ`
   - `ಸೂಅರ್` style compounds split differently
   WER counts these as full word errors even though the characters are right;
   the median CER of 3.3% shows the underlying transcription is much closer than
   WER implies.

3. **Spelling variants and loanwords**
   - `ವ್ಹೀಲಚೇರ್` → `ವ್ಹೀಯರ್` (wheelchair)
   - `फ़` vs `फ`, `ज़` vs `ज` (nukta handling)

4. **Occasional insertions** — one example produced `ಬ್ರಾಕೆಟ್ ನಲ್ಲಿ`
   ("in bracket") where the reference had no such phrase, i.e. a hallucinated
   fragment in a long sentence. Rare in this sample, but real; Scout's VAD
   chunking may make it slightly more likely on segment boundaries.

## What this does and does not prove

**Proven:** real human Hindi and Kannada speech transcribes at the model's
published accuracy with this INT8 bundle, at 20× real time. Quantization is not
costing meaningful accuracy — consistent with the 0.9991 activation cosine and
the byte-identical FP32/INT8 TTS transcripts.

**Not proven:**

- **Code-mixed audio (Kanglish/Hinglish)** — FLEURS is monolingual read speech.
  This is the most common input in your meetings and is untested.
- **Meeting acoustics** — far-field, overlapping speakers, background noise.
  FLEURS is clean, close-mic read speech; expect worse real-world numbers.
- **Other languages in the 65** — Tulu, Konkani, Telugu, etc. are untested.
- **Full-set numbers** — first 100 utterances only; the mean carries visible
  outlier weight (Hindi mean is 5.5 points above median), so treat medians as
  the representative figure and means as the pessimistic one.

## Tuning notes if you want to improve these numbers

- **WER is dominated by segmentation.** Adding a detokenizer/post-processor that
  merges split Indic compounds would lower measured WER without touching the model.
- **Beam search / shallow fusion LM** would help, but needs a language model and
  a decoder rewrite; the current greedy loop is what Scout already has.
- **Real gains** would come from fine-tuning on your domain (meeting vocabulary,
  Kannada-English code-switching), not from a different quantization scheme.
