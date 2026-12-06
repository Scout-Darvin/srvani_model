# Testing the bundle locally (before wiring it into the app)

No Rust build, no Tauri, no PyTorch. Just Python, `onnxruntime`, and your own audio.

## 1. Set up

```bash
cd models/sravaani-1.0-int8

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install onnxruntime numpy soundfile
```

## 2. Run it

```bash
python test_local.py meeting.wav
python test_local.py clip_kn.wav clip_hi.wav clip_kanglish.wav
python test_local.py meeting.wav --json
```

The script reads any format `libsndfile` understands (wav, flac, ogg), mono or
stereo, any sample rate — it downmixes and resamples to the 16 kHz mono the model
expects. It verifies every file against `manifest.json` before loading.

Expect roughly this on a 4-core laptop:

```
integrity: all SHA-256 checks passed
model loaded in 5.6s

sample.wav
  4.59s audio -> 0.01s frontend, 0.27s encoder, 0.11s decode  (RTF 0.086)
  31 tokens
  'please send the invoic to the fince team before friday afternoon'
```

That output is real, from a synthesized English clip on a 4 vCPU container. RTF
0.086 means ~12× faster than real time; in the app, VAD chunking makes throughput
even less of a concern than this number suggests.

## 3. What to actually check

Run **2–3 real recordings per language** you care about. Synthetic TTS is a
pipeline smoke test, not an accuracy test — it flatters the model and it cannot
tell you anything about Kannada morphology.

| Check | Why it matters |
|---|---|
| Does it transcribe Kannada in **Kannada script**? | No language tag is passed; script selection is implicit. If you get Latin transliteration, the tokenizer/vocab mapping is wrong |
| Do Hindi numbers/English product names come through on Hinglish audio? | This is the code-switching case your users will hit constantly |
| Are **word endings** intact ("meeting-e" not "meetin")? | Truncation is the first symptom of aggressive quantization or a frame-stepping bug |
| Empty transcript on real speech | Frontend mismatch — stop and investigate, do not ship |
| Repeated tokens (`the the the the`) | Decoder state not threaded correctly |
| Timing per language | Kannada/Tulu utterances with long agglutinative words take more decoder steps |

**Do not** judge quality by the English number. Hindi/Kannada are the reason this
model exists; a bundle can look great in English and be unusable in Kannada.

## 4. A/B against what you already have

The FP32 SraVaani graph (1.69 GB) is not in this folder — it was deleted with the
build workspace. To A/B int8 vs fp32, re-download
[`killbanhar/sravaani-onnx`](https://huggingface.co/killbanhar/sravaani-onnx) and
run the same clip through both. Practical alternative that needs no extra download:
transcribe the same clips in Scout with Parakeet (`parakeet-tdt-0.6b-v3-int8`) and
compare. Parakeet will be worse on Kannada and better on English; that is expected.

## 5. Sharing it with someone (zip)

Yes — zip it, with two rules:

1. **Keep `LICENSE` and `ATTRIBUTION.md` in the zip.** MIT requires the notice to
   travel with the weights. Removing them to "clean up" is the one thing that turns
   a legal redistribution into a license violation.
2. **Expect ~632 MB.** INT8 weights are high-entropy, so zip saves ~1–2%, not 5×.
   Email will reject it; use a cloud link or split it:

```bash
# 7-Zip, split into 500 MB parts for transfer
7z a -v500m sravaani-1.0-int8.7z sravaani-1.0-int8/
```

Their machine needs Python + the three pip packages to run `test_local.py`, or
Scout with the wiring done. There is no double-clickable app in this folder.

## 6. Testing inside the app before flipping the default

Two ways, in increasing fidelity:

- **Fake it:** copy this folder into the app's models directory as
  `sravaani-1.0-int8/`. With edits 1–3 from `WIRING-AND-HOSTING.md` applied,
  `discover_models()` will see the files already present and mark it `Available`
  — no download needed. This is the fastest way to test the Rust path.
- **Real path:** upload the release, point the URL at it, and let the app download
  it. This is the only way to exercise resume, progress, and the redirect.

Find the models directory from the app's config (`models_dir` in
`parakeet_engine.rs`); on Windows it lives under the app data folder.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `checksum mismatch` | partial/corrupt download — re-copy the file, don't force `--skip-check` |
| `ModuleNotFoundError: soundfile` | `pip install soundfile` (the wheel bundles libsndfile) |
| Very slow (RTF > 1) | container/WSL with < 4 GB free, or CPU contention; try `--threads 2` |
| Audio sounds sped up / chipmunk | source sample rate misdetected — re-export as 16 kHz mono wav |
| Everything is blank | check `vocab.txt` line count is 5001 and `<blk> 5000` is the last line |
