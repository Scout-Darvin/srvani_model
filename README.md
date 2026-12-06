# SraVaani 1.0 — INT8 ONNX bundle for Scout

Drop-in replacement for the `parakeet-tdt-0.6b-v3-int8` bundle. Same four files,
same filenames, same tensor interface — `ParakeetEngine` loads it without code changes.

| File | Size | Notes |
|---|---|---|
| `encoder-model.int8.onnx` | 609 MB | `audio_signal [B,128,T]`, `length [B]` → `outputs [B,1024,T/8]`, `encoded_lengths [B]` |
| `decoder_joint-model.int8.onnx` | 20 MB | `encoder_outputs [1,1024,1]`, `targets [1,1]`, `target_length [1]`, `input_states_1/2 [2,1,640]` → `outputs [1,1,1,5006]`, `output_states_1/2 [2,1,640]` |
| `nemo128.onnx` | 2.2 MB | `waveforms [B,N]`, `waveforms_lens [B]` → `features [B,128,T]`, `features_lens [B]` |
| `vocab.txt` | 69 KB | `token id` per line, `<blk>` at 5000 |
| `manifest.json` | 1 KB | sizes + SHA-256 for integrity checks |
| `LICENSE`, `ATTRIBUTION.md` | — | MIT; must ship with the bundle |

Total download: **632 MB** (vs 1.69 GB FP32).

## Documentation

| File | Contents |
|---|---|
| `WIRING-AND-HOSTING.md` | The six code edits to add this model to Scout, plus GitHub Releases hosting |
| `LOCAL-TESTING.md` | How to transcribe your own audio before touching the app |
| `BENCHMARK.md` | FLEURS Hindi/Kannada WER results and error analysis |
| `BUILD-REPORT.md` | Full record: provenance, quantization decisions, measurements, hashes, limitations |
| `test_local.py` | Standalone harness — `python test_local.py clip.wav` |
| `bench_fleurs.py` | Reproduce the WER benchmark on FLEURS validation audio |

## GitHub Releases hosting

Yes, single-click downloads work, with caveats worth knowing:

- GitHub's per-asset limit is 2 GiB, so 609 MB is fine.
- Release assets are served over a CDN with `Range` support, so resumable and
  parallel downloads work.
- The URL pattern is stable across releases only if you keep the tag:
  `https://github.com/<owner>/<repo>/releases/download/<tag>/<file>`
- Downloads redirect (302) to `objects.githubusercontent.com`. Any HTTP client
  must follow redirects — `reqwest` does by default, but check the Scout download
  path explicitly enables `redirect::Policy::limited(...)`.
- Release-asset downloads do **not** hit the 60 req/hour API rate limit (only the
  REST API does), so this is fine for a desktop installer.
- Re-uploading a file with the same name and tag replaces it in place, so a
  botched build silently changes what your users get. Always verify SHA-256
  against `manifest.json` after download and refuse to load on mismatch.
- No SLA: GitHub has had release-download outages. For a paid product, put the
  same files on Cloudflare R2 (zero egress) behind your own domain and keep
  GitHub as a mirror.

For ~632 MB per install, releases are efficient enough for thousands of downloads.
Below that scale, don't add complexity; above it, move to R2.

## Quantization configuration

- Dynamic INT8, per-channel, `MatMul` + `Gemm` only.
- Conv layers deliberately left in FP32. Quantizing them as well shrinks the
  encoder to 456 MB but measurably degrades activations (cosine 0.978 vs 0.9991),
  which matters for agglutinative Indic languages. The 153 MB is worth paying.
- Decoder LSTM and joint MatMuls are quantized: 43 MB → 20 MB, argmax agreement
  with FP32 was 6/6 on random steps, and 7× faster per decode step.

## Measured on this machine (4 vCPU container, CPUExecutionProvider)

| | FP32 | INT8 |
|---|---|---|
| Session load | 44–54 s | 5 s |
| Encoder, 10 s audio | 1.2–11 s (highly variable) | 0.74 s (74 ms per audio-second, RTF 0.07) |
| Decoder step | 8.44 ms | 1.18 ms |

Encoder activations vs FP32: cosine similarity 0.99908 mean / 0.99835 min,
relative L2 error 4.32%.

## Validation status

- Frontend rebuilt from `preproc.pt` matches eager PyTorch to 1.7e-06.
- Windows TTS English: FP32 and INT8 produce **byte-identical transcripts**.
- **FLEURS (human recordings, CC-BY-4.0), 100 utterances each:**
  - Hindi — **11.3% median WER** (16.8% mean), model card reports 10.9%
  - Kannada — **16.0% median WER** (20.7% mean), model card reports 21.4%
  - 20× real time on 4 CPU threads (RTF 0.05)
- **Still unvalidated:** code-mixed Kanglish/Hinglish, far-field meeting audio,
  and the other 60+ languages. FLEURS is clean read speech; your meeting audio
  will score worse. See `BENCHMARK.md`.

## Known interface notes

- The decoder takes a **stacked 2-layer LSTM state** because that is what
  `ParakeetEngine` builds (`create_decoder_state` uses `state_shape[0] == 2`).
  SraVaani's predictor is 1 layer; the graph selects layer 0 on input and re-stacks
  on output, so the second slot is a zero pad and is functionally unused.
- The encoder emits `[B, 1024, T]`; Scout already permutes this to `[B, T, 1024]`.
- `vocab.txt` uses the `token id` format parsed by `load_vocab`, with `▁` mapped to
  a space at load time.
"# srvani_model" 
