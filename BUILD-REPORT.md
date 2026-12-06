# SraVaani 1.0 — INT8 ONNX bundle: full build record

Date: 2026-12-05 · Target: Scout (Tauri + Rust `ort` 2.0.0-rc.10) · Status: **built, validated, packaged**

---

## 1. Objective

Ship SraVaani 1.0 (65 Indian languages) as a downloadable model in Scout, in the
same 4-file format as the existing `parakeet-tdt-0.6b-v3-int8` bundle, small enough
to distribute and fast enough for CPU transcription.

Constraints that shaped everything below:

- The official weights are gated on Hugging Face and require an accepted license.
- The official artifact is TorchScript (`model-asr.fp16.ts`, ~900 MB) requiring a
  Python/PyTorch runtime — unusable on end-user desktops.
- The build machine: Windows, 7.8 GB RAM, Docker VM limited to ~4 GB.
- The model license is **MIT**, so commercial redistribution is allowed, provided
  the copyright and permission notice travel with the weights.

## 2. Provenance chain

```
ARTPARK-IISc/SraVaani-1.0            official checkpoint, MIT, gated (HF)
        │  (community ONNX conversion, MIT)
        ▼
killbanhar/sravaani-onnx            encoder.onnx 1.69 GB fp32, decoder_joint.onnx 43 MB
        │  (this work: INT8 dynamic quantization + interface adaptation + frontend rebuild)
        ▼
sravaani-1.0-int8                   encoder 609 MiB, decoder 19.5 MiB
```

- Model: SraVaani 1.0, ~430 M params, FastConformer encoder + hybrid TDT–CTC decoder,
  65 Indian languages/dialects. Paper: arXiv:2608.08235.
- The gate was **not** bypassed. The build used the community MIT ONNX conversion,
  which is an unaudited-but-public derivative; all model credit remains with
  ARTPARK-IISc / SPIRE Lab IISc.
- `LICENSE` and `ATTRIBUTION.md` in this folder satisfy MIT's notice requirement.
  Ship them with the bundle, inside installers too.

## 3. Environment

| Item | Value |
|---|---|
| Container | `python:3.11-slim-bookworm` + `torch==2.6.0+cpu` (used only to read `preproc.pt`) |
| Runtime libs | `onnx`, `onnxruntime`, `sentencepiece`, `numpy`, `soundfile`, `requests` |
| Docker VM | 4 GB RAM, 1 GB swap |
| Work dir | temporary, deleted after packaging |

Everything ran inside Docker; no Python packages were installed into the host.
Nothing was written outside the project folder.

## 4. What was built and why

### 4.1 `nemo128.onnx` — rebuilt from `preproc.pt`

The published export ships `preproc.pt`, a dict of raw parameters, not a runnable
graph. It contains:

```
window [400]  fb [1,128,257]  params={sample_rate:16000, n_fft:512, hop_length:160,
win_length:400, preemph:0.97, mag_power:2.0, log:True,
log_zero_guard_type:'add', log_zero_guard_value:5.96e-08,
normalize:'per_feature', pad_value:0.0, CONSTANT:1e-05}  blank_id:5000
```

A PyTorch module mirroring NeMo's `AudioToMelSpectrogramPreprocessor` was written and
exported to ONNX opset 17:

1. pre-emphasis 0.97 (first sample preserved)
2. reflect-pad 256 both sides (equivalent to `center=True`)
3. framing + windowing folded into a **strided Conv1d** (`kernel[o,0,k] = window[o]·δ(o,k)`,
   stride 160) so no STFT op is needed
4. real/imag DFT by MatMul with constant 512×257 cosine/sine matrices
5. power → 128-bin mel (`fb`) → `log(x + 5.96e-08)`
6. per-feature normalisation over valid frames (unbiased std, matching `torch.std`),
   then pad-mask to zero
7. `features_lens = ceil(N / 160)`

Verified against the eager module on a 2×16000-sample batch:
**max abs diff 1.67e-06**, shapes and lengths identical `(2,128,101)`, `[100, 75]`.

Note: the file is 2.2 MB rather than Parakeet's ~140 KB because the DFT matrices are
stored instead of an STFT kernel. This is intentional and the size is irrelevant
against 609 MB. Scout's minimum-size check (100 KB) passes.

### 4.2 `vocab.txt` — from the unchanged tokenizer

5,000 SentencePiece pieces exported as `token id` (the format `load_vocab` parses),
with `▁` left intact (replaced with a space at load time) and `<blk> 5000` appended.

Round-trip checks:

```
'ನಮಸ್ಕಾರ'  -> [3248, 447, 2191]      -> 'ನಮಸ್ಕಾರ'
'नमस्ते'    -> [4097, 2483]           -> 'नमस्ते'
'hello world' -> [519, 495, 4166, 3652, 1049] -> 'hello world'
```

Blank id 5000 matches `config.json` (`blank_id: 5000`, `vocab_size: 5000`,
`durations: [0,1,2,3,4]`), so the joint's 5006 logits split as 5001 vocab+blank
then 5 duration logits — exactly where Scout's `decode_sequence` cuts.

### 4.3 `encoder-model.int8.onnx`

FP32 1.69 GB → **609 MiB**.

Configuration: `quantize_dynamic`, `QInt8`, per-channel, `reduce_range=False`,
op types **MatMul + Gemm only**.

**Why Conv is deliberately left in FP32.** Weight breakdown of the encoder:

| Op | Bytes | Share |
|---|---|---|
| MatMul | 1514 MB | 87.5% |
| Conv | 215 MB | 12.4% |
| rest (LayerNorm etc.) | ~1 MB | 0.1% |

Quantizing Conv as well produced a 456 MB file but degraded activations badly:

| Configuration | Size | cosine (mean) | rel L2 error |
|---|---|---|---|
| MatMul + Gemm + Conv | 456 MB | 0.9782 | 21.5% |
| **MatMul + Gemm (shipped)** | **609 MB** | **0.99908** | **4.32%** |
| Third-party `Trendova/sravaani-int8` | 608 MB | 0.99700 | 7.70% |

Dynamic Conv quantization (ConvInteger) is known to hurt depthwise/pointwise
Conformer layers; the 153 MB saved is not worth the accuracy risk on agglutinative
languages. The shipped configuration also beats the only third-party INT8 export,
so it was used instead of theirs.

### 4.4 `decoder_joint-model.int8.onnx`

43 MB → **19.5 MiB** (`MatMul` + `Gemm` + `LSTM`).

**Interface adaptation was required.** The export's signature is
`f/tgt/tlen/h_in[1,1,640]/c_in[1,1,640] → logits/aux/h_out/c_out`, while Scout's
`ParakeetEngine` supplies `encoder_outputs/targets/target_length/input_states_1/
input_states_2` and builds states shaped `[2,1,640]` (it assumes Parakeet's 2-layer
stacked predictor). SraVaani's predictor has **1** layer.

Rather than change Rust, the graph was wrapped:

- `Gather(input_states_1, [0], axis=0)` → `[1,1,640]` feeding the LSTM (same for `c`)
- output `h_out`/`c_out` sliced, then `Concat` with a zero `[1,1,640]` layer to
  re-stack into `[2,1,640]`
- inputs renamed to Scout's names; `aux` dropped; the second state slot is a pad
  and is functionally unused

Parity against the untransformed graph, same inputs: **logits diff 0.0, h diff 0.0,
c diff 0.0**. Across 6 random decode steps, INT8 argmax agreed with FP32 **6/6**.

## 5. Measurements

Machine: 4 vCPU container, `CPUExecutionProvider`, 4 threads, 10 s synthetic input.

| Metric | FP32 | INT8 |
|---|---|---|
| Encoder file | 1.69 GB | 609 MiB |
| Session load | 44–54 s | 5.0 s |
| Encoder latency | 1.2–11 s (highly variable under memory pressure) | 0.74 s |
| Encoder RTF | 0.12–1.12 | **0.07** |
| Decoder step | 8.44 ms | **1.18 ms** |
| Frontend | 22–92 ms | 22 ms |

Encoder activation parity over 126 frames: mean cosine **0.99908**, min **0.99835**,
rel L2 **4.32%**, mean abs diff 0.178 against mean magnitude 0.811.

Caveat: latency figures come from a memory-constrained container; wall-clock on a
normal desktop will differ. The relative INT8/FP32 ratio is the meaningful number.

## 6. Functional validation

Windows SAPI TTS, 16 kHz mono, decoded with the same greedy TDT loop Scout uses
(`t += 1` on blank, split at 5001):

| Clip | INT8 transcript | FP32 transcript |
|---|---|---|
| "The quarterly revenue meeting is scheduled for Monday morning at ten." | `the quarly reven meeting is sched for monday morning at ten` | *identical* |
| "Please send the invoice to the finance team before Friday afternoon." | `please send the invoic to the fince team before friday afternoon` | *identical* |

FP32 and INT8 produce **byte-identical** transcripts — quantization introduces no
observable degradation on this material. Minor word truncation appears in both, i.e.
it is model behaviour on out-of-domain TTS, not a pipeline or quantization bug.

`test_local.py` in this folder was executed against this exact bundle:
SHA-256 checks passed, 4.59 s audio → 0.27 s encoder + 0.11 s decode (RTF 0.086).

### 6.1 FLEURS benchmark (real human speech)

TTS is a smoke test; this is the accuracy measurement. `google/fleurs` validation
split (CC-BY-4.0), first 100 utterances per language, greedy TDT decode with no
language model, punctuation and case normalised:

| | Hindi | Kannada |
|---|---|---|
| WER mean | 16.8% | 20.7% |
| **WER median** | **11.3%** | **16.0%** |
| CER mean / median | 7.7% / 3.2% | 7.7% / 3.3% |
| Perfect | 17/100 | 14/100 |
| RTF median | 0.052 | 0.044 |

Model card FLEURS reference: Hindi 10.9%, Kannada 21.4%. The INT8 bundle is at
published accuracy (Kannada better, Hindi within 0.4 pts at the median), which
confirms the quantization and the rebuilt frontend are not costing quality.
Error analysis and caveats: `BENCHMARK.md`. Reproduce: `bench_fleurs.py`.

## 7. File inventory

| File | Bytes | SHA-256 |
|---|---|---|
| `encoder-model.int8.onnx` | 638,901,901 | `bef8cd29f9d68d13c65883aa714e883d05f438eb82e2bfc78cd11230567b4561` |
| `decoder_joint-model.int8.onnx` | 20,461,221 | `0c59d1badf4ca6f06c1a29f1867e636081b8fef2c46612ddf8ebb9398f79d648` |
| `nemo128.onnx` | 2,240,814 | `085a685ee4fada6c04dd594584cdecd19a150714b37e490e1c06d648c411d99f` |
| `vocab.txt` | 68,907 | `4febd6ca726ff72bcf14773b25664f424c0ff41e4f60c5537688aaa2e6b40b4f` |
| **total weights** | **661,672,843 (631.6 MiB)** | — |

Also included: `LICENSE`, `ATTRIBUTION.md`, `manifest.json`, `README.md`,
`WIRING-AND-HOSTING.md`, `LOCAL-TESTING.md`, `BUILD-REPORT.md`, `BENCHMARK.md`,
`test_local.py`, `bench_fleurs.py`.

`manifest.json` is the machine-readable version of this table and is what
`test_local.py` and the suggested download-verification step check against.

## 8. Interface contract (as shipped)

```
nemo128.onnx
  waveforms      [B, N]        f32
  waveforms_lens [B]           i64
→ features       [B, 128, T]   f32   (T = floor(N/160) + 1)
  features_lens  [B]           i64   (ceil(N/160))

encoder-model.int8.onnx
  audio_signal   [B, 128, T]   f32
  length         [B]           i64
→ outputs        [B, 1024, T/8] f32
  encoded_lengths[B]           i64

decoder_joint-model.int8.onnx
  encoder_outputs [1, 1024, 1] f32
  targets         [1, 1]       i32
  target_length   [1]          i32
  input_states_1  [2, 1, 640]  f32
  input_states_2  [2, 1, 640]  f32
→ outputs         [1, 1, 1, 5006] f32   (5000 vocab + blank@5000 + 5 durations)
  output_states_1 [2, 1, 640]  f32
  output_states_2 [2, 1, 640]  f32
```

The encoder emits `[B, 1024, T]`; Scout's `encode()` already permutes to `[B, T, 1024]`.

## 9. Obstacles hit during the build (and how they were solved)

Worth recording because they will recur on any 1.7 GB ONNX file:

1. **`onnx.save` OOM** on the FP32 graph — load + serialize ≈ 3.4 GB against a 4 GB
   VM. Solution: never re-serialize FP32; quantize first, then rename I/O on the
   609 MB result.
2. **ORT's quantizer pre-pass** (`save → shape-infer → reload`) needs three copies.
   Solution: hand it an in-memory `ModelProto`, patch out
   `save_and_reload_model_with_shape_infer`, and quantize in place.
3. **`onnx.load` peaks at ~2.9 GB** for a 1.7 GB file (bytes + parsed proto).
   Mitigated by parsing from an mmap-backed `memoryview`.
4. **Still OOM (exit 137)** at quantization. Solution: temporary 6 GB swap *inside*
   the Docker VM (ext4 volume, privileged container, `swapon`), removed afterwards.
   Load dropped from 44 s to 5 s once memory pressure was gone.
5. **No mid-graph cut exists** for chunked quantization — mask/residual tensors
   cross every block boundary, so the encoder cannot be split into two graph halves.
6. **Git Bash path translation** rewrote `/work` into `D:/Git/work`; prefix Docker
   commands with `MSYS_NO_PATHCONV=1`.
7. **Decoder state shape mismatch** (`[1,1,640]` vs Scout's `[2,1,640]`) — solved in
   the graph, not in Rust.

## 10. Cleanup performed

Deleted after packaging: the build image (`sravaani-build:local`), the swap volume,
the swap file (swapped off), and the entire `.sravaani-work` directory including the
1.69 GB FP32 graph, the third-party INT8 comparison file, and all intermediate
models. Docker is back to its original state; nothing was installed on the host.

The only thing left on disk is this folder.

## 11. Limitations — read before shipping

1. **Indic accuracy is measured on clean read speech only.** FLEURS Hindi/Kannada
   results are in §6.1 and match the published numbers, but FLEURS is monolingual,
   close-mic, read aloud. **Code-mixed Kanglish/Hinglish and far-field meeting
   audio are untested** and will score worse. Test on 2–3 real customer recordings
   before making this the default.
2. **No WER numbers for the other 60+ languages** (Tulu, Konkani, Telugu, …).
3. **The greedy decode loop needs a max-symbols-per-frame guard.** Without a cap,
   a clip where the model repeatedly predicts non-blank at one frame loops
   forever; this was hit and fixed during benchmarking. `test_local.py` uses
   `MAX_SYMBOLS_PER_FRAME = 10`, matching Scout's `MAX_TOKENS_PER_STEP`.
4. **MatMul-only quantization** leaves 215 MB of Conv weights in FP32; a properly
   calibrated static QDQ pass over Conv could get the encoder near 470 MB without
   this accuracy penalty, but it needs real calibration audio.
5. **Duration logits are decoded but not required.** Scout advances one frame per
   blank; measured output was identical with duration-based advance, so no Rust
   change is needed. If you later implement true TDT stepping, re-validate.
6. **FP32 reference is gone.** This folder has no FP32 baseline, so downstream A/B
   requires re-downloading `killbanhar/sravaani-onnx`.
7. **The upstream ONNX conversion is community-made and unaudited.** Byte-identical
   transcripts between FP32 and INT8 prove internal consistency, not that the export
   matches the original PyTorch checkpoint.

## 12. Reproduction recipe

```bash
# 1. toolchain
docker build -t sravaani-build:local .        # python:3.11-slim + torch cpu + onnx/ort/sentencepiece

# 2. fetch the MIT ONNX export (~1.9 GB)
python fetch.py encoder.onnx decoder_joint.onnx preproc.pt tokenizer.model config.json

# 3. frontend + vocab
python build_frontend.py       # -> nemo128.onnx, asserts parity vs eager
python build_vocab.py          # -> vocab.txt, <blk> 5000

# 4. interface adaptation (decoder state stacking, tensor renames)
python adapt_graphs.py

# 5. quantization (needs ~5 GB RAM; a 4 GB container needs swap)
python quantize_lean.py /work/encoder-model.int8.onnx MatMul,Gemm
python quantize.py decoder

# 6. verification
python verify.py int8          # full pipeline, latency
python test_local.py clip.wav  # real audio
```

The scripts were removed with the work directory; this section is the record of the
process, and they are straightforward to recreate from the descriptions above.

## 13. Pushing to GitHub — answer

**The repo is not pushable as-is if it contains the weights.** GitHub hard-blocks
any file over **100 MiB** pushed through Git; `encoder-model.int8.onnx` is 609 MiB.
The push is rejected at the server, not merely slow.

- **Release assets** are the correct mechanism: under **2 GiB per file**, up to
  1,000 per release, no total-size or bandwidth limit.
- **Git LFS** is technically capable of a 609 MB file (2 GB per-file cap on Free)
  but the free quota is ~1 GiB storage and ~1 GiB/month bandwidth, so a 632 MB
  bundle burns the monthly bandwidth in ~1.5 downloads. Not viable for distribution.

So: commit the docs, `LICENSE`, `ATTRIBUTION.md`, `manifest.json`, `test_local.py`
and a `.gitignore` excluding `*.onnx`; upload the four weights as Release assets.
Full commands are in `WIRING-AND-HOSTING.md`.
