# Wiring SraVaani into Scout + hosting on GitHub Releases

## Short answer to "if I wire this up, will it work?"

**The files are drop-in compatible. The app is not yet aware of them, and it will
download the wrong files if you only add a name.**

Three things are already true and verified:

1. Filenames match exactly what `ParakeetEngine` looks for:
   `encoder-model.int8.onnx`, `decoder_joint-model.int8.onnx`, `nemo128.onnx`, `vocab.txt`
2. Tensor names and shapes match what the Rust code feeds:
   `audio_signal`/`length` → `outputs`/`encoded_lengths`, and
   `encoder_outputs`/`targets`/`target_length`/`input_states_1`/`input_states_2`
   → `outputs`/`output_states_1`/`output_states_2` with `[2,1,640]` states.
3. The decode loop needs **no change**. `decode_sequence` in `model.rs` splits
   logits at `vocab.len()` (ours is 5001, so 5001 + 5 durations) and advances
   `t += 1` on blank. That is exactly the behaviour the INT8 bundle was validated
   with — production text was byte-identical to FP32.

What is **not** true: the model registry, download URL, progress sizes and UI are
all hardcoded for Parakeet. If you add `sravaani-1.0-int8` without touching the
URL branch, the app will happily download **Parakeet's files** into a folder
called `sravaani-1.0-int8`, and it will fail at load time.

---

## The six edits

### 1. Register the model — `src-tauri/src/parakeet_engine/parakeet_engine.rs` (~L174)

```rust
let model_configs = [
    ("sravaani-1.0-int8", 632, QuantizationType::Int8, "Multilingual",
     "65 Indian languages — Kannada, Hindi, Tulu, Telugu, English and more"),
    ("parakeet-tdt-0.6b-v3-int8", 670, QuantizationType::Int8, "Ultra Fast (v3)",
     "Real time on M4 Max, latest version with int8 quantization"),
    ("parakeet-tdt-0.6b-v2-int8", 661, QuantizationType::Int8, "Fast (v2)",
     "Previous version with int8 quantization, good balance of speed and accuracy"),
];
```

`size_mb` is only used for the "Corrupted" status message; 632 MiB is the real
on-disk total (661,672,843 bytes).

### 2. Fix the download URL — same file, ~L593

The current logic is `if model_name.contains("-v2-") { ... } else { v3 }`, so any
new name falls through to Parakeet v3. Add an explicit branch **first**:

```rust
let base_url = if model_name.starts_with("sravaani") {
    // GitHub Release assets — must follow the 302 redirect to objects.githubusercontent.com
    "https://github.com/OWNER/REPO/releases/download/v1.0.0"
} else if model_name.contains("-v2-") {
    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main"
} else {
    "https://meetily.towardsgeneralintelligence.com/models/parakeet-tdt-0.6b-v3-onnx"
};
```

### 3. Add byte sizes — same file, ~L647 (`file_sizes`)

If a filename is missing from this map, `total_size_bytes` under-counts and the
progress bar runs past 100% or jumps backwards. Add a branch before the match:

```rust
let file_sizes: std::collections::HashMap<&str, u64> = if model_name.starts_with("sravaani") {
    [
        ("encoder-model.int8.onnx", 638_901_901u64),
        ("decoder_joint-model.int8.onnx", 20_461_221u64),
        ("nemo128.onnx", 2_240_814u64),
        ("vocab.txt", 68_907u64),
    ].iter().cloned().collect()
} else {
    match model_info.quantization { /* existing code unchanged */ }
};
```

### 4. Validation thresholds — same file, ~L288

**No change required.** The shared INT8 minimums are
encoder ≥ 580 MB (ours 609 MiB), decoder ≥ 8 MB (ours 19.5 MiB),
nemo128 ≥ 100 KB (ours 2.1 MiB), vocab ≥ 5 KB (ours 67 KB).

Only revisit if you later ship a *smaller* variant — these minimums are shared by
every INT8 model and would then be too strict.

### 5. Display metadata — `src/lib/parakeet.ts` (~L41 and ~L66)

```ts
// MODEL_DISPLAY_CONFIG
'sravaani-1.0-int8': {
  friendlyName: 'Bharat',
  icon: '🇮🇳',
  tagline: 'Kannada, Hindi + 63 Indian languages • 632 MB',
  tier: 'balanced',
},

// PARAKEET_MODEL_CONFIGS
'sravaani-1.0-int8': {
  description: '65 Indian languages and dialects, INT8 ONNX',
  size_mb: 632,
  accuracy: 'High',
  speed: 'Fast',
  quantization: 'Int8',
},
```

### 6. UI default + special-casing

- `src/components/TranscriptSettings.tsx` L30 — the `useState` fallback is the
  Parakeet v3 name; that is fine, the list comes from `discover_models()`.
- `src/components/ParakeetModelManager.tsx` L61 and L365–368 special-case
  `parakeet-tdt-0.6b-v3-int8` (badges, "recommended", delete protection). Read
  those two blocks; if the new model should get the same treatment, add its name
  to the condition, otherwise it renders as a plain row.
- `src/contexts/ConfigContext.tsx` L95 and `src/contexts/OnboardingContext.tsx`
  pin the default to v3. Leave them unless you want SraVaani to be the
  out-of-the-box default — see "Rollout order" below.

### Not needed, but recommended: checksum verification

The downloader currently checks only *minimum file size*, so a captive-portal HTML
page or a truncated file that happens to be large enough would pass. After the
download completes, parse `manifest.json` from the bundle and compare SHA-256
before flipping the model to `Available`. Failures should delete the directory and
return `Corrupted`, not silently load a bad graph.

---

## Hosting on GitHub Releases

### Do **not** commit the weights

GitHub blocks any file over **100 MiB** pushed through Git (it warns above 50 MiB).
`encoder-model.int8.onnx` is 609 MiB, so `git push` fails outright. Release assets
are different: **under 2 GiB per file, up to 1,000 assets per release, no total
size limit and no bandwidth quota.**

Git LFS is *not* a workaround worth using here: the free quota is ~1 GiB of storage
and ~1 GiB/month of bandwidth, so a single 632 MB bundle exhausts bandwidth after
roughly one and a half downloads.

### Repo layout (this is what you push)

```
sravaani-1.0-int8/
├── README.md
├── LICENSE
├── ATTRIBUTION.md
├── manifest.json
├── WIRING-AND-HOSTING.md
├── LOCAL-TESTING.md
├── BUILD-REPORT.md
├── test_local.py
└── .gitignore        # *.onnx, *.wav
```

Everything above is small; the four model files go to the Release only.

### Step by step

```bash
# 1. repo + first commit (weights ignored)
git init sravaani-1.0-int8 && cd sravaani-1.0-int8
printf '*.onnx\n*.wav\n.part\n' > .gitignore
git add . && git commit -m "SraVaani 1.0 INT8 ONNX bundle: docs, license, manifest"
git remote add origin git@github.com:OWNER/sravaani-1.0-int8.git
git push -u origin main

# 2. create the release
gh release create v1.0.0 --title "SraVaani 1.0 INT8 ONNX (632 MB)" \
  --notes "INT8 ONNX bundle of ARTPARK-IISc/SraVaani-1.0 (MIT). Verify SHA-256 against manifest.json."

# 3. upload the weights + manifest + license as assets
gh release upload v1.0.0 \
  ../models/sravaani-1.0-int8/encoder-model.int8.onnx \
  ../models/sravaani-1.0-int8/decoder_joint-model.int8.onnx \
  ../models/sravaani-1.0-int8/nemo128.onnx \
  ../models/sravaani-1.0-int8/vocab.txt \
  ../models/sravaani-1.0-int8/manifest.json \
  ../models/sravaani-1.0-int8/LICENSE \
  ../models/sravaani-1.0-int8/ATTRIBUTION.md
```

Resulting URL for the app config:

```
https://github.com/OWNER/sravaani-1.0-int8/releases/download/v1.0.0/encoder-model.int8.onnx
```

### Client behaviour to confirm

- **Redirects:** assets return 302 to `objects.githubusercontent.com`. `reqwest`
  follows up to 10 by default, but the builder in `download_model` sets no explicit
  policy — if you ever add `redirect(Policy::none())`, downloads break.
- **Range/resume:** GitHub serves release assets with `Range` support, so the
  existing resume logic works unchanged.
- **Pinning the tag:** the URL contains `v1.0.0`. Never delete or move that tag,
  or installed apps will 404. For a new build, add a new asset name or bump the
  tag *and* the code.
- **Re-uploads:** uploading a file with the same name to the same tag replaces it
  in place. This is the one way to silently ship different bytes than users
  already have — hence the checksum check.
- **Rate limits:** release-asset downloads do not consume the 60/hour API quota.

### Scale

At 632 MB per install, GitHub Releases is fine for thousands of downloads and costs
nothing. If you pass that, mirror the same files to Cloudflare R2 (zero egress) and
point the app at your own domain; keep GitHub as the public mirror. Do not add a CDN
layer before you actually need it.

---

## Rollout order

1. **Test locally first** — see `LOCAL-TESTING.md`. Do not skip this; the bundle has
   never been evaluated on real Indic audio.
2. Upload the release, download it back once, verify SHA-256.
3. Wire edits 1–3 (registry, URL, sizes). Confirm download → validate → transcribe.
4. Ship behind a non-default selection: users explicitly pick SraVaani, Parakeet
   stays default. This limits blast radius if accent/domain quality disappoints.
5. Only after real-world transcripts look good, consider making it the default in
   `ConfigContext` / onboarding.

## Failure modes checklist

| Symptom | Cause |
|---|---|
| Downloads Parakeet bytes into `sravaani-1.0-int8/` | missing URL branch (edit 2) |
| Progress bar exceeds 100% or stalls | filename missing from `file_sizes` (edit 3) |
| `Model directory appears corrupted` | partial download; minimum-size check failed |
| Loads but every transcript is empty | wrong `vocab.txt` (blank id must be 5000) |
| Crashes on `input_states_1` shape | decoder graph replaced with the un-adapted export (`[1,1,640]`) |
| Transcript is plausible but truncated words | expected on TTS/out-of-domain audio; check real recordings before blaming the bundle |
