#!/usr/bin/env python3
"""Transcribe audio with the SraVaani 1.0 INT8 bundle — no app, no Rust, no PyTorch.

    pip install onnxruntime numpy soundfile
    python test_local.py meeting.wav
    python test_local.py clip1.wav clip2.wav --json

Wav (or anything libsndfile reads), mono or stereo, any sample rate.
Verifies the bundle's SHA-256 against manifest.json before loading.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_RATE = 16000
VOCAB_WITH_BLANK = 5001  # 5000 pieces + blank at index 5000
MAX_SYMBOLS_PER_FRAME = 10  # matches MAX_TOKENS_PER_STEP in Scout's Rust decoder


def verify_manifest(model_dir):
    path = os.path.join(model_dir, "manifest.json")
    if not os.path.exists(path):
        print("! no manifest.json found — skipping integrity check", file=sys.stderr)
        return
    man = json.load(open(path))
    for name, meta in man["files"].items():
        fp = os.path.join(model_dir, name)
        if not os.path.exists(fp):
            sys.exit(f"missing file: {name}")
        h = hashlib.sha256()
        with open(fp, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != meta["sha256"] or os.path.getsize(fp) != meta["bytes"]:
            sys.exit(f"checksum mismatch for {name} — re-download the bundle")
    print("integrity: all SHA-256 checks passed")


def load_audio(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        n = int(round(len(audio) / sr * SAMPLE_RATE))
        idx = np.linspace(0, len(audio) - 1, n)
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    return audio


class Pipeline:
    def __init__(self, model_dir, threads=4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        p = lambda f: os.path.join(model_dir, f)  # noqa: E731
        self.fe = ort.InferenceSession(p("nemo128.onnx"), opts, providers=["CPUExecutionProvider"])
        self.enc = ort.InferenceSession(p("encoder-model.int8.onnx"), opts, providers=["CPUExecutionProvider"])
        self.dj = ort.InferenceSession(p("decoder_joint-model.int8.onnx"), opts, providers=["CPUExecutionProvider"])
        with open(p("vocab.txt"), encoding="utf-8") as fh:
            self.vocab = [ln.split(" ")[0].replace("\u2581", " ") for ln in fh.read().splitlines()]

    def transcribe(self, audio):
        t0 = time.time()
        feats, flens = self.fe.run(None, {
            "waveforms": audio[None, :],
            "waveforms_lens": np.array([len(audio)], dtype=np.int64),
        })
        t_fe = time.time()
        enc_out, enc_lens = self.enc.run(None, {"audio_signal": feats, "length": flens})
        t_enc = time.time()

        h = np.zeros((2, 1, 640), dtype=np.float32)   # stacked LSTM state
        c = np.zeros((2, 1, 640), dtype=np.float32)
        tokens = []
        t = 0
        symbols_here = 0
        T = min(int(enc_lens[0]), enc_out.shape[2])
        while t < T:
            frame = np.ascontiguousarray(enc_out[0, :, t].reshape(1, 1024, 1))
            tgt = np.array([[tokens[-1] if tokens else 5000]], dtype=np.int32)
            res = self.dj.run(None, {
                "encoder_outputs": frame,
                "targets": tgt,
                "target_length": np.array([1], dtype=np.int32),
                "input_states_1": h,
                "input_states_2": c,
            })
            logits = res[0].reshape(-1)
            h, c = res[1], res[2]
            tok = int(np.argmax(logits[:VOCAB_WITH_BLANK]))
            dur = int(np.argmax(logits[VOCAB_WITH_BLANK:]))
            if tok != 5000 and symbols_here < MAX_SYMBOLS_PER_FRAME:
                tokens.append(tok)   # non-blank: emit, stay on this frame
                symbols_here += 1
                continue
            # blank (or symbol cap hit): advance by predicted duration
            t += max(dur, 1)
            symbols_here = 0

        t_dec = time.time()
        text = "".join(self.vocab[i] for i in tokens if i < len(self.vocab))
        return {
            "text": text.strip(),
            "tokens": len(tokens),
            "duration_s": round(len(audio) / SAMPLE_RATE, 2),
            "frontend_s": round(t_fe - t0, 2),
            "encoder_s": round(t_enc - t_fe, 2),
            "decoder_s": round(t_dec - t_enc, 2),
            "rtf": round((t_enc - t0 + t_dec - t_enc) / (len(audio) / SAMPLE_RATE), 3),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", nargs="+", help="audio file(s) to transcribe")
    ap.add_argument("--model-dir", default=HERE, help="bundle directory (default: script's dir)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()

    if not args.skip_check:
        verify_manifest(args.model_dir)

    t0 = time.time()
    pipe = Pipeline(args.model_dir, args.threads)
    print(f"model loaded in {time.time() - t0:.1f}s")

    results = []
    for path in args.audio:
        audio = load_audio(path)
        r = pipe.transcribe(audio)
        r["file"] = os.path.basename(path)
        results.append(r)
        if not args.json:
            print(f"\n{path}")
            print(f"  {r['duration_s']}s audio -> {r['frontend_s']}s frontend, "
                  f"{r['encoder_s']}s encoder, {r['decoder_s']}s decode  (RTF {r['rtf']})")
            print(f"  {r['tokens']} tokens")
            print(f"  {r['text']!r}")

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
