#!/usr/bin/env python3
"""WER/CER benchmark on FLEURS validation audio (CC-BY-4.0, human recordings).

    pip install onnxruntime soundfile numpy pyarrow requests
    python bench_fleurs.py --lang hi_in --n 100
    python bench_fleurs.py --lang kn_in --n 100 --parquet kn_in.parquet

Downloads the validation parquet on first run (~150 MB hi_in / ~285 MB kn_in)
unless --parquet is given, then transcribes the first N utterances and reports
mean/median WER and CER.
"""
import argparse
import io
import os
import re
import sys
import time
from statistics import median

import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
PARQUET_API = "https://huggingface.co/api/datasets/google/fleurs/parquet/{lang}/validation"

# keep letters, digits and Indic ranges; drop punctuation
PUNCT = re.compile(r"[^\w\s\u0900-\u097F\u0C80-\u0CFF]", re.UNICODE)


def norm(s):
    return " ".join(PUNCT.sub(" ", s.lower()).split())


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fetch_parquet(lang, dest):
    urls = requests.get(PARQUET_API.format(lang=lang), timeout=60).json()
    url = urls[0]
    print(f"downloading {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                fh.write(chunk)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="hi_in", choices=["hi_in", "kn_in"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--model-dir", default=HERE)
    args = ap.parse_args()

    sys.path.insert(0, HERE)
    from test_local import Pipeline  # noqa: E402

    pq_path = args.parquet or os.path.join(HERE, f"{args.lang}.parquet")
    if not os.path.exists(pq_path):
        fetch_parquet(args.lang, pq_path)

    table = pq.read_table(pq_path, columns=["audio", "transcription"])
    print(f"{args.lang}: {table.num_rows} validation utterances")

    pipe = Pipeline(args.model_dir)
    wers, cers, rtfs, samples = [], [], [], []

    for i in range(min(args.n, table.num_rows)):
        row = table.slice(i, 1).to_pylist()[0]
        data, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
        wav = data.mean(axis=1)
        if sr != 16000:
            idx = np.linspace(0, len(wav) - 1, int(len(wav) / sr * 16000))
            wav = np.interp(idx, np.arange(len(wav)), wav).astype(np.float32)

        t0 = time.time()
        r = pipe.transcribe(wav)
        dt = time.time() - t0

        ref, hyp = norm(row["transcription"]), norm(r["text"])
        rw, hw = ref.split(), hyp.split()
        wer = edit_distance(rw, hw) / max(len(rw), 1)
        cer = edit_distance(list(ref.replace(" ", "")), list(hyp.replace(" ", ""))) / \
            max(len(ref.replace(" ", "")), 1)
        wers.append(wer)
        cers.append(cer)
        rtfs.append(dt / max(len(wav) / 16000, 1e-9))
        if len(samples) < 4:
            samples.append((ref, hyp, wer))

    print(f"\n=== {args.lang} — {len(wers)} utterances ===")
    print(f"WER  mean {np.mean(wers)*100:5.1f}%  median {median(wers)*100:5.1f}%")
    print(f"CER  mean {np.mean(cers)*100:5.1f}%  median {median(cers)*100:5.1f}%")
    print(f"RTF  median {median(rtfs):.3f}   perfect {sum(1 for w in wers if w == 0)}/{len(wers)}")
    for ref, hyp, w in samples:
        print(f"\nWER {w*100:.0f}%\n  REF: {ref}\n  HYP: {hyp}")


if __name__ == "__main__":
    main()
