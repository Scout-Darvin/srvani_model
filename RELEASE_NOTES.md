SraVaani 1.0 (65 Indian languages, MIT) — INT8 ONNX bundle for Scout.

Download all four assets into one folder. The app expects these exact filenames;
do not rename them.

  encoder-model.int8.onnx          638,901,901 bytes
  decoder_joint-model.int8.onnx     20,461,221 bytes
  nemo128.onnx                       2,240,814 bytes
  vocab.txt                             68,907 bytes
  ------------------------------------------------------------------
  total                            661,672,843 bytes (~631 MiB)

SHA-256 (also in manifest.json in the repository)

  bef8cd29f9d68d13c65883aa714e883d05f438eb82e2bfc78cd11230567b4561  encoder-model.int8.onnx
  0c59d1badf4ca6f06c1a29f1867e636081b8fef2c46612ddf8ebb9398f79d648  decoder_joint-model.int8.onnx
  085a685ee4fada6c04dd594584cdecd19a150714b37e490e1c06d648c411d99f  nemo128.onnx
  4febd6ca726ff72bcf14773b25664f424c0ff41e4f60c5537688aaa2e6b40b4f  vocab.txt

Verify before use:

  sha256sum -c <<'EOF'
  bef8cd29f9d68d13c65883aa714e883d05f438eb82e2bfc78cd11230567b4561  encoder-model.int8.onnx
  0c59d1badf4ca6f06c1a29f1867e636081b8fef2c46612ddf8ebb9398f79d648  decoder_joint-model.int8.onnx
  085a685ee4fada6c04dd594584cdecd19a150714b37e490e1c06d648c411d99f  nemo128.onnx
  4febd6ca726ff72bcf14773b25664f424c0ff41e4f60c5537688aaa2e6b40b4f  vocab.txt
  EOF

Validation — FLEURS human recordings, greedy TDT decode, no language model

  Hindi    median WER 11.3%   (published model card, FLEURS: 10.9%)
  Kannada  median WER 16.0%   (published model card, FLEURS: 21.4%)
  CER      median  3.2% / 3.3%
  Speed    RTF ~0.05 on 4 CPU threads (about 20x real time)

Code-mixed Kanglish/Hinglish and far-field meeting audio are NOT yet validated.
See BENCHMARK.md for the full error analysis and caveats.

Weights are distributed here as Release assets rather than in git because
GitHub rejects any file over 100 MiB per push.

License: MIT. Model by ARTPARK-IISc and SPIRE Lab, IISc (arXiv:2608.08235).
See LICENSE and ATTRIBUTION.md in the repository.
