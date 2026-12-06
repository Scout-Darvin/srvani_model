# Attribution

This model bundle is a quantized derivative of **SraVaani 1.0**.

- **Model:** SraVaani 1.0 (~430M parameter FastConformer with hybrid TDT–CTC decoder,
  65 Indian languages and dialects)
- **Authors:** ARTPARK and SPIRE Lab, Indian Institute of Science, Bangalore
- **Source:** https://huggingface.co/ARTPARK-IISc/SraVaani-1.0
- **License:** MIT — see `LICENSE`
- **Paper:** arXiv:2608.08235

## What was done here

| File | Origin |
|---|---|
| `encoder-model.int8.onnx` | INT8 dynamic quantization (per-channel, MatMul/Gemm only) of the FP32 ONNX export of the official checkpoint |
| `decoder_joint-model.int8.onnx` | INT8 dynamic quantization of the same export, with the I/O and LSTM state layout adapted to Scout's engine |
| `nemo128.onnx` | Rebuilt from the model's published `preproc.pt` (window, 128×257 filterbank, pre-emphasis 0.97, 512-point FFT, per-feature normalisation) |
| `vocab.txt` | Exported from the model's unchanged `tokenizer.model` (5,000 SentencePiece pieces + `<blk>` at index 5000) |

The FP32 ONNX intermediate came from the community conversion
[`killbanhar/sravaani-onnx`](https://huggingface.co/killbanhar/sravaani-onnx) (MIT),
which is itself a conversion of the official checkpoint. All credit for the model,
training data, and architecture belongs to the original authors.

Redistributed under the MIT License, which requires that this notice and the
license text accompany any distribution, including inside a product installer.

## Citation

```bibtex
@misc{sravaani2026,
  title  = {SraVaani: Open Speech Recognition for 65 Indian Languages},
  author = {{ARTPARK-IISc} and {SPIRE Lab, IISc}},
  year   = {2026},
  note   = {arXiv:2608.08235}
}
```
