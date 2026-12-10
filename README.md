# GPTAQ Layer Sensitivity Analysis

Independent tooling for measuring layer-wise quantization sensitivity and error propagation in decoder-only Transformer models. The first implementation provides paired FP reference / quantized-checkpoint capture, local block sensitivity, cumulative hidden-state drift metrics, CSV export, and plots.

> **Scope and reproducibility:** this repository does not yet implement the GPTAQ quantization algorithm. Pass it a GPTAQ-quantized Hugging Face-compatible checkpoint produced by a separately validated GPTAQ implementation. The analysis reports what the supplied checkpoints do; it does not label a model GPTAQ merely because of its path. GPTAQ algorithm implementation and validation against the paper/reference implementation are a separate required step before claiming an end-to-end independent reimplementation.

## What the measurements mean

For each decoder block and identical token input, the script records:

- **Cumulative drift:** difference between the reference and quantized model's actual hidden states after that block. This includes errors propagated from all earlier blocks.
- **Local block sensitivity:** replay the reference block input through the quantized block and compare its output with the reference block output. This isolates the block's local effect under a shared input.
- Relative L2 error, RMSE, maximum absolute error, and cosine similarity.

Local sensitivity requires compatible reference and quantized block interfaces. The initial runner targets Hugging Face decoder models exposing `model.layers` (Qwen/Llama-style) and uses eager, single-process model loading. Validate model-specific behavior before a large run.

## Setup

Python 3.10+ is recommended. Install PyTorch using the command appropriate for your OS/CUDA from https://pytorch.org/get-started/locally/ then:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run

Example using the same tokenizer/model family for both checkpoints:

```bash
python scripts/compare_checkpoints.py \
  --reference Qwen/Qwen3-1.7B-Base \
  --quantized /path/to/gptaq-w4-checkpoint \
  --dataset wikitext \
  --split test \
  --text-column text \
  --samples 8 \
  --sequence-length 512 \
  --output results/qwen3_gptaq_w4
```

For gated or local models, authenticate with Hugging Face or supply local paths. Start with one or two short sequences and a small model to verify memory use and block compatibility. The model weights are not copied into this repository.

The command writes `layer_metrics.csv` and `layer_error.png` beneath the output directory. CSV rows are per sample and layer; aggregate across samples and report mean and standard deviation in downstream analysis. Use the same tokenizer, token IDs, sequence length, and evaluation split for both models. Record the quantizer's bit width, group size, calibration set/seed, GPTAQ alpha and source commit alongside the output when preparing a thesis.

## Configuration and limitations

`configs/qwen3_wikitext2.yaml` documents a suggested experiment. The CLI currently accepts checkpoint and dataset arguments directly. This initial tool does not quantize weights, calculate perplexity, perform repeated quantizer calibration, or prove that a supplied checkpoint was produced by GPTAQ. It deliberately keeps those claims separate from layer-wise measurement.

Outputs are measurements, not causal proof. Large cumulative drift may originate in earlier blocks; use local sensitivity to identify blocks that introduce larger error under reference inputs. Compare several samples and seeds before drawing conclusions.

## License

MIT for this repository's original code. Dependencies and model checkpoints retain their own licenses and terms. Cite GPTAQ and the source implementation used to produce the quantized checkpoint in any publication.
