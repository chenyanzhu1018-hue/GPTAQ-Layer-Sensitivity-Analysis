# GPTAQ Layer Sensitivity Analysis

Layer-wise sensitivity analysis and PTQ experiments for decoder-only Transformer models.
The analysis scripts compare FP and quantized checkpoints; the separate
[`PTQ_Interlayer_Experiments/`](PTQ_Interlayer_Experiments/) project provides the in-repository
GPTAQ implementation used for Qwen3 quantization, PPL evaluation, and per-block compensation.

> **Scope and reproducibility:** the checkpoint analyzer does not quantize weights. Generate the
> Qwen3 checkpoint with the PTQ project, and record its configuration and source revision. The
> analyzer reports what the supplied checkpoints do; it does not identify a model as GPTAQ merely
> because of its path.

## What the measurements mean

For each decoder block and identical token input, the script records:

- **Cumulative drift:** difference between the reference and quantized model's actual hidden states after that block. This includes errors propagated from all earlier blocks.
- **Local block sensitivity:** replay the reference block input through the quantized block and compare its output with the reference block output. This isolates the block's local effect under a shared input.
- Relative L2 error, RMSE, maximum absolute error, and cosine similarity.

## Experiments 2 and 3

Experiment 2 compares local block sensitivity and cumulative drift using
[`configs/experiment2_layer_sensitivity.yaml`](configs/experiment2_layer_sensitivity.yaml).
First generate its Qwen GPTAQ checkpoint with
[`PTQ_Interlayer_Experiments/configs/experiment2_qwen3_layer_sensitivity.yaml`](PTQ_Interlayer_Experiments/configs/experiment2_qwen3_layer_sensitivity.yaml)
and the runner documented in
[`PTQ_Interlayer_Experiments/README.md`](PTQ_Interlayer_Experiments/README.md). Experiment 3's PTQ matrix,
including no-compensation, per-block, and all-block conditions, is in
[`PTQ_Interlayer_Experiments/configs/experiment3_qwen3_compensation_ablation.yaml`](PTQ_Interlayer_Experiments/configs/experiment3_qwen3_compensation_ablation.yaml).
See [`docs/experiment2_3_protocol.md`](docs/experiment2_3_protocol.md) for run instructions.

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

`configs/qwen3_wikitext2.yaml` documents a suggested analysis run. The checkpoint analyzer
accepts checkpoint and dataset arguments directly; it does not quantize weights or calculate
perplexity. Use the PTQ project to generate the Qwen GPTAQ checkpoint and PPL measurements.
The analyzer does not prove that a supplied checkpoint was produced by GPTAQ; record the
quantizer settings and source revision alongside the results.

Outputs are measurements, not causal proof. Large cumulative drift may originate in earlier blocks; use local sensitivity to identify blocks that introduce larger error under reference inputs. Compare several samples and seeds before drawing conclusions.

## License

MIT for this repository's original code. Dependencies and model checkpoints retain their own licenses and terms. Cite GPTAQ and the source implementation used to produce the quantized checkpoint in any publication.
