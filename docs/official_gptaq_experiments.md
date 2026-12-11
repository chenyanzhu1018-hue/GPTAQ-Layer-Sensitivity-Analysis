# GPTAQ experiments: layer sensitivity and compensation ablation

This project now has a reproducible integration recipe for the **official GPTAQ fake-quant implementation**, pinned to upstream commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced` from [Intelligent-Computing-Lab-Panda/GPTAQ](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ). Upstream has no declared root-level license in the inspected revision. We therefore do **not** vendor its code: setup scripts clone the upstream repository at the pin. Check upstream licensing before redistributing any of its source or derivative patches.

## Important architecture limitation

The upstream `fake_quant` implementation explicitly targets LLaMA-family language models (the quantization code accesses `model.model.layers` and asserts a LLaMA model for GPTAQ). It does not list Qwen3 as supported. These recipes therefore target a supported LLaMA checkpoint. To continue with Qwen3, use a separately validated Qwen3-compatible GPTAQ implementation or port and validate the official algorithm; do not assume the upstream scripts work unchanged.

The prior generic checkpoint analyzer is not the quantizer and does not create GPTAQ weights. This integration invokes the official implementation itself and adds a small local patch to enable layer-wise compensation ablation.

## 1. Clone official source at the recorded revision

Linux/Kaggle:

```bash
bash scripts/setup_official_gptaq.sh
cd third_party/GPTAQ/fake_quant
```

Windows PowerShell:

```powershell
.\scripts\setup_official_gptaq.ps1
cd third_party\GPTAQ\fake_quant
```

Create a separate environment for upstream GPTAQ. Its pinned requirements are old (Python 3.9, PyTorch 2.2.1, Transformers 4.38.0); do not blindly mix them with this project's modern analysis environment. Install CUDA-compatible PyTorch first, then upstream requirements as documented by GPTAQ. The official README recommends a separate environment.

Apply the local patch from the project root:

```bash
git -C third_party/GPTAQ apply ../../patches/gptaq_layerwise_compensation.patch
```

If Git reports the patch path is wrong, run `git -C third_party/GPTAQ apply` with the absolute path to this repository's `patches/gptaq_layerwise_compensation.patch`.

## Experiment 2 — layer sensitivity and error propagation

Use a supported LLaMA model and fixed calibration/evaluation token batches. Keep model revision, tokenizer, samples, sequence length, seed, weight bits, group size, damping, and alpha fixed. Upstream's `--capture_layer_io --layer_idx N` captures selected projection inputs/outputs for one decoder block during evaluation. Sweep every block index in separate runs; preserve each run's output directory and logs. Compare FP16 with GPTAQ on identical token IDs.

Record per block and sample at least:

- local linear/projection input and output relative L2 error and cosine similarity;
- decoder-block output error under the full end-to-end pass (cumulative drift);
- layer index, projection name, model revision, seed, bit width, group size, calibration sample count, alpha, and checkpoint hash.

Interpret cumulative drift separately from local sensitivity: cumulative drift includes upstream errors, while local sensitivity requires replaying the same reference input through the FP and GPTAQ versions of that block. The upstream capture flag alone stores selected layer I/O; it does not calculate the FP-vs-GPTAQ comparison, so pair the saved `.pt` captures by sample and compute the metrics with this project's analyzer. Check the upstream capture schema in `third_party/GPTAQ/fake_quant/model_utils.py` before writing a loader; it is model-type dependent.

## Experiment 3 — per-block compensation benefit

The patch adds `--compensation_layers` and `--gptaq_alpha` to official GPTAQ. For a chosen block `N`, run matched quantizations:

1. **No-compensation baseline:** `--compensation_layers` with no following indices (the parsed value is an empty list, so alpha is zero in every block).
2. **Single-block compensation:** `--compensation_layers N --gptaq_alpha 0.25`.
3. **All-block reference:** omit `--compensation_layers` to preserve upstream behavior (compensation in all blocks).

Use the upstream `--save_qmodel_path` and `--load_qmodel_path` options so each quantized state can be evaluated and captured consistently. Preserve exact same calibration tokens, seed, quantizer parameters, and evaluation tokens. Sweep N over all decoder blocks (or first do a small pilot subset). Compute per-block and final PPL changes, local output-error reduction, extra quantization time, and peak memory. A block is a candidate worth compensating only if the matched ablation repeatedly improves the chosen quality metric enough to justify its added cost. Include alpha=0 and alpha=0.25 as controlled conditions.

The patch defines `compensation_layers=None` as upstream behavior (all blocks); an empty list disables compensation everywhere; a list enables it only for selected decoder block indices. It changes no default behavior when the option is omitted.

## Claims and validation

This is an experimental ablation, not an official upstream feature. Validate the patch first on a tiny supported model/config, check that omitting the new flags reproduces upstream behavior, check alpha=0 has no compensation term, and compare selected-layer results against the unpatched baseline. Record the upstream pin and whether the local patch was applied. Do not compare runs with different calibration/evaluation data as if the compensation layer were the only changed variable.
