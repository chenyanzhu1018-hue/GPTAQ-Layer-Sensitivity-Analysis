# Experiment 2 and 3 protocol

The parameter records for these experiments are
[`configs/experiment2_layer_sensitivity.yaml`](../configs/experiment2_layer_sensitivity.yaml)
and [`PTQ_Interlayer_Experiments/configs/experiment2_qwen3_layer_sensitivity.yaml`](../PTQ_Interlayer_Experiments/configs/experiment2_qwen3_layer_sensitivity.yaml)
for experiment 2, and
[`PTQ_Interlayer_Experiments/configs/experiment3_qwen3_compensation_ablation.yaml`](../PTQ_Interlayer_Experiments/configs/experiment3_qwen3_compensation_ablation.yaml)
for experiment 3. Both experiments use the in-repository GPTAQ implementation and
`Qwen/Qwen3-1.7B-Base`; keep model revision, tokenizer, data, and quantizer settings aligned.

The PTQ runner accepts its YAML files directly. The root layer analyzer still takes CLI
arguments rather than loading YAML; keep its command aligned with the experiment 2 analysis
file. Experiment 2's PTQ config exports a Hugging Face-compatible GPTAQ checkpoint for that
analyzer.

## Experiment 2: layer sensitivity / error propagation

- **Reference:** FP16 Qwen3-1.7B-Base checkpoint.
- **Quantized model:** same revision, the in-repository GPTAQ implementation, W4A16 first; W3/W2 later.
- **Fixed inputs:** same tokenized WikiText-2 sequences for both models.
- **Local sensitivity:** feed each reference block input to both corresponding blocks and compare outputs.
- **Cumulative propagation:** compare block outputs from full-model reference and quantized forward passes.
- **Primary outcomes:** per-layer relative L2 and cosine similarity; secondary: RMSE, max error, final PPL.
- **Replicates:** the config evaluates 24 fixed-order samples; treat sample indices 0-7, 8-15,
  and 16-23 as three disjoint subsets and report mean/std for each subset.

After producing the W4 checkpoint, run the paired checkpoint analyzer with the experiment 2
settings (PowerShell):

```powershell
python scripts/compare_checkpoints.py `
  --reference Qwen/Qwen3-1.7B-Base `
  --revision main `
  --quantized PTQ_Interlayer_Experiments/results/experiment2/gptaq_w4a16_r0_checkpoint `
  --dataset wikitext `
  --dataset-config wikitext-2-raw-v1 `
  --split test `
  --text-column text `
  --samples 24 `
  --sequence-length 512 `
  --layer-path model.layers `
  --dtype float16 `
  --device auto `
  --output results/experiment2/layer_metrics
```

## Experiment 3: which blocks benefit from compensation?

- The PTQ runner expands one run with compensation disabled, one run per decoder block, and
  one all-block reference run.
- `--gptaq-compensation-layers` with no indices disables compensation; one index enables it
  only in that decoder block; omitting the option preserves all-block compensation.
- Keep alpha, calibration tokens, quantizer settings, seed and evaluation set controlled.
- Report local block-error reduction, final PPL delta, quantization-time overhead and memory overhead.
- Sweep all block indices after a small pilot; rank by repeated quality gain per added compute.

Run the configured sweep from the PTQ project directory:

```powershell
ptq-exp run --config configs/experiment3_qwen3_compensation_ablation.yaml
```

Do not infer that a block is sensitive from cumulative drift alone. Do not claim a compensation benefit from comparing runs that differ in more than the selected compensation block.
