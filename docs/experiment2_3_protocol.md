# Experiment 2 and 3 protocol

## Experiment 2: layer sensitivity / error propagation

- **Reference:** supported FP16 LLaMA checkpoint.
- **Quantized model:** same revision, official GPTAQ, W4A16 first; W3/W2 later.
- **Fixed inputs:** same tokenized WikiText-2 sequences for both models.
- **Local sensitivity:** feed each reference block input to both corresponding blocks and compare outputs.
- **Cumulative propagation:** compare block outputs from full-model reference and quantized forward passes.
- **Primary outcomes:** per-layer relative L2 and cosine similarity; secondary: RMSE, max error, final PPL.
- **Replicates:** at least three fixed data seeds or disjoint sample subsets; report mean/std.

## Experiment 3: which blocks benefit from compensation?

- Quantize with compensation disabled everywhere (`--compensation_layers` with no indices).
- Quantize with compensation enabled in one block N (`--compensation_layers N`).
- Optionally compare with upstream default (all blocks compensated).
- Keep alpha, calibration tokens, quantizer settings, seed and evaluation set controlled.
- Report local block-error reduction, final PPL delta, quantization-time overhead and memory overhead.
- Sweep all block indices after a small pilot; rank by repeated quality gain per added compute.

Do not infer that a block is sensitive from cumulative drift alone. Do not claim a compensation benefit from comparing runs that differ in more than the selected compensation block.
