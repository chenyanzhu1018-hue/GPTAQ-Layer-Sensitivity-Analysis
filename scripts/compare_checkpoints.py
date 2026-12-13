from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from gptaq_analysis.capture import capture_layers, decoder_layers, replay_quantized_layer
from gptaq_analysis.metrics import compare_tensors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare layer-wise hidden-state errors between reference and quantized checkpoints.")
    parser.add_argument("--reference", required=True, help="FP reference model ID or local checkpoint")
    parser.add_argument("--quantized", required=True, help="GPTAQ-quantized model ID or local checkpoint")
    parser.add_argument("--revision", default=None, help="Model revision used for reference and tokenizer")
    parser.add_argument("--dataset", default="wikitext", help="Hugging Face dataset name")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--layer-path", default="model.layers", help="Dotted path to decoder blocks")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a device_map value")
    parser.add_argument("--output", type=Path, default=Path("results/run"))
    return parser.parse_args()


def load_model(model_id: str, dtype: torch.dtype, device: str, revision: str | None = None):
    kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
    if revision is not None:
        kwargs["revision"] = revision
    if device == "auto":
        kwargs["device_map"] = "auto"
    elif device != "cpu":
        kwargs["device_map"] = device
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model.eval()


def token_batches(tokenizer, dataset_name: str, dataset_config: str, split: str, text_column: str, samples: int, sequence_length: int):
    dataset = load_dataset(dataset_name, dataset_config, split=split, streaming=True)
    emitted = 0
    for row in dataset:
        text = row.get(text_column, "")
        if not isinstance(text, str) or not text.strip():
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=sequence_length)["input_ids"]
        if ids.shape[1] < 2:
            continue
        yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        emitted += 1
        if emitted >= samples:
            break
    if emitted == 0:
        raise RuntimeError(f"No usable text samples found in {dataset_name}/{dataset_config}:{split}")


def main() -> None:
    args = parse_args()
    if args.samples < 1 or args.sequence_length < 2:
        raise ValueError("--samples must be positive and --sequence-length at least 2")
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        args.reference, use_fast=True, revision=args.revision)
    reference = load_model(args.reference, dtype, args.device, args.revision)
    quantized = load_model(args.quantized, dtype, args.device, args.revision)
    ref_layers = decoder_layers(reference, args.layer_path)
    quant_layers = decoder_layers(quantized, args.layer_path)
    if len(ref_layers) != len(quant_layers):
        raise ValueError(f"Layer count mismatch: reference={len(ref_layers)}, quantized={len(quant_layers)}")

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "layer_metrics.csv"
    fieldnames = ["sample", "layer", "cumulative_relative_l2", "cumulative_rmse", "cumulative_max_abs_error", "cumulative_cosine_similarity", "local_relative_l2", "local_rmse", "local_max_abs_error", "local_cosine_similarity"]
    rows = []
    for sample_index, inputs in enumerate(token_batches(tokenizer, args.dataset, args.dataset_config, args.split, args.text_column, args.samples, args.sequence_length)):
        ref_inputs, ref_outputs, replay_inputs = capture_layers(reference, inputs, args.layer_path)
        _, quant_outputs, _ = capture_layers(quantized, inputs, args.layer_path)
        for layer_index, (ref_in, ref_out, quant_out, replay) in enumerate(zip(ref_inputs, ref_outputs, quant_outputs, replay_inputs)):
            local_output = replay_quantized_layer(quant_layers[layer_index], *replay)
            row = {"sample": sample_index, "layer": layer_index}
            row.update({f"cumulative_{k}": v for k, v in compare_tensors(ref_out, quant_out).items()})
            row.update({f"local_{k}": v for k, v in compare_tensors(ref_out, local_output).items()})
            rows.append(row)
        print(f"Processed sample {sample_index + 1}/{args.samples}")

    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} layer/sample measurements to {csv_path}")
    print("Reminder: record quantization method, bit width, group size, calibration data/seed, and checkpoint revision separately for reproducibility.")


if __name__ == "__main__":
    main()
