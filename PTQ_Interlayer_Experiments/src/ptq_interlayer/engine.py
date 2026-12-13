"""Self-contained W-only LLM PTQ backend for the graduation experiments."""

import argparse
import inspect
import time
import warnings
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from safetensors.torch import save_file

from brevitas.export.inference.manager import quant_inference_mode
from brevitas.graph.utils import remove_weight_orig
from brevitas_examples.common.accelerate_utils.accelerate import offload_model
from brevitas_examples.common.accelerate_utils.accelerate import remove_hooks
from brevitas_examples.common.generative import quantize as brevitas_quantize
from brevitas.quant_tensor import _unpack_quant_tensor
from brevitas.utils.python_utils import recurse_getattr

from ptq_interlayer.algorithms.apply import apply_gptaq
from ptq_interlayer.algorithms.apply import apply_gptq
from ptq_interlayer.algorithms.apply import apply_qronos
from ptq_interlayer.data import load_wikitext2
from ptq_interlayer.evaluate import perplexity
from ptq_interlayer.measurement import summarize_profile
from ptq_interlayer.measurement import synchronize_cuda
from ptq_interlayer.measurement import write_json


_QUANTIZER_RETURN_ORDER = (
    'linear_input_quant',
    'weight_quant',
    'input_quant',
    'q_scaled_quant',
    'k_transposed_quant',
    'v_quant',
    'attn_output_weights_quant',
)


def call_with_supported_kwargs(function, **kwargs):
    """Call a version-varying Brevitas helper with supported keyword arguments."""
    signature = inspect.signature(function)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
           for parameter in signature.parameters.values()):
        return function(**kwargs)
    supported = {name: value for name, value in kwargs.items()
                 if name in signature.parameters}
    ignored = sorted(set(kwargs) - set(supported))
    if ignored:
        warnings.warn(
            f'{function.__name__} from the installed Brevitas version does not support '
            f'these optional arguments; ignoring them: {", ".join(ignored)}')
    return function(**supported)


def call_quantize_model_compat(**kwargs):
    """Adapt Brevitas versions whose quantizer factory returns a mapping.

    Brevitas 0.13.4's quantize_model unpacks the result of generate_quantizers
    positionally, while generate_quantizers returns a dict. Iterating that dict
    yields its string keys, which are then mistakenly passed as quantizer
    objects to QuantLinear. Convert the mapping to the documented layer-map
    order for the duration of this call. Also route scaling_min_val to the
    factory, where it is supported, rather than to quantize_model.
    """
    scaling_min_val = kwargs.pop('scaling_min_val', None)
    quantize_fn = brevitas_quantize.quantize_model
    original_generate_quantizers = brevitas_quantize.generate_quantizers
    factory_signature = inspect.signature(original_generate_quantizers)
    supports_scaling_min_val = (
        'scaling_min_val' in factory_signature.parameters
        or any(parameter.kind == inspect.Parameter.VAR_KEYWORD
               for parameter in factory_signature.parameters.values()))

    if scaling_min_val is not None and not supports_scaling_min_val:
        warnings.warn(
            'generate_quantizers from the installed Brevitas version does not support '
            'scaling_min_val; ignoring this optional argument.')

    def compatible_generate_quantizers(*args, **factory_kwargs):
        if scaling_min_val is not None and supports_scaling_min_val:
            factory_kwargs.setdefault('scaling_min_val', scaling_min_val)
        result = original_generate_quantizers(*args, **factory_kwargs)
        if isinstance(result, dict):
            missing = [key for key in _QUANTIZER_RETURN_ORDER if key not in result]
            if missing:
                raise RuntimeError(
                    'Unsupported Brevitas quantizer mapping; missing keys: '
                    + ', '.join(missing))
            return tuple(result[key] for key in _QUANTIZER_RETURN_ORDER)
        return result

    brevitas_quantize.generate_quantizers = compatible_generate_quantizers
    try:
        return call_with_supported_kwargs(quantize_fn, **kwargs)
    finally:
        brevitas_quantize.generate_quantizers = original_generate_quantizers


def create_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision')
    parser.add_argument('--dtype', choices=['float16', 'bfloat16', 'float32'], default='float16')
    parser.add_argument('--dataset', choices=['wikitext2'], default='wikitext2')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--eval-split', choices=['validation', 'test'], default='test')
    parser.add_argument('--ppl-mode', choices=['standard'], default='standard')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--nsamples', type=int, default=32)
    parser.add_argument('--seqlen', type=int, default=512)
    parser.add_argument('--weight-bit-width', type=int, choices=[2, 3, 4], default=4)
    parser.add_argument('--weight-group-size', type=int, default=128)
    parser.add_argument('--weight-quant-granularity', choices=['per_group'], default='per_group')
    parser.add_argument('--weight-quant-type', choices=['sym', 'asym'], default='sym')
    parser.add_argument('--gpxq-block-name', default='model.layers')
    parser.add_argument('--gpxq-act-order', action='store_true')
    parser.add_argument('--gpxq-percdamp', type=float, default=.01)
    parser.add_argument('--gptaq-alpha', type=float, default=.25)
    parser.add_argument('--gptaq-compensation-layers', type=int, nargs='*', default=None)
    parser.add_argument('--save-quantized-model', type=Path, default=None)
    parser.add_argument('--gpxq-profile', action='store_true')
    parser.add_argument('--metrics-output', required=True)
    parser.add_argument('--skip-float-eval', action='store_true')
    parser.add_argument('--no-quantize', action='store_true')
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument('--gptq', action='store_true')
    methods.add_argument('--gptaq', action='store_true')
    methods.add_argument('--qronos', action='store_true')
    return parser


def build_quantized_model(model, args, dtype):
    model = call_quantize_model_compat(
        model=model,
        dtype=dtype,
        weight_bit_width=args.weight_bit_width,
        weight_param_method='stats',
        weight_scale_precision='float_scale',
        weight_quant_type=args.weight_quant_type,
        weight_quant_granularity=args.weight_quant_granularity,
        weight_group_size=args.weight_group_size,
        quantize_weight_zero_point=False,
        weight_quant_format='int',
        name_blacklist=['lm_head', 'embed_out'],
        input_bit_width=None,
        input_quant_format='int',
        input_scale_precision='float_scale',
        input_scale_type='static',
        input_param_method='stats',
        input_quant_type='asym',
        input_quant_granularity='per_tensor',
        input_group_size=64,
        quantize_input_zero_point=False,
        quantize_embedding=False,
        weight_kwargs={'beta': 1.0},
        device=next(model.parameters()).device,
        scaling_min_val=1e-4)
    model.tie_weights()
    return model.eval()


def save_quantized_checkpoint(model, tokenizer, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    modules = dict(model.named_modules())
    weights = {}
    for key, value in model.state_dict().items():
        if not isinstance(value, torch.Tensor) or 'quant' in key or key.endswith('.weight_orig'):
            continue
        if key.endswith('.weight'):
            module = modules.get(key[:-len('.weight')])
            quant_weight = getattr(module, 'quant_weight', None)
            if callable(quant_weight):
                value = _unpack_quant_tensor(quant_weight())
        weights[key] = value.detach().to('cpu').contiguous().clone()
    if not weights:
        raise RuntimeError('No model weights were available to export.')

    model.config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    if getattr(model, 'generation_config', None) is not None:
        model.generation_config.save_pretrained(output_dir)
    save_file(weights, str(output_dir / 'model.safetensors'))


def run(args):
    if args.gptaq_compensation_layers is not None and (not args.gptaq or args.no_quantize):
        raise ValueError('--gptaq-compensation-layers requires quantized GPTAQ mode.')
    if args.save_quantized_model is not None and (not args.gptaq or args.no_quantize):
        raise ValueError('--save-quantized-model currently requires quantized GPTAQ mode.')
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, revision=args.revision).eval()
    if args.gptaq_compensation_layers is not None:
        decoder_blocks = recurse_getattr(model, args.gpxq_block_name)
        invalid_layers = sorted(
            set(args.gptaq_compensation_layers) - set(range(len(decoder_blocks))))
        if invalid_layers:
            raise ValueError(
                f'Compensation layer indices out of range for '
                f'{args.gpxq_block_name} ({len(decoder_blocks)} blocks): {invalid_layers}')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    calibration = load_wikitext2(
        tokenizer, 'train', args.nsamples, args.seqlen, args.seed)
    evaluation = load_wikitext2(
        tokenizer, args.eval_split, args.nsamples, args.seqlen, args.seed)

    float_ppl = None
    if args.eval and not args.skip_float_eval:
        model = offload_model(model)
        float_ppl = perplexity(model, evaluation)
        remove_hooks(model)

    if args.no_quantize:
        results = {'float_ppl_test': float_ppl, 'quant_ppl_test': None}
        write_json(args.metrics_output, vars(args), results)
        return results

    synchronize_cuda()
    baseline = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    setup_start = time.perf_counter()
    model = build_quantized_model(model, args, dtype)
    model = offload_model(model)
    with torch.no_grad():
        model(**calibration[0])
    synchronize_cuda()
    setup_time = time.perf_counter() - setup_start

    raw_profile = None
    algorithm_time = 0.0
    algorithm = None
    if args.gptq:
        algorithm = apply_gptq
    elif args.gptaq:
        algorithm = apply_gptaq
    elif args.qronos:
        algorithm = apply_qronos
    if algorithm is not None:
        kwargs = dict(
            act_order=args.gpxq_act_order,
            block_name=args.gpxq_block_name,
            profile_enabled=args.gpxq_profile,
            percdamp=args.gpxq_percdamp)
        if args.gptaq:
            kwargs.update(
                alpha=args.gptaq_alpha,
                compensation_layers=args.gptaq_compensation_layers,
                compensation_block_name=args.gpxq_block_name)
        start = time.perf_counter()
        raw_profile = algorithm(model, calibration, **kwargs)
        synchronize_cuda()
        algorithm_time = time.perf_counter() - start

    peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    if args.save_quantized_model is not None:
        save_quantized_checkpoint(model, tokenizer, args.save_quantized_model)
    remove_weight_orig(model)
    quant_ppl = None
    if args.eval:
        with quant_inference_mode(model):
            model(**calibration[0])
            quant_ppl = perplexity(model, evaluation)
    profile = summarize_profile(raw_profile, algorithm_time) if args.gpxq_profile else None
    results = {
        'float_ppl_test': float_ppl,
        'quant_ppl_test': quant_ppl,
        'quantization_setup_time': setup_time,
        'gpxq_time': algorithm_time or None,
        'quantization_total_time': setup_time + algorithm_time,
        'quantization_peak_memory_bytes': peak,
        'quantization_peak_memory_delta_bytes': None if peak is None else max(0, peak - baseline),
        'gpxq_profile': profile,
    }
    write_json(args.metrics_output, vars(args), results)
    return results


def main(argv=None):
    args = create_parser().parse_args(argv)
    results = run(args)
    print(results)


if __name__ == '__main__':
    main()
