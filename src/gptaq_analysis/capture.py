from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def decoder_layers(model: torch.nn.Module, path: str = "model.layers") -> list[torch.nn.Module]:
    """Resolve a dotted module path and return its decoder block sequence."""
    value: Any = model
    for part in path.split("."):
        if not hasattr(value, part):
            raise AttributeError(f"Model {type(model).__name__} has no module path {path!r} (failed at {part!r})")
        value = getattr(value, part)
    if not isinstance(value, (torch.nn.ModuleList, list, tuple)):
        raise TypeError(f"{path!r} must resolve to a ModuleList/list/tuple, got {type(value).__name__}")
    return list(value)


def hidden_from_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Cannot extract hidden states from block output of type {type(output).__name__}")


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, Mapping):
        return type(value)((key, _to_cpu(item)) for key, item in value.items())
    return value


def _execution_device(module: torch.nn.Module) -> torch.device:
    hook = getattr(module, "_hf_hook", None)
    if hook is not None and getattr(hook, "execution_device", None) is not None:
        return torch.device(hook.execution_device)
    return next(module.parameters(), torch.empty(0)).device


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, Mapping):
        return type(value)((key, _to_device(item, device)) for key, item in value.items())
    return value


@torch.inference_mode()
def capture_layers(model: torch.nn.Module, inputs: dict[str, torch.Tensor], layer_path: str = "model.layers") -> tuple[list[torch.Tensor], list[torch.Tensor], list[tuple[tuple[Any, ...], dict[str, Any]]]]:
    """Run one sample and capture block inputs, outputs, and replayable inputs on CPU."""
    layers = decoder_layers(model, layer_path)
    captured_inputs: list[torch.Tensor | None] = [None] * len(layers)
    captured_outputs: list[torch.Tensor | None] = [None] * len(layers)
    replay_args: list[tuple[tuple[Any, ...], dict[str, Any]] | None] = [None] * len(layers)
    handles = []

    for index, layer in enumerate(layers):
        def pre_hook(_module, args, kwargs, i=index):
            if not args or not isinstance(args[0], torch.Tensor):
                raise TypeError(f"Layer {i} must receive hidden states as its first positional argument")
            captured_inputs[i] = _to_cpu(args[0])
            replay_args[i] = (_to_cpu(args), _to_cpu(kwargs))

        def post_hook(_module, _args, _kwargs, output, i=index):
            captured_outputs[i] = _to_cpu(hidden_from_output(output))

        handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(layer.register_forward_hook(post_hook, with_kwargs=True))

    try:
        model.eval()
        model(**inputs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    if any(value is None for value in captured_inputs + captured_outputs + replay_args):
        raise RuntimeError("Not all decoder layers ran; check model architecture and layer_path")
    return captured_inputs, captured_outputs, replay_args  # type: ignore[return-value]


@torch.inference_mode()
def replay_quantized_layer(layer: torch.nn.Module, reference_args: tuple[Any, ...], reference_kwargs: dict[str, Any]) -> torch.Tensor:
    """Replay a quantized block on the reference block input for local sensitivity."""
    device = _execution_device(layer)
    args = _to_device(reference_args, device)
    kwargs = _to_device(reference_kwargs, device)
    return _to_cpu(hidden_from_output(layer(*args, **kwargs)))
