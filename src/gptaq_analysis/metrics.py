from __future__ import annotations

import torch


def compare_tensors(reference: torch.Tensor, candidate: torch.Tensor, eps: float = 1e-12) -> dict[str, float]:
    """Compute stable scalar error metrics after converting values to float32."""
    ref = reference.detach().to(dtype=torch.float32)
    cand = candidate.detach().to(device=ref.device, dtype=torch.float32)
    if ref.shape != cand.shape:
        raise ValueError(f"Tensor shapes differ: reference={tuple(ref.shape)}, candidate={tuple(cand.shape)}")
    delta = cand - ref
    ref_flat = ref.reshape(-1)
    delta_flat = delta.reshape(-1)
    ref_norm = torch.linalg.vector_norm(ref_flat)
    delta_norm = torch.linalg.vector_norm(delta_flat)
    denom = torch.linalg.vector_norm(cand.reshape(-1)) * ref_norm
    cosine = torch.dot(cand.reshape(-1), ref_flat) / denom.clamp_min(eps)
    return {
        "relative_l2": (delta_norm / ref_norm.clamp_min(eps)).item(),
        "rmse": torch.mean(delta_flat.square()).sqrt().item(),
        "max_abs_error": delta_flat.abs().max().item() if delta_flat.numel() else 0.0,
        "cosine_similarity": cosine.clamp(-1.0, 1.0).item(),
    }
