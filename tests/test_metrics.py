import torch

from gptaq_analysis.metrics import compare_tensors


def test_identical_tensors_have_zero_error_and_unit_cosine():
    x = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    result = compare_tensors(x, x.clone())
    assert result["relative_l2"] == 0.0
    assert result["rmse"] == 0.0
    assert result["max_abs_error"] == 0.0
    assert abs(result["cosine_similarity"] - 1.0) < 1e-6


def test_error_metrics_detect_perturbation():
    reference = torch.tensor([1.0, 2.0])
    candidate = torch.tensor([1.0, 3.0])
    result = compare_tensors(reference, candidate)
    assert result["relative_l2"] > 0
    assert result["rmse"] > 0
    assert result["max_abs_error"] == 1.0


def test_shape_mismatch_is_rejected():
    try:
        compare_tensors(torch.zeros(2), torch.zeros(3))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on shape mismatch")
