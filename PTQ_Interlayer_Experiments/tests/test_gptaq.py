import pytest

from ptq_interlayer.algorithms.gptaq import layer_compensation_alpha


def test_compensation_alpha_defaults_to_all_blocks():
    assert layer_compensation_alpha(
        'model.layers.3.self_attn.q_proj',
        'model.layers',
        None,
        0.25) == 0.25


def test_compensation_alpha_can_be_disabled_or_selected_per_block():
    layer_name = 'model.layers.3.self_attn.q_proj'
    assert layer_compensation_alpha(layer_name, 'model.layers', (), 0.25) == 0.0
    assert layer_compensation_alpha(
        layer_name, 'model.layers', (3,), 0.25) == 0.25
    assert layer_compensation_alpha(
        layer_name, 'model.layers', (2,), 0.25) == 0.0
    assert layer_compensation_alpha(
        'self_attn.q_proj', 'model.layers', (3,), 0.25, block_index=3) == 0.25


def test_compensation_alpha_rejects_names_outside_decoder_path():
    with pytest.raises(ValueError, match='not under decoder path'):
        layer_compensation_alpha(
            'transformer.h.3.attn.q_proj',
            'model.layers',
            (3,),
            0.25)
