import pytest

from ptq_interlayer import engine


def test_quantize_model_compat_unpacks_mapping_and_routes_scaling_min_val(monkeypatch):
    keys = engine._QUANTIZER_RETURN_ORDER
    quantizers = {key: object() for key in keys}
    observed_factory_kwargs = {}

    def fake_factory(**kwargs):
        observed_factory_kwargs.update(kwargs)
        return quantizers

    def fake_quantize_model(marker=None):
        return engine.brevitas_quantize.generate_quantizers(marker='called')

    monkeypatch.setattr(engine.brevitas_quantize, 'generate_quantizers', fake_factory)
    monkeypatch.setattr(engine.brevitas_quantize, 'quantize_model', fake_quantize_model)

    result = engine.call_quantize_model_compat(scaling_min_val=1e-4)

    assert result == tuple(quantizers[key] for key in keys)
    assert observed_factory_kwargs['scaling_min_val'] == 1e-4
    assert observed_factory_kwargs['marker'] == 'called'
    # The compatibility wrapper must be removed after the call.
    assert engine.brevitas_quantize.generate_quantizers is fake_factory


def test_quantize_model_compat_restores_factory_when_quantize_raises(monkeypatch):
    keys = engine._QUANTIZER_RETURN_ORDER
    quantizers = {key: object() for key in keys}

    def fake_factory(**kwargs):
        return quantizers

    def failing_quantize_model():
        engine.brevitas_quantize.generate_quantizers()
        raise ValueError('expected test failure')

    monkeypatch.setattr(engine.brevitas_quantize, 'generate_quantizers', fake_factory)
    monkeypatch.setattr(engine.brevitas_quantize, 'quantize_model', failing_quantize_model)

    with pytest.raises(ValueError, match='expected test failure'):
        engine.call_quantize_model_compat()

    # The compatibility wrapper must be restored even when quantize_model raises.
    assert engine.brevitas_quantize.generate_quantizers is fake_factory
