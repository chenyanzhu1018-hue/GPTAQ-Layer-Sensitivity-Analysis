import torch

from brevitas.proxy.parameter_quant import BiasQuantProxyFromInjectorBase
from brevitas.proxy.parameter_quant import WeightQuantProxyFromInjectorBase

from ptq_interlayer.algorithms.quant_state import DisableEnableQuantization


class QuantProxyStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.disable_quant = False


class WeightProxyStub(QuantProxyStub):
    pass


class BiasProxyStub(QuantProxyStub):
    pass


class ModelStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight_quant = WeightProxyStub()
        self.bias_quant = BiasProxyStub()
        self.activation_quant = QuantProxyStub()


def test_disable_enable_param_quantization_toggles_weight_and_bias_proxies(monkeypatch):
    model = ModelStub()
    monkeypatch.setattr(
        'ptq_interlayer.algorithms.quant_state._PARAM_PROXIES',
        (WeightProxyStub, BiasProxyStub))

    DisableEnableQuantization.disable_param_quantization(model, is_training=False)
    assert model.weight_quant.disable_quant
    assert model.bias_quant.disable_quant
    assert not model.activation_quant.disable_quant
    assert not model.weight_quant.training

    DisableEnableQuantization.enable_param_quantization(model, is_training=True)
    assert not model.weight_quant.disable_quant
    assert not model.bias_quant.disable_quant
    assert not model.activation_quant.disable_quant
    assert model.weight_quant.training


def test_param_proxy_types_are_brevitas_weight_and_bias_proxies():
    from ptq_interlayer.algorithms import quant_state

    assert WeightQuantProxyFromInjectorBase in quant_state._PARAM_PROXIES
    assert BiasQuantProxyFromInjectorBase in quant_state._PARAM_PROXIES
