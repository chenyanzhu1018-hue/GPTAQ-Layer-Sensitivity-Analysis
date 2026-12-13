from pathlib import Path

import torch
from safetensors.torch import load_file

from ptq_interlayer.engine import save_quantized_checkpoint


class Saveable:
    def save_pretrained(self, output_dir):
        Path(output_dir, 'marker').write_text('saved', encoding='utf-8')


class QuantizedLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[0.2, 0.8]]))

    def quant_weight(self):
        return self.weight.round()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = QuantizedLinear()
        self.config = Saveable()
        self.generation_config = None


def test_export_writes_effective_quantized_weights(tmp_path):
    output_dir = tmp_path / 'checkpoint'

    save_quantized_checkpoint(Model(), Saveable(), output_dir)

    exported = load_file(str(output_dir / 'model.safetensors'))
    assert torch.equal(exported['linear.weight'], torch.tensor([[0.0, 1.0]]))
    assert (output_dir / 'marker').exists()
