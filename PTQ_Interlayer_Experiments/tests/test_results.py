import json
from pathlib import Path

import pytest

from ptq_interlayer.measurement import write_json
from ptq_interlayer.results import percentage


def test_percentage():
    assert percentage(2, 10) == 20
    assert percentage(None, 10) is None
    assert percentage(2, 0) is None


def test_write_json_serializes_path_values(tmp_path):
    output = tmp_path / 'metrics.json'
    checkpoint = tmp_path / 'checkpoint'

    write_json(output, {'save_quantized_model': checkpoint}, {'ok': True})

    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['configuration']['save_quantized_model'] == str(checkpoint)
    assert payload['results'] == {'ok': True}


def test_write_json_still_rejects_unsupported_values(tmp_path):
    with pytest.raises(TypeError, match='not JSON serializable'):
        write_json(tmp_path / 'metrics.json', {'value': object()}, {})
