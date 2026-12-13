from pathlib import Path

from ptq_interlayer.config import ExperimentConfig
from ptq_interlayer.methods import backend_args


def test_default_experiment_matrix():
    config_path = Path(__file__).parents[1] / 'configs' / 'qwen3_1_7b_wikitext2.yaml'
    config = ExperimentConfig.load(config_path)
    runs = list(config.runs())
    assert len(runs) == 13  # one FP16 plus four quantized methods x three bit widths
    assert runs[0].run_id == 'fp16_fp16_r0'
    assert runs[-1].run_id == 'qronos_w2a16_r0'


def test_qwen3_compensation_sweep_has_one_run_per_condition():
    config_path = (
        Path(__file__).parents[1] / 'configs' /
        'experiment3_qwen3_compensation_ablation.yaml')
    config = ExperimentConfig.load(config_path)
    runs = list(config.runs())

    assert len(runs) == 30
    assert runs[0].run_id == 'gptaq_w4a16_no_compensation_r0'
    assert runs[0].compensation_layers == ()
    assert runs[1].run_id == 'gptaq_w4a16_block_00_r0'
    assert runs[1].compensation_layers == (0,)
    assert runs[-1].run_id == 'gptaq_w4a16_all_blocks_r0'
    assert runs[-1].compensation_layers is None

    no_compensation_args = backend_args(config, runs[0], config.output_dir / 'none.json')
    block_args = backend_args(config, runs[1], config.output_dir / 'block.json')
    no_compensation_flag = no_compensation_args.index('--gptaq-compensation-layers')
    block_flag = block_args.index('--gptaq-compensation-layers')
    assert no_compensation_flag == len(no_compensation_args) - 1
    assert block_args[block_flag + 1] == '0'


def test_qwen3_sensitivity_config_requests_checkpoint_export():
    config_path = (
        Path(__file__).parents[1] / 'configs' /
        'experiment2_qwen3_layer_sensitivity.yaml')
    config = ExperimentConfig.load(config_path)
    run = next(config.runs())
    args = backend_args(config, run, config.output_dir / f'{run.run_id}.json')

    export_flag = args.index('--save-quantized-model')
    assert args[export_flag + 1].endswith(f'{run.run_id}_checkpoint')
