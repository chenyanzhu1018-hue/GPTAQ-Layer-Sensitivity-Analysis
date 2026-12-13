from pathlib import Path
import subprocess

from ptq_interlayer.methods import backend_args
from ptq_interlayer.results import load_record
from ptq_interlayer.results import write_summary


def run_experiment(config, backend, force=False, dry_run=False):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        backend.validate(require_gptaq='gptaq' in config.methods)
    records = []
    skip_existing = config.raw.get('measurement', {}).get('skip_existing', True)
    for run in config.runs():
        metrics_path = config.output_dir / f'{run.run_id}.json'
        command = backend.command(backend_args(config, run, metrics_path))
        checkpoint_path = config.output_dir / f'{run.run_id}_checkpoint'
        checkpoint_required = (
            run.method == 'gptaq'
            and config.raw.get('measurement', {}).get('save_quantized_model', False))
        checkpoint_exists = (checkpoint_path / 'model.safetensors').exists()
        if (metrics_path.exists() and skip_existing and not force
                and (not checkpoint_required or checkpoint_exists)):
            print(f'[skip] {run.run_id}')
        else:
            print('[run] ' + ' '.join(command))
            if not dry_run:
                subprocess.run(command, check=True)
        if metrics_path.exists():
            records.append((run, load_record(metrics_path, run)))
    if records and not dry_run:
        write_summary(config.output_dir, records)
    return records
