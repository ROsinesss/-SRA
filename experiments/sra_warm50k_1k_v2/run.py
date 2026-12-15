"""Resume the unchanged warm50K experiment with a frequency-compatible gate."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

from experiments.sra_warm50k_1k import run as old
from experiments.sra_warm50k_1k_v2 import gate

base, ev = old.base, old.ev
HERE = Path(__file__).resolve().parent
KEY = 'places365_sra_warm50k_1k_v2'
PREFIX = 'places365_sra_warm50k_1k_v2_evidence'
FAILED_KEY = 'places365_sra_warm50k_1k_v1'
DIAGNOSTIC_KEY = 'places365_sra_warm50k_mapping_diagnostic_v1'
_COMPOSE_CONFIG, _EXECUTE = old.compose_config, old.execute
NEW_FILES = (
    'experiments/sra_warm50k_1k_v2/run.py',
    'experiments/sra_warm50k_1k_v2/gate.py',
    'experiments/sra_warm50k_1k_v2/README.md',
    'experiments/sra_warm50k_1k_v2/requirements.txt',
    'experiments/sra_warm50k_1k_v2/PROJECT_SOURCES.json',
    'scripts/places365_official_sit/slurm_sra_warm50k_1k_v2.sh',
    'scripts/places365_official_sit/submit_sra_warm50k_1k_v2.sh',
    'scripts/build_sra_warm50k_1k_v2_upload.py',
    'tests/test_sra_warm50k_v2_gate.py',
    'tests/test_sra_warm50k_v2_workflow.py',
)


def sources():
    deps = json.loads((HERE/'PROJECT_SOURCES.json').read_bytes())['project_sources']
    for name, digest in deps.items():
        if base.sha256(ROOT/name) != digest:
            raise ValueError('Immutable existing source changed: '+name)
    return {name:base.sha256(ROOT/name) for name in sorted(set(deps)|set(NEW_FILES))}


def recovery_receipt(receipt):
    """Bind the audited failure and isolation; neither substitutes for new PASS."""
    failed = ev._inside(ROOT/'results'/FAILED_KEY, ROOT/'results')
    diagnostic = ev._inside(ROOT/'results'/DIAGNOSTIC_KEY, ROOT/'results')
    fp = json.loads((failed/'PROTOCOL.json').read_bytes())
    fs = json.loads((failed/'SUMMARY.json').read_bytes())
    dp = json.loads((diagnostic/'PROTOCOL.json').read_bytes())
    ds = json.loads((diagnostic/'SUMMARY.json').read_bytes())
    if (fp.get('version') != 'sra_warm50k_1k_v1'
            or fs.get('status') != 'FAILED_RETAINED'
            or fs.get('workflow_signature') != base.signature(fp)
            or dp.get('version') != 'sra_warm50k_mapping_diagnostic_v1'
            or ds.get('workflow_signature') != base.signature(dp)
            or dp.get('failed_workflow') != base.signature(fp)
            or ds.get('status') != 'DIAGNOSTIC_COMPLETE'
            or ds.get('decision') != 'FREQUENCY_PATH_ISOLATED_IN_TESTED_FIXTURES'
            or ds.get('training_authorized') is not False
            or ds.get('forward_state_unchanged') is not True):
        raise ValueError('Expected the preserved failure and completed frequency isolation')
    if (dp.get('failed_protocol_sha256') != base.sha256(failed/'PROTOCOL.json')
            or dp.get('failed_summary_sha256') != base.sha256(failed/'SUMMARY.json')
            or any(value != receipt for value in
                (fp.get('source_receipt'), fs.get('source_receipt'),
                 dp.get('source_receipt'), ds.get('source_receipt')))):
        raise ValueError('Recovery evidence source or preserved failure changed')
    for protocol in (fp, dp):
        for name, digest in protocol['sources'].items():
            if base.sha256(ROOT/name) != digest:
                raise ValueError('Recovery source changed: '+name)
    for name, count in (('exact_mapped_state',132), ('common_gradient_adam',657)):
        item = ds.get(name, {})
        if (item.get('status') != 'MATCH' or item.get('checks') != count
                or item.get('failed') != 0 or len(item.get('rows', {})) != count
                or any(row.get('status') != 'MATCH' for row in item['rows'].values())):
            raise ValueError('Recovery diagnostic did not pass: '+name)
    controls = ds.get('frequency_matched', {})
    order = ['patch_output','time_output','class_embedding','preblock_x','condition']
    order += ['h'+str(i) for i in range(12)]+['velocity4']
    if set(controls) != {'0.1','0.5','0.9'}:
        raise ValueError('Incomplete frequency isolation times')
    for item in controls.values():
        if (item.get('status') != 'MATCH' or item.get('bit_identical') is not True
                or [row['name'] for row in item.get('rows', [])] != order
                or any(row.get('status') != 'MATCH' or row.get('bit_identical') is not True
                       or row.get('max_abs') != 0 for row in item['rows'])):
            raise ValueError('Frequency isolation is not exact on all observed stages')
    return dict(failed_run=failed.relative_to(ROOT).as_posix(),
        diagnostic_run=diagnostic.relative_to(ROOT).as_posix(),
        failed_protocol_sha256=base.sha256(failed/'PROTOCOL.json'),
        failed_summary_sha256=base.sha256(failed/'SUMMARY.json'),
        diagnostic_protocol_sha256=base.sha256(diagnostic/'PROTOCOL.json'),
        diagnostic_summary_sha256=base.sha256(diagnostic/'SUMMARY.json'),
        diagnostic_decision=ds['decision'],
        policy='Audited cause only; new strict mapping gate and three GPU smokes are still mandatory')


def compose_config(receipt, assets, new_sources, environment):
    cfg = _COMPOSE_CONFIG(receipt, assets, new_sources, environment)
    cfg.update(version='sra_warm50k_1k_v2',
        mapping_compatibility=copy.deepcopy(gate.COMPATIBILITY),
        recovery_reference=recovery_receipt(receipt))
    return cfg


def mapping_gate(run, cfg, arrays, rows):
    path = run/'MAPPING_GATE.json'
    if path.exists():
        result = json.loads(path.read_bytes())
    else:
        print('[mapping] strict gate; legacy reference uses official CPU timestep frequencies only here', flush=True)
        result = gate.gpu_mapping_gate(ROOT, cfg, arrays, rows)
        gate.validate_gate_receipt(result, cfg)
        base.atomic_json(path, result)
    gate.validate_gate_receipt(result, cfg)
    return result


def execute(run, cfg, arrays, rows, phase):
    if phase in ('eval','collect'):
        path = run/'MAPPING_GATE.json'
        if not path.is_file():
            raise ValueError('Missing v2 mapping gate; diagnostic is not a production PASS')
        gate.validate_gate_receipt(json.loads(path.read_bytes()), cfg)
    return _EXECUTE(run, cfg, arrays, rows, phase)


@contextmanager
def compatibility_runtime():
    """Redirect entrypoints/receipts only; no frequency patch around training."""
    replacements = dict(HERE=HERE, KEY=KEY, PREFIX=PREFIX, sources=sources,
        compose_config=compose_config, mapping_gate=mapping_gate, execute=execute)
    previous = {name:getattr(old, name) for name in replacements}
    try:
        for name, value in replacements.items():
            setattr(old, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(old, name, value)


def validate_run_key(key):
    if (not isinstance(key, str) or len(key)>96
            or not re.fullmatch(re.escape(KEY)+r'(?:_[A-Za-z0-9_-]+)?', key)):
        raise ValueError('Use the v2 run key or its safe _suffix; old failure/source paths are protected')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run-key', default=KEY)
    args, _ = parser.parse_known_args(argv)
    validate_run_key(args.run_key)
    previous = sys.argv
    try:
        sys.argv = [str(HERE/'run.py'), *argv]
        with compatibility_runtime():
            return old.main()
    finally:
        sys.argv = previous


if __name__ == '__main__':
    raise SystemExit(main())
