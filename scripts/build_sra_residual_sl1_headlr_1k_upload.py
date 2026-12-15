"""Build an additive low-backbone-LR Smooth-L1 residual experiment upload."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sra_backbone_lr_1k import run as previous

FOLDER = 'experiments/sra_residual_sl1_headlr_1k/'
FILES = (FOLDER+'core.py', FOLDER+'reference.py', FOLDER+'run.py',
    FOLDER+'README.md', FOLDER+'requirements.txt',
    'scripts/places365_official_sit/slurm_sra_residual_sl1_headlr_1k.sh',
    'scripts/places365_official_sit/submit_sra_residual_sl1_headlr_1k.sh',
    'scripts/build_sra_residual_sl1_headlr_1k_upload.py',
    'tests/test_sra_residual_sl1_headlr_core.py',
    'tests/test_sra_residual_sl1_headlr_workflow.py')
ARCHIVE = 'results/places365_sra_backbone_lr_1k_sl1_evidence_20261101_171314_486453.tar.gz'
OUT = 'paper-workspace/submission/sra-residual-sl1-headlr-1k-upload-2026-11-01.tar.gz'


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False)+'\n').encode('utf-8')


def reference_expected(path):
    with tarfile.open(path, 'r:gz') as archive:
        members = archive.getmembers()
        if len(members) != len({m.name for m in members}):
            raise ValueError('Duplicate highLR reference evidence member')
        files = {}
        for member in members:
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.is_absolute() or '..' in name.parts
                    or '\\' in member.name or ':' in member.name):
                raise ValueError('Unsafe highLR evidence member')
            if member.name.startswith('run/') and member.name.endswith('.json'):
                files[member.name.removeprefix('run/')] = hashlib.sha256(
                    archive.extractfile(member).read()).hexdigest()
        js = lambda name: json.load(archive.extractfile(name))
        cfg, summary = js('run/PROTOCOL.json'), js('run/SUMMARY.json')
        if (cfg.get('version') != 'sra_backbone_lr_1k_sl1_v1'
                or summary.get('status') != 'COMPLETE' or summary.get('error') is not None
                or summary['workflow_signature'] != previous.base.signature(cfg)
                or cfg['sources'] != previous.sources()
                or len(files) != 358):
            raise ValueError('Expected unchanged completed highLR three-arm reference')
        previous.gate.validate_gate_receipt(js('run/MAPPING_GATE.json'), cfg)
        bundles = cfg['reference']['bundles']
        if sum(len(b['files']) for b in bundles.values()) != 1078:
            raise ValueError('Unexpected nested historical evidence count')
        for label, bundle in bundles.items():
            for name, digest in bundle['files'].items():
                if hashlib.sha256(archive.extractfile('reference/'+label+'/'+name).read()).hexdigest() != digest:
                    raise ValueError('Nested historical reference changed')
        for condition in previous.CONDITIONS:
            child = previous.condition_config(cfg, condition)
            meta = js('run/'+condition+'/train/sra/metadata.json')
            done = js('run/'+condition+'/train/sra/TRAIN_DONE.json')
            if (meta['protocol'] != previous.core.training_protocol(child, condition)
                    or meta['signature'] != done['signature']
                    or (done['step'], done['global_step']) != (1000, 51000)):
                raise ValueError('Incomplete/mismatched highLR reference training')
            for weights in ('model', 'ema'):
                name = condition+'/eval/sra/'+weights+'/DONE.json'
                if name not in files:
                    raise ValueError('Missing actual completed highLR evaluation')
                evaluation = js('run/'+name)
                metrics_rel = evaluation['metrics'].split('/'+previous.KEY+'/', 1)[-1]
                actual = js('run/'+metrics_rel)
                if (actual != summary['metrics'][condition+'_'+weights]
                        or hashlib.sha256(archive.extractfile('run/'+metrics_rel).read()).hexdigest()
                            != evaluation['metrics_sha256']):
                    raise ValueError('HighLR original metrics and summary differ')
    return dict(version=1, run_relative='results/'+previous.KEY,
        source_archive=Path(path).name, files=dict(sorted(files.items())), prior_bundles=bundles)


def build():
    dependencies = previous.sources()
    data = {name:(ROOT/name).read_bytes() for name in FILES}
    generated = {
        FOLDER+'PROJECT_SOURCES.json':encode(dict(project_sources=dependencies,
            scope='All154 existing sources immutable; add one mature50K low-backboneLR residual Smooth-L1 fork')),
        FOLDER+'REFERENCE_EXPECTED.json':encode(reference_expected(ROOT/ARCHIVE)),
    }
    for name, value in generated.items():
        (ROOT/name).write_bytes(value)
        data[name] = value
    for name, value in data.items():
        pure = PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or name in dependencies:
            raise ValueError('Additive upload violation')
        if name.endswith('.py'):
            compile(value, name, 'exec')
        if name.endswith('.sh') and (b'\r' in value or b'local -n' in value
                                     or not value.startswith(b'#!/bin/bash\n')):
            raise ValueError('Expected portable LF Bash')
    target = ROOT/OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as archive:
        for name, value in data.items():
            item = tarfile.TarInfo(name)
            item.size, item.mode = len(value), 0o644
            archive.addfile(item, io.BytesIO(value))
    with tarfile.open(temp, 'r:gz') as archive:
        if archive.getnames() != list(data) or any(archive.extractfile(n).read() != v for n,v in data.items()):
            raise ValueError('Upload byte mismatch')
    temp.replace(target)
    print(target)
    print(target.stat().st_size, 'bytes;',len(data),'new files;',len(dependencies),'unchanged old dependencies')
    return target


if __name__ == '__main__':
    build()
