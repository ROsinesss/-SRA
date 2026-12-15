"""Hash-linked, read-only mature/raw/teacher/Adam checkpoint loading."""
from __future__ import annotations
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import torch

from experiments.sra_cosine_ablation_1k import core as ablation
from experiments.sra_warm50k_1k import source50k

base, warm, legacy = ablation.base, ablation.warm, ablation.legacy
HERE = Path(__file__).resolve().parent
STATES = ('common50k', 'cosine05', 'lambda02', 'headlr1e4')


@contextmanager
def preserve_rng():
    state = legacy.capture_rng_state()
    try:
        yield
    finally:
        legacy.restore_rng_state(state)


def expected():
    value = json.loads((HERE/'REFERENCE_EXPECTED.json').read_bytes())
    if value.get('version') != 1 or set(value.get('states', {})) != set(STATES):
        raise ValueError('Wrong auxiliary-strength input bindings')
    return value


def verify_file(root, relative, digest):
    path = source50k._safe(root, relative)
    before = path.stat()
    if not path.is_file() or base.sha256(path) != digest:
        raise ValueError('Missing or changed diagnostic input: '+relative)
    after = path.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
        raise ValueError('Input changed while being verified: '+relative)
    return dict(path=relative, sha256=digest, bytes=after.st_size, mtime_ns=after.st_mtime_ns)


def inspect(root):
    root = Path(root).resolve()
    bound = expected()
    files = {name:verify_file(root,name,digest) for name,digest in bound['files'].items()}
    receipt = bound['source_receipt']
    for name,digest in ((receipt['source_relative'],receipt['source_sha256']),
                        (receipt['metadata_relative'],receipt['metadata_sha256'])):
        files[name] = verify_file(root,name,digest)
    metadata = json.loads((root/receipt['metadata_relative']).read_bytes())
    source_expected = json.loads((source50k.HERE/'SOURCE_EXPECTED.json').read_bytes())
    cache, arrays = source50k._load_cache(root, metadata, source_expected)
    cache_meta = metadata['cache_metadata']
    layout = json.loads((HERE/'CACHE_LAYOUT.json').read_bytes())
    if (layout.get('version') != 1 or layout.get('image_id') != 'row_id // 2'
            or layout.get('row_order') != ['original','hflip'] or len(layout.get('writer_evidence',[])) != 2):
        raise ValueError('Unknown cached original/hflip row layout')
    if (cache != receipt['cache'] or cache_meta.get('include_hflip') is not True
            or cache_meta.get('variants') != 2 or cache_meta.get('num_images')*2 != cache['rows']):
        raise ValueError('Expected verified adjacent original/hflip full training cache')
    for key,spec in bound['states'].items():
        if key != 'common50k':
            files[spec['checkpoint']] = verify_file(root,spec['checkpoint'],spec['checkpoint_sha256'])
            md = json.loads((root/spec['metadata']).read_bytes())
            done = json.loads((root/spec['done']).read_bytes())
            if (md['signature'] != done['signature'] or md['signature'] != base.signature(md['protocol'])
                    or done['step'] != 1000 or done['global_step'] != 51000
                    or done['files']['latest.pt'] != spec['checkpoint_sha256']
                    or md['initialization'] != receipt):
                raise ValueError('Checkpoint training identity differs: '+key)
    return dict(version=1,source_receipt=receipt,states=bound['states'],files=files,cache=cache,
        load_policy='trusted hash-linked local torch snapshots; raw student, training teacher, inherited Adam; no RNG/sampler restore'), arrays


def verify_unchanged(root, receipt, full=False):
    for name,item in receipt['files'].items():
        path = source50k._safe(root,name)
        stat = path.stat()
        if (stat.st_size,stat.st_mtime_ns) != (item['bytes'],item['mtime_ns']):
            raise ValueError('Input stat changed during diagnostics: '+name)
        if full and base.sha256(path) != item['sha256']:
            raise ValueError('Input content changed during diagnostics: '+name)
    if 'cache' in receipt:
        cache = receipt['cache']
        for name,item in cache['arrays'].items():
            path = source50k._safe(root,cache['path']+'/'+name+'.npy')
            stat = path.stat()
            if (stat.st_size,stat.st_mtime_ns) != (item['bytes'],item['mtime_ns']):
                raise ValueError('Cache array stat changed during diagnostics: '+name)
        if base.sha256(source50k._safe(root,cache['path']+'/metadata.json')) != cache['metadata_sha256']:
            raise ValueError('Cache metadata changed during diagnostics')
        if full and base.sha256(source50k._safe(root,cache['path']+'/labels.npy')) != cache['labels_sha256']:
            raise ValueError('Cache labels changed during diagnostics')


def load_state(root, key, receipt, device):
    if key not in STATES:
        raise ValueError('Unknown diagnostic state')
    root = Path(root).resolve()
    spec = receipt['states'][key]
    verify_unchanged(root, receipt)
    with preserve_rng():
        model,teacher,opt,initialization = warm.initialize(root/receipt['source_receipt']['source_relative'],device)
        if initialization != receipt['source_receipt']:
            raise ValueError('Common mature source initialization differs')
        condition = 'headlr1e4' if key == 'headlr1e4' else 'lambda02'
        ablation.configure_optimizer(model,opt,condition)
        if key != 'common50k':
            path = source50k._safe(root,spec['checkpoint'])
            if base.sha256(path) != spec['checkpoint_sha256']:
                raise ValueError('Final checkpoint changed before loading')
            saved = torch.load(path,map_location='cpu',weights_only=False)
            metadata = json.loads((root/spec['metadata']).read_bytes())
            if (not {'model','teacher','ema','optimizer','rng','sampler'}.issubset(saved)
                    or saved.get('signature') != metadata['signature'] or saved.get('condition') != spec['condition']
                    or saved.get('step') != 1000 or saved.get('local_step') != 1000 or saved.get('global_step') != 51000
                    or saved.get('initialization') != receipt['source_receipt']
                    or saved.get('teacher_ema_decay') != .99 or saved.get('eval_ema_decay') != .99):
                raise ValueError('Complete final raw/teacher/Adam identity differs: '+key)
            warm._validate_optimizer(saved['optimizer'],opt,1000,spec['condition'])
            model.load_state_dict(saved['model'],strict=True)
            teacher.load_state_dict(saved['teacher'],strict=True)
            opt.load_state_dict(saved['optimizer'])
            del saved
        ablation.effective_lrs(model,opt,condition)
        model.train()
        teacher.eval().requires_grad_(False)
        opt.zero_grad(set_to_none=True)
    gc.collect()
    return model,teacher,opt
