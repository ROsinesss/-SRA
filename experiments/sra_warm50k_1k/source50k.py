"""Verified mature-Places365 fork and named Adam mapping to native SRA SiT.

The old baseline has eight output channels (four unused sigma channels) and
no auxiliary head. Retain the per-patch velocity rows in BOTH weights and Adam
moments, never reset the trained365-class table, then attach the official head.
"""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path

import numpy as np
import torch

from experiments.sra_official_pilot import core as base
from experiments.sra_fast_ema_pilot import core as fast

HERE = Path(__file__).resolve().parent
SOURCE = 'results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt'
CACHE = 'data/places365_train_latents_official_hflip'
ORIGIN_STEP = 50000
FINAL_NAMES = ('final_layer.linear.weight', 'final_layer.linear.bias')


def _json(value):
    return json.loads(json.dumps(value))


def _safe(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or '\\' in relative or ':' in relative:
        raise ValueError('Unsafe source path')
    from pathlib import PurePosixPath
    name = PurePosixPath(relative)
    if name.is_absolute() or any(p in ('.', '..', '') for p in relative.split('/')):
        raise ValueError('Unsafe source path')
    candidate = root/relative
    return _inside(candidate, root)


def _inside(path, parent):
    # Reuse the evaluator's symlink/escape protection without importing network code.
    from experiments.sra_official_pilot.evaluate import _inside as check
    return check(Path(path), Path(parent))


def velocity_rows(value, name):
    if name not in FINAL_NAMES:
        return value.detach().clone()
    if value.shape[0] != 32:
        raise ValueError('Expected four patch positions times eight output channels')
    return value.reshape(4, 8, *value.shape[1:])[:, :4].reshape(16, *value.shape[1:]).detach().clone()


def expand_velocity(value, old_shape):
    if value.shape[0] != 16 or old_shape[0] != 32 or value.shape[1:] != old_shape[1:]:
        raise ValueError('Cannot expand velocity-gradient rows')
    out = torch.zeros(old_shape, dtype=value.dtype, device=value.device)
    out.reshape(4, 8, *out.shape[1:])[:, :4].copy_(value.reshape(4, 4, *value.shape[1:]))
    return out


def validate_payload(checkpoint):
    if (not isinstance(checkpoint, dict) or isinstance(checkpoint.get('step'), bool)
            or checkpoint.get('step') != ORIGIN_STEP or not checkpoint.get('model')
            or not isinstance(checkpoint.get('opt'), dict)):
        raise ValueError('Mature source requires raw model/Adam at exactly50000 updates')
    args = checkpoint.get('args', {})
    args = args if isinstance(args, dict) else vars(args)
    if (args.get('loss_type', 'baseline') != 'baseline' or args.get('disp', False)
            or args.get('num_classes', 365) != 365):
        raise ValueError('Source must be the365-class unregularized Places365 baseline')
    opt = checkpoint['opt']
    if set(opt) != {'state', 'param_groups'} or len(opt['param_groups']) != 1:
        raise ValueError('Expected one mature-backbone AdamW parameter group')
    group = opt['param_groups'][0]
    if (group.get('lr') != 2e-5 or group.get('weight_decay') != 0.
            or tuple(group.get('betas', ())) != (.9, .999) or group.get('eps') != 1e-8
            or group.get('amsgrad', False) or group.get('maximize', False)
            or group.get('capturable', False) or group.get('differentiable', False)
            or group.get('fused') not in (None, False)):
        raise ValueError('Mature optimizer recipe differs')
    if not opt['state']:
        raise ValueError('Mature source lacks accumulated Adam state')
    return group


def legacy_model(device='cpu', hidden=768, size=32, classes=365, heads=12):
    from models.dit import DiT
    return DiT(input_size=size, patch_size=2, in_channels=4, hidden_size=hidden,
        depth=12, num_heads=heads, mlp_ratio=4., class_dropout_prob=.1,
        num_classes=classes, learn_sigma=True).to(device)


def map_model_and_optimizer(old, native, checkpoint):
    """Name-based map, preserving every inherited moment and per-parameter step.

    This function also supports tiny real12-block models for CPU tests. The
    caller supplies a fully loaded old model and a fresh official native head.
    """
    group = validate_payload(checkpoint)
    old_named, new_named = dict(old.named_parameters()), dict(native.named_parameters())
    head_names = {name for name in new_named if name.startswith('ap_head.')}
    # Legacy DiT registers pos_embed as a buffer; upstream SRA registers the
    # same fixed tensor as a requires_grad=False Parameter. It is copied but
    # must NOT acquire an invented position in the inherited Adam ID ordering.
    fixed_parameters = {name for name in new_named if name in dict(old.named_buffers())
                        and not new_named[name].requires_grad}
    if fixed_parameters != {'pos_embed'}:
        raise ValueError('Unexpected fixed-buffer/native-parameter conversion')
    if not head_names or set(old_named) != set(new_named)-head_names-fixed_parameters:
        raise ValueError('Backbone parameter names differ; no positional fallback')
    if len(group['params']) != len(old_named) or len(set(group['params'])) != len(old_named):
        raise ValueError('Cannot pair source optimizer IDs with the exact old parameter ordering')
    old_state, new_state = old.state_dict(), native.state_dict()
    if set(old_state) != set(new_state)-head_names:
        raise ValueError('Backbone buffers/state keys differ')
    for name, value in old_state.items():
        mapped = velocity_rows(value, name)
        if mapped.shape != new_state[name].shape or not bool(torch.isfinite(mapped).all()):
            raise ValueError('Invalid mature tensor mapping: '+name)
        new_state[name] = mapped
    native.load_state_dict(new_state, strict=True)
    kwargs = {name:copy.deepcopy(group[name]) for name in
        ('lr','betas','eps','weight_decay','amsgrad','maximize','foreach','capturable','differentiable','fused')
        if name in group}
    opt = torch.optim.AdamW([new_named[name] for name in old_named], **kwargs)
    fresh_ids = opt.state_dict()['param_groups'][0]['params']
    copied, steps = {}, []
    source_ids = set(group['params'])
    if not set(checkpoint['opt']['state']).issubset(source_ids):
        raise ValueError('Unexpected source Adam parameter IDs')
    for (name, param), old_id, new_id in zip(old_named.items(), group['params'], fresh_ids):
        state = checkpoint['opt']['state'].get(old_id)
        if state is None:
            if param.requires_grad:
                raise ValueError('Missing mature Adam moments: '+name)
            continue
        if not {'step','exp_avg','exp_avg_sq'}.issubset(state):
            raise ValueError('Incomplete mature Adam state: '+name)
        k = state['step']
        if (torch.is_tensor(k) and (k.numel() != 1 or not bool(torch.isfinite(k).all()))) or float(k) != ORIGIN_STEP:
            raise ValueError('Mature Adam counter is not50000: '+name)
        target = {}
        for key, value in state.items():
            if key == 'step':
                target[key] = value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
            elif torch.is_tensor(value) and value.shape == param.shape:
                target[key] = velocity_rows(value, name)
                if not bool(torch.isfinite(target[key]).all()):
                    raise ValueError('Nonfinite mature optimizer moment: '+name+'/'+key)
            else:
                raise ValueError('Unknown mature Adam tensor: '+name+'/'+key)
        copied[new_id] = target
        steps.append(float(k))
    mapped_group = copy.deepcopy(group)
    mapped_group['params'] = fresh_ids
    opt.load_state_dict(dict(state=copied, param_groups=[mapped_group]))
    opt.add_param_group(dict(params=[new_named[n] for n in new_named if n in head_names]))
    if any(p in opt.state for n,p in new_named.items() if n in head_names):
        raise ValueError('Fresh auxiliary head unexpectedly has inherited Adam state')
    # Value identity includes all buffers and the trained365-class/null rows.
    for name, value in old_state.items():
        if not torch.equal(native.state_dict()[name].cpu(), velocity_rows(value.cpu(), name)):
            raise ValueError('Mapped mature state was modified: '+name)
    receipt = dict(mapping='per-patch first4 of8 velocity rows; same selection for Adam moments',
        inherited_parameter_tensors=len(old_named), inherited_adam_states=len(copied),
        inherited_adam_step_min=min(steps), inherited_adam_step_max=max(steps),
        fresh_head_parameter_tensors=len(head_names), head_adam_states=0,
        copied_fixed_buffer_parameters=sorted(fixed_parameters),
        source_group={k:v for k,v in group.items() if k != 'params'},
        class_embedding_sha256=base.state_digest({'y_embedder.embedding_table.weight':
            native.state_dict()['y_embedder.embedding_table.weight']}))
    return opt, _json(receipt)


def _load_cache(root, metadata, expected):
    folder = _safe(root, CACHE)
    files = {name:_inside(folder/name, folder) for name in ('latents.npy','labels.npy','metadata.json')}
    cache_meta = json.loads(files['metadata.json'].read_bytes())
    arrays = {name:np.load(files[name+'.npy'], mmap_mode='r') for name in ('latents','labels')}
    latents, labels = arrays['latents'], arrays['labels']
    if (latents.shape != (3606920,4,32,32) or latents.dtype != np.float16
            or labels.shape != (3606920,) or labels.dtype != np.int64
            or cache_meta.get('split') != 'train' or cache_meta.get('num_classes') != 365
            or metadata['latent_shape'] != list(latents.shape) or metadata['cache_metadata'] != cache_meta
            or labels.min() < 0 or labels.max() >= 365):
        raise ValueError('Full training cache differs from the mature source')
    identity = dict(path=CACHE, rows=len(labels), original_images=1803460,
        split='all original/hflip training rows; no subset or held-out-train resplit',
        metadata_sha256=base.sha256(files['metadata.json']), labels_sha256=base.sha256(files['labels.npy']),
        arrays={name:dict(shape=list(array.shape), dtype=str(array.dtype), bytes=files[name+'.npy'].stat().st_size,
                         mtime_ns=files[name+'.npy'].stat().st_mtime_ns) for name,array in arrays.items()},
        latent_payload_verification='source metadata plus NPY header/size/mtime, not full29.5GB payload hash')
    if (identity['metadata_sha256'] != expected['cache_metadata_sha256']
            or identity['labels_sha256'] != expected['cache_labels_sha256']):
        raise ValueError('Mature full-cache metadata/labels changed')
    return identity, arrays


def _read_source(root):
    expected = json.loads((HERE/'SOURCE_EXPECTED.json').read_bytes())
    path = _safe(root, SOURCE)
    metadata_path = _inside(path.parent.parent/'run_metadata.json', Path(root)/'results')
    print('[source] verifying mature50K raw/Adam:', path, flush=True)
    before = path.stat()
    digest = base.sha256(path)
    if digest != expected['source_sha256'] or base.sha256(metadata_path) != expected['metadata_sha256']:
        raise ValueError('Required mature50K source/metadata differs; no fallback')
    # Trusted locally trained snapshot, hash-linked to the already accepted
    # October17 run. Namespace args require weights_only=False on currentTorch.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    after = path.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
        raise ValueError('Mature checkpoint changed during loading')
    validate_payload(checkpoint)
    metadata = json.loads(metadata_path.read_bytes())
    if (metadata['args'].get('loss_type','baseline') != 'baseline'
            or metadata['args']['lr'] != 2e-5 or metadata['effective_batch_size'] != 256):
        raise ValueError('Mature training metadata recipe differs')
    cache, arrays = _load_cache(root, metadata, expected)
    print('[source] verified step50000, lr2e-5, full-cache rows', cache['rows'], flush=True)
    return checkpoint, dict(source_relative=SOURCE, source_sha256=digest, source_bytes=after.st_size,
        metadata_relative=metadata_path.relative_to(Path(root)).as_posix(), metadata_sha256=expected['metadata_sha256'],
        origin_step=ORIGIN_STEP, cache=cache,
        source_trajectory='common fork seed/sampler; mature source has no complete RNG/sampler pair',
        old_slow_ema_used=False, head_seed=12345), arrays


def initialize(path, device='cpu'):
    path = Path(path).resolve()
    root = path.parents[3]
    if path != _safe(root, SOURCE):
        raise ValueError('Only the declared50K baseline may initialize this experiment')
    checkpoint, receipt, arrays = _read_source(root)
    if 'rng_state' in checkpoint or 'sampler_state' in checkpoint:
        raise ValueError('Pinned source trajectory changed; this protocol explicitly uses a fresh matched fork')
    fast.seed_all(0)
    old = legacy_model('cpu')
    old.load_state_dict(checkpoint['model'], strict=True)
    fast.seed_all(12345)
    native = base.make_model('cpu')
    native.to(device)  # Construct Adam only after parameters are on their final device.
    opt, mapped = map_model_and_optimizer(old, native, checkpoint)
    receipt.update(mapping=mapped, initial_native_state_sha256=base.state_digest(native.state_dict()),
        source_model_sha256=base.state_digest(old.state_dict()))
    del old, checkpoint, arrays
    # Keep moments on their parameter devices, leaving scalar Adam steps on
    # CPU for the noncapturable source optimizer.
    for param, state in opt.state.items():
        for name, value in state.items():
            if name != 'step' and torch.is_tensor(value):
                state[name] = value.to(device=param.device)
    teacher = copy.deepcopy(native).eval().requires_grad_(False)
    receipt['initial_teacher_sync'] = fast.assert_initial_sync(native, teacher, receipt['initial_native_state_sha256'])
    receipt['initial_teacher_sync']['order'] = 'load mature365-class raw backbone and mapped Adam -> retain365-class embeddings -> attach official fresh head -> deepcopy fast EMA teacher'
    receipt = _json(receipt)
    native.train()
    fast.seed_all(0)
    return native, teacher, opt, receipt


def inspect(root):
    root = Path(root).resolve()
    model, teacher, opt, receipt = initialize(_safe(root, SOURCE), 'cpu')
    del model, teacher, opt
    gc.collect()
    arrays = {name:np.load(_safe(root, CACHE+'/'+name+'.npy'), mmap_mode='r') for name in ('latents','labels')}
    rows = np.arange(len(arrays['labels']), dtype=np.int64)
    return receipt, arrays, rows


def _difference(a, b, atol=1e-4, rtol=1e-4):
    a,b = a.detach().float().cpu(), b.detach().float().cpu()
    if a.shape != b.shape or not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise ValueError('Mapping parity shape/nonfinite failure')
    delta = a-b
    relative = float(delta.norm()/a.norm().clamp_min(1e-12))
    close = torch.isclose(a,b,atol=atol,rtol=rtol)
    result = dict(max_abs=float(delta.abs().max()), relative_l2=relative,
                  failed_elements=int((~close).sum()), elements=a.numel(), atol=atol, rtol=rtol)
    if not bool(close.all()) or relative > 2e-5:
        raise ValueError('Mature model mapping parity failed: '+str(result))
    return result


def gpu_mapping_gate(root, cfg, arrays, rows):
    """True-source forward parity plus a common-gradient mapped-Adam update.

    Not a replay of original50K trajectory: its RNG/sampler state is absent.
    Temporary updates are discarded; every production arm reloads the source.
    """
    root = Path(root).resolve()
    native, teacher, opt, receipt = initialize(root/SOURCE, 'cuda')
    if receipt != cfg['source_receipt']:
        raise ValueError('Mapping-gate source identity changed')
    del teacher
    checkpoint, _, _ = _read_source(root)
    old = legacy_model('cuda')
    old.load_state_dict(checkpoint['model'], strict=True)
    group = validate_payload(checkpoint)
    kwargs = {name:copy.deepcopy(group[name]) for name in ('lr','betas','eps','weight_decay','amsgrad','maximize','foreach','capturable','differentiable','fused') if name in group}
    oldopt = torch.optim.AdamW(old.parameters(), **kwargs)
    oldopt.load_state_dict(copy.deepcopy(checkpoint['opt']))
    del checkpoint
    old.eval();native.eval()
    fast.seed_all(cfg['seed'])
    ids = rows[:2]
    x0 = torch.from_numpy(np.array(arrays['latents'][ids], copy=True)).cuda().float()
    labels = torch.from_numpy(np.array(arrays['labels'][ids], copy=True)).cuda().long()
    noise = torch.randn_like(x0)
    checks = {}
    with base.attention_context('cuda'):
        for t in (.1,.5,.9):
            x = (1-t)*noise+t*x0
            times = torch.full((len(x),),t,device='cuda')
            features = {}
            handles = [old.blocks[k].register_forward_hook(
                lambda module, inputs, output, k=k: features.__setitem__(k,output.detach())) for k in (2,7,10)]
            try:
                with torch.no_grad():
                    ov = old(x,times,labels)[0][:,:4]
                    nv,_,actual = native(x,times,labels,ad=3)
                    checks[str(t)+'_velocity'] = _difference(ov,nv)
                    assert torch.equal(actual,labels)
                    for k in (2,7,10):
                        _,nh,_ = native(x,times,labels,ad=k+1)
                        checks[str(t)+'_h'+str(k)] = _difference(features[k],nh)
            finally:
                for handle in handles:handle.remove()
        # Compute one genuine FM gradient on the mapped native model, then give
        # the old model exactly the corresponding gradient. This isolates Adam
        # conversion from ordinary forward/backward floating-point drift.
        opt.zero_grad(set_to_none=True);oldopt.zero_grad(set_to_none=True)
        t = torch.full((len(x0),),.5,device='cuda')
        pred,_,_ = native(.5*noise+.5*x0,t,labels,ad=3)
        loss = torch.nn.functional.mse_loss(pred,x0-noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(native.parameters(),1.,error_if_nonfinite=True)
        old_named = dict(old.named_parameters())
        for name,param in native.named_parameters():
            if name.startswith('ap_head.'):
                if param.grad is not None:raise ValueError('FM mapping test touched the fresh head')
                continue
            if name not in old_named:
                if name != 'pos_embed' or param.requires_grad or param.grad is not None:
                    raise ValueError('Unexpected unmapped native parameter')
                continue
            grad = param.grad
            old_named[name].grad = None if grad is None else (
                expand_velocity(grad,old_named[name].shape) if name in FINAL_NAMES else grad.detach().clone())
        opt.step();oldopt.step()
    state_errors = {}
    native_state = native.state_dict()
    for name,value in old.state_dict().items():
        state_errors[name] = _difference(velocity_rows(value,name),native_state[name],atol=1e-6,rtol=1e-5)['max_abs']
    # Every inherited Adam counter/moment must agree after the isolated update.
    checks_adam = 0
    native_named = dict(native.named_parameters())
    max_adam_error = 0.
    for name,param in old.named_parameters():
        previous = oldopt.state.get(param,{})
        current = opt.state.get(native_named[name],{})
        if previous.keys() != current.keys():raise ValueError('Mapped Adam state keys differ')
        for key,value in previous.items():
            other = current[key]
            if key == 'step':
                if float(value) != float(other) or float(other) != ORIGIN_STEP+1:
                    raise ValueError('Mapped Adam step failed to continue at50001')
            else:
                mapped = velocity_rows(value,name)
                item = _difference(mapped,other,atol=1e-6,rtol=1e-5)
                max_adam_error = max(max_adam_error,item['max_abs'])
            checks_adam += 1
    result = dict(status='PASS',signature=base.signature(cfg),initialization=receipt,
        checks=checks,common_gradient_adam=dict(checked_state_fields=checks_adam,max_abs=max_adam_error,
            max_model_abs=max(state_errors.values()),step=ORIGIN_STEP+1),
        scope='Real50K source forward/native conversion and common-gradient Adam parity; discarded gate update, not production or FID')
    del native,old,opt,oldopt,x0,noise,labels
    gc.collect();torch.cuda.empty_cache()
    return result
