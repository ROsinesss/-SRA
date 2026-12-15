"""Native pinned SRA training; no legacy auxiliary implementation is executed."""
from __future__ import annotations

import ast
from collections import OrderedDict
from contextlib import nullcontext
import copy
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit.geometry_pilot import atomic_json, sha256, signature
from scripts.places365_official_sit import train_places365_finetune_cached_latents as legacy

VENDOR = ROOT/'experiments/sra_numeric_parity/vendor'
INIT_HASH = '53336e69334a36efd59215de3257a79d7beeadc950a92794d03fa14ffdbc76ff'
COMMIT = '1723f85069408f6df7d11db35549575c97bfa5b2'


@lru_cache(maxsize=1)
def upstream():
    origin = json.loads((VENDOR/'ORIGIN.json').read_text())
    if origin['commit'] != COMMIT:
        raise ValueError('Wrong official SRA snapshot')
    for name, digest in origin['sha256'].items():
        if sha256(VENDOR/name) != digest:
            raise ValueError('Pinned official source changed: '+name)
    modules = []
    for name in ('loss', 'sit'):
        spec = importlib.util.spec_from_file_location('sra_pilot_official_'+name, VENDOR/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    tree = ast.parse((VENDOR/'train.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'update_ema')
    namespace = dict(torch=torch, OrderedDict=OrderedDict)
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<official update_ema>', 'exec'), namespace)
    return *modules, namespace['update_ema']


def seed_all(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def attention_context(device):
    return (torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True,
        enable_mem_efficient=False) if str(device).startswith('cuda') else nullcontext())


def make_model(device, hidden=768, size=32, classes=365, heads=12, depth=12):
    _, sit, _ = upstream()
    return sit.SiT(input_size=size, patch_size=2, in_channels=4,
        hidden_size=hidden, decoder_hidden_size=hidden, depth=depth, num_heads=heads,
        num_classes=classes, class_dropout_prob=.1, qk_norm=False, fused_attn=True).to(device)


def state_digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        result.update(name.encode())
        result.update(str((value.dtype, tuple(value.shape))).encode())
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def map_pretrained(model, old):
    """Copy backbone and per-patch velocity channels, retaining official head."""
    state = model.state_dict()
    for name, value in old.state_dict().items():
        if name in ('final_layer.linear.weight', 'final_layer.linear.bias'):
            value = value.reshape(4, 8, *value.shape[1:])[:, :4].reshape(16, *value.shape[1:])
        if name not in state or state[name].shape != value.shape:
            raise ValueError('Cannot map pretrained tensor: '+name)
        state[name] = value
    model.load_state_dict(state, strict=True)


def initialize(checkpoint, device):
    """Map pretrained eight-output project weights to native four-output SiT.

    Patch positions interleave channels: taking the first half of the final
    matrix would silently select the wrong velocity rows.
    """
    from models.dit import DiT
    if sha256(checkpoint) != INIT_HASH:
        raise ValueError('Unexpected ImageNet pretrained checkpoint; no fallback')
    seed_all(0)
    old = DiT(input_size=32, patch_size=2, in_channels=4, hidden_size=768,
        depth=12, num_heads=12, mlp_ratio=4., class_dropout_prob=.1,
        num_classes=365, learn_sigma=True)
    info = legacy.load_init_checkpoint(old, str(checkpoint), torch.device('cpu'), 365, True)
    if info['missing_keys'] != ['y_embedder.embedding_table.weight'] or info['unexpected_keys']:
        raise ValueError('Unexpected pretrained mapping: '+str(info))
    seed_all(12345)  # common official Xavier head, identical for both arms
    model = make_model('cpu')
    map_pretrained(model, old)
    receipt = dict(backbone_source_sha256=INIT_HASH, pretrained_loader=info,
        initial_state_sha256=state_digest(model.state_dict()), head_seed=12345,
        channels='per-patch first four of eight', reset_class_seed=0)
    # Loader receipts contain shape tuples. Canonicalize before comparing the
    # in-memory receipt with its JSON-roundtripped counterpart during resume.
    receipt = json.loads(json.dumps(receipt))
    del old
    model.to(device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    model.train()
    seed_all(0)  # initialization must not consume the training RNG stream
    return model, teacher, receipt


class ReferenceClock(torch.nn.Module):
    """Unmodified SRALoss sigma clock -> pretrained model's r=1-sigma clock."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, y, ad):
        velocity, hidden, labels = self.model(x, 1-t, y, ad=ad)
        return -velocity, hidden, labels


def make_loss():
    loss, _, _ = upstream()
    return loss.SRALoss(prediction='v', path_type='linear', weighting='uniform',
        block_out_s=3, block_out_t=8, t_max=.2, loss_type='sml1')


def optimizer(model):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
        lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False)


def update(model, teacher, opt, batches, arm):
    """One global-batch update; both arms consume the same loss RNG draws.

    Baseline computes the unused teacher/head diagnostic but never multiplies
    it by zero in backward: unused head gradients and Adam states stay absent.
    This makes the baseline objective pure FM without changing draw order.
    """
    if arm not in ('baseline', 'sra') or not batches:
        raise ValueError('Invalid arm or empty accumulation')
    model.train()
    teacher.eval().requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    criterion = make_loss()
    total_fm = total_aux = 0.
    count = sum(len(x) for x, _ in batches)
    for x, y in batches:
        fm, aux = criterion(ReferenceClock(model), x, ReferenceClock(teacher), y)
        fm = fm.mean()
        loss = fm if arm == 'baseline' else fm+.2*aux
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(aux)):
            raise FloatingPointError('Nonfinite native SRA loss')
        (loss*(len(x)/count)).backward()
        total_fm += float(fm.detach())*len(x)/count
        total_aux += float(aux.detach())*len(x)/count
    head_has_grad = any(p.grad is not None for p in model.ap_head.parameters())
    if head_has_grad != (arm == 'sra'):
        raise RuntimeError('Unexpected auxiliary-head gradient path')
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError('Teacher received gradients')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    upstream()[2](teacher, model, decay=.9999)
    return dict(fm=total_fm, alignment=total_aux,
        objective=total_fm+(.2*total_aux if arm == 'sra' else 0.),
        preclip_grad_norm=float(norm), head_has_grad=head_has_grad,
        teacher_gradients_absent=True)


def save_torch(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)


def verified_training(folder, protocol):
    folder = Path(folder)
    done_path = folder/'TRAIN_DONE.json'
    if not done_path.exists():
        return None
    done = json.loads(done_path.read_text())
    if done['signature'] != signature(protocol):
        raise ValueError('Training DONE belongs to another protocol')
    metadata = json.loads((folder/'metadata.json').read_text())
    if metadata['signature'] != done['signature'] or metadata['protocol'] != protocol:
        raise ValueError('Training metadata changed')
    for name, digest in done['files'].items():
        if sha256(folder/name) != digest:
            raise ValueError('Completed training artifact changed: '+name)
    return done


def train(root, run, cfg, arm, arrays, train_rows, device='cuda'):
    root, run = Path(root), Path(run)
    protocol = dict(workflow=signature(cfg), arm=arm, steps=1000,
        auxiliary_weight=.2 if arm == 'sra' else 0.)
    folder = run/'train'/arm
    folder.mkdir(parents=True, exist_ok=True)
    if verified_training(folder, protocol):
        print('[skip] verified training', arm, flush=True)
        return
    sig = signature(protocol)
    model, teacher, receipt = initialize(root/cfg['initial_checkpoint'], device)
    metadata = dict(signature=sig, protocol=protocol, initialization=receipt)
    meta_path = folder/'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Training initialization/metadata changed')
    atomic_json(meta_path, metadata)
    opt = optimizer(model)
    sampler = legacy.ShuffledMemmapSampler(len(train_rows), cfg['seed'])
    latest = folder/'latest.pt'
    step = 0
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        if saved['signature'] != sig or saved['initialization'] != receipt:
            raise ValueError('Invalid resume identity')
        model.load_state_dict(saved['model'], strict=True)
        teacher.load_state_dict(saved['ema'], strict=True)
        opt.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        legacy.restore_rng_state(saved['rng'])
        step = saved['step']
        del saved
        if not 0 < step <= 1000:
            raise ValueError('Invalid resume step')
        print('[resume]', arm, step, flush=True)
    logs = folder/'records'
    logs.mkdir(exist_ok=True)
    start = time.monotonic()
    with attention_context(device):
        while step < 1000:
            # Global batch 256, fixed microbatch8/accum32 on a single A100.
            ids = train_rows[sampler.next_indices(256)]
            batches = []
            for offset in range(0, 256, 8):
                rows = ids[offset:offset+8]
                x = torch.from_numpy(np.array(arrays['latents'][rows], copy=True)).to(device=device, dtype=torch.float32)
                y = torch.from_numpy(np.array(arrays['labels'][rows], copy=True)).to(device=device, dtype=torch.long)
                batches.append((x, y))
            values = update(model, teacher, opt, batches, arm)
            step += 1
            if step == 1 or step % 10 == 0:
                atomic_json(logs/f'step_{step:06d}.json', dict(step=step,
                    signature=sig, **values, elapsed_current_session=time.monotonic()-start))
            if step == 1 or step % 100 == 0:
                save_torch(latest, dict(step=step, signature=sig, initialization=receipt,
                    model=model.state_dict(), ema=teacher.state_dict(), optimizer=opt.state_dict(),
                    sampler=sampler.state_dict(), rng=legacy.capture_rng_state()))
                print('[train]', arm, step, values, flush=True)
    save_torch(folder/'checkpoint_final.pt', dict(step=1000, signature=sig,
        model=model.state_dict(), ema=teacher.state_dict()))
    files = ['metadata.json', 'checkpoint_final.pt', 'latest.pt']
    files += [p.relative_to(folder).as_posix() for p in sorted(logs.glob('*.json'))]
    atomic_json(folder/'TRAIN_DONE.json', dict(signature=sig, step=1000,
        files={name:sha256(folder/name) for name in files}))
    print('[done] training', arm, flush=True)
