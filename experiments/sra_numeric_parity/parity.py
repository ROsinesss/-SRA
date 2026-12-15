"""Numerical SRA oracle tests, not a generation/training benchmark.

The oracle is unmodified upstream SRALoss + SiT + AST-extracted update_ema.
The candidate uses the existing project DiT, SRA head, hooks, loss and EMA.
Time reversal is an explicit interface wrapper, never a hidden weight change.
"""
from __future__ import annotations
import ast
from collections import OrderedDict
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from models.dit import DiT
from scripts.places365_official_sit import sra_pilot as legacy

ATOL, RTOL = 2e-6, 2e-4
UPDATE_ATOL, UPDATE_RTOL = 2e-6, 2e-3


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()


def upstream():
    origin = json.loads((HERE/'vendor/ORIGIN.json').read_text())
    for name, value in origin['sha256'].items():
        if digest(HERE/'vendor'/name) != value:
            raise ValueError('Pinned official source changed: '+name)
    def load(name):
        spec = importlib.util.spec_from_file_location('sra_oracle_'+name, HERE/'vendor'/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    loss, sit = load('loss'), load('sit')
    # Do NOT import/launch train.py (accelerate, VAE, network and dataset side effects).
    tree = ast.parse((HERE/'vendor/train.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'update_ema')
    namespace = dict(torch=torch, OrderedDict=OrderedDict)
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<pinned official update_ema>', 'exec'), namespace)
    return loss, sit, namespace['update_ema'], origin


def velocity_rows(tensor, channels):
    """Final layer is [patch_position, output_channel, ...], NOT two row halves."""
    return tensor.reshape(4, channels, *tensor.shape[1:])[:, :4].reshape(16, *tensor.shape[1:])


def expand_velocity(tensor, channels):
    result = tensor.new_zeros(4, channels, *tensor.shape[1:])
    result[:, :4] = tensor.reshape(4, 4, *tensor.shape[1:])
    return result.reshape(4*channels, *tensor.shape[1:])


def canonical(name, value, channels):
    if value is None:
        return None
    if name in ('final_layer.linear.weight', 'final_layer.linear.bias'):
        return velocity_rows(value, channels)
    return value


def parameters(model, head=None):
    result = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if head is not None:
        result.update({'ap_head.'+n:p for n,p in head.named_parameters()})
    return result


def snapshot(values, channels, gradients=False):
    return {n:None if (p.grad if gradients else p) is None else
            canonical(n, p.grad if gradients else p, channels).detach().cpu().clone()
            for n,p in values.items()}


def model_state(model, head=None, channels=4):
    values = dict(model.state_dict())
    if head is not None:
        values.update({'ap_head.'+n:p for n,p in head.state_dict().items()})
    return {n:canonical(n,v,channels).detach().cpu().clone() for n,v in values.items()}


class Checks:
    def __init__(self):
        self.rows = []

    def tensor(self, name, a, b, atol=ATOL, rtol=RTOL):
        if a is None or b is None:
            row = dict(name=name, passed=a is None and b is None, max_abs=0., relative_l2=0., kind='None-gradient')
        elif a.shape != b.shape:
            row = dict(name=name, passed=False, shape_a=list(a.shape), shape_b=list(b.shape), max_abs=None)
        else:
            a,b = a.detach().cpu(),b.detach().cpu()
            d = a.double()-b.double()
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            row = dict(name=name, passed=finite and bool(torch.allclose(a,b,atol=atol,rtol=rtol)),
                max_abs=(float(d.abs().max()) if d.numel() else 0.) if finite else None,
                relative_l2=float(d.norm()/a.double().norm().clamp_min(1e-12)) if finite else None, atol=atol, rtol=rtol)
        self.rows.append(row)
        return row['passed']

    def maps(self, prefix, a, b, **kwargs):
        if set(a) != set(b):
            self.rows.append(dict(name=prefix+'.keys',passed=False,only_a=sorted(set(a)-set(b)),only_b=sorted(set(b)-set(a))))
            return
        for name in sorted(a):
            self.tensor(prefix+'.'+name,a[name],b[name],**kwargs)

    def result(self):
        bad = [r for r in self.rows if not r['passed']]
        worst = sorted(self.rows, key=lambda r:r.get('max_abs') or 0., reverse=True)[:12]
        return dict(status='MATCH' if not bad else 'MISMATCH',checks=len(self.rows),failed=len(bad),
                    failures=bad,worst_absolute_errors=worst)


@contextmanager
def fixed_draws(fixture):
    """Replace only the oracle's exogenous draws + CFG uniforms; no other randomness.

    Both paths use the same controlled draws. Counts catch upstream API changes.
    Candidate teacher_time still runs the real legacy function with its own RNG.
    """
    original_rand = torch.rand
    original_like = torch.rand_like
    original_noise = torch.randn_like
    count = dict(time=0, delta=0, noise=0, labels=0)
    batch = len(fixture['x'])
    def rand(*args, **kwargs):
        shape = tuple(args[0]) if len(args)==1 and isinstance(args[0],(tuple,list,torch.Size)) else tuple(args)
        if shape == (batch,1,1,1) and 'generator' not in kwargs:
            count['time'] += 1
            return fixture['sigma'].detach().cpu().reshape(shape).clone()
        if shape == (batch,) and 'generator' not in kwargs:
            count['labels'] += 1
            return fixture['drop'].to(device=kwargs.get('device','cpu')).clone()
        return original_rand(*args,**kwargs)
    def rand_like(value, **kwargs):
        if value.shape == (batch,1,1,1):
            count['delta'] += 1
            return fixture['uniform'].detach().cpu().reshape_as(value).to(value).clone()
        return original_like(value,**kwargs)
    def randn_like(value, **kwargs):
        if value.shape == fixture['x'].shape:
            count['noise'] += 1
            return fixture['noise'].to(value).clone()
        return original_noise(value,**kwargs)
    with patch.object(torch,'rand',side_effect=rand),patch.object(torch,'rand_like',side_effect=rand_like),patch.object(torch,'randn_like',side_effect=randn_like):
        yield count


class ReferenceClock(torch.nn.Module):
    """sigma=1-r, v_sigma=-v_r: same weights/function in reversed coordinates.

    Unchanged SRALoss calls this wrapper. Underlying official SiT still executes
    every block, class dropout, head and output projection itself.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self,x,t,y,ad):
        pred,feature,labels = self.model(x,1-t,y,ad=ad)
        return -pred,feature,labels


class Trace:
    def __init__(self,model,head=None,capture_head=True):
        self.values,self.handles = {},[]
        def hook(name):
            return lambda _m,_args,out:self.values.__setitem__(name,out.detach().cpu().clone())
        for k in (2,7):
            self.handles.append(model.blocks[k].register_forward_hook(hook('h'+str(k))))
        self.handles.append(model.y_embedder.embedding_table.register_forward_pre_hook(
            lambda _m,args:self.values.__setitem__('labels',args[0].detach().cpu().clone())))
        self.handles.append(model.t_embedder.register_forward_pre_hook(
            lambda _m,args:self.values.__setitem__('model_time',args[0].detach().cpu().clone())))
        self.handles.append(model.x_embedder.register_forward_pre_hook(
            lambda _m,args:self.values.__setitem__('input',args[0].detach().cpu().clone())))
        self.handles.append(model.register_forward_hook(
            lambda _m,_args,out:self.values.__setitem__('velocity',out[0][:,:4].detach().cpu().clone())))
        if capture_head:
            self.handles.append((model.ap_head if head is None else head).register_forward_hook(hook('projected')))

    def close(self):
        for h in self.handles:
            h.remove()


def port_loss(model,teacher,head,fixture,mutation=None):
    """The original sra_pilot.py loop, using its actual four helper functions."""
    x,noise,y = fixture['x'],fixture['noise'],fixture['y']
    r = 1-fixture['sigma']
    xt = (1-r[:,None,None,None])*noise+r[:,None,None,None]*x
    pred,hidden,actual = legacy.student_forward(model,xt,r,y)
    if mutation == 'student_layer':
        _, hidden = legacy.guide.forward_features(model,xt,r,actual,(3,))
        source = hidden[3]
    else:
        source = hidden[2]
    generator = torch.Generator(device=x.device).manual_seed(fixture['delta_seed'])
    tt = legacy.teacher_time(r,generator)
    if mutation == 'time':
        tt = (r-.2*fixture['uniform']).clamp(0,1)
    teacher_noise = -noise if mutation == 'noise' else noise
    tx = (1-tt[:,None,None,None])*teacher_noise+tt[:,None,None,None]*x
    teacher_labels = y if mutation == 'labels' else actual
    with torch.no_grad():
        _,ht = legacy.guide.forward_features(teacher,tx,tt,teacher_labels,(7,))
    projected = head(source.float())
    aux = legacy.alignment_loss(projected,ht[7])
    if mutation == 'beta':
        aux = F.smooth_l1_loss(projected.float(),ht[7].detach().float(),beta=.5)
    fm = F.mse_loss(pred.float(),(x-noise).float())
    return fm,aux


def fixtures(device,size,batch=4,accum=2):
    result = []
    for k in range(accum):
        generator = torch.Generator(device=device).manual_seed(15000+k)
        x = torch.randn(batch,4,size,size,device=device,generator=generator)
        noise = torch.randn(x.shape,device=device,generator=generator)
        sigma = torch.tensor([.015625,.25,.625,.9375][:batch],device=device)
        seed = 810000+k
        uniform = torch.rand(batch,device=device,generator=torch.Generator(device=device).manual_seed(seed))
        result.append(dict(x=x,noise=noise,y=torch.arange(batch,device=device)%3,sigma=sigma,
            uniform=uniform,drop=torch.tensor([.01,.7,.02,.8][:batch],device=device),delta_seed=seed))
    return result


def mapped_initialization(official,local,head):
    """Map 8-channel project output to official four-channel velocity projection."""
    state = official.state_dict()
    source = local.state_dict()
    for name in list(state):
        if name.startswith('ap_head.'):
            state[name] = head.state_dict()[name[len('ap_head.'):]].detach().clone()
        else:
            state[name] = canonical(name,source[name],local.out_channels).detach().clone()
    official.load_state_dict(state,strict=True)


def build_pair(sit,device,full=False,checkpoint=None):
    torch.manual_seed(101)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(101)
    dim,size,heads = (768,32,12) if full else (32,8,4)
    local = DiT(input_size=size,patch_size=2,in_channels=4,hidden_size=dim,depth=12,
                num_heads=heads,num_classes=365 if full else 3,class_dropout_prob=.1,learn_sigma=True)
    if full:
        if checkpoint is None or not Path(checkpoint).is_file():
            raise FileNotFoundError('Full check requires existing pretrained checkpoint; no fallback')
        info = legacy.base.legacy.load_init_checkpoint(local,str(checkpoint),torch.device('cpu'),365,True)
        if info['missing_keys'] != ['y_embedder.embedding_table.weight'] or info['unexpected_keys']:
            raise ValueError('Unexpected initialization mapping')
    else:
        # AdaLN-Zero alone makes trivial blocks; activate all 12 for a real test.
        with torch.no_grad():
            for b in local.blocks:
                b.adaLN_modulation[-1].weight.normal_(std=.02)
                b.adaLN_modulation[-1].bias.normal_(std=.02)
            local.final_layer.adaLN_modulation[-1].weight.normal_(std=.02)
            local.final_layer.linear.weight.normal_(std=.02)
            local.final_layer.linear.bias.normal_(std=.02)
        info = dict(kind='nondegenerate synthetic 12-block fixture, not generation training')
    head = legacy.SimpleHead(dim)
    official = sit.SiT(input_size=size,patch_size=2,in_channels=4,hidden_size=dim,decoder_hidden_size=dim,
        depth=12,num_heads=heads,num_classes=365 if full else 3,class_dropout_prob=.1,qk_norm=False,fused_attn=True)
    mapped_initialization(official,local,head)
    local,head,official = local.to(device),head.to(device),official.to(device)
    teacher = copy.deepcopy(local).eval().requires_grad_(False)
    oracle_teacher = copy.deepcopy(official).eval().requires_grad_(False)
    return official,oracle_teacher,local,teacher,head,info


def execute(model,teacher,head,optimizer,panel,loss_module,official_ema,recipe,reference=False,mutation=None):
    model.train(); teacher.eval(); optimizer.zero_grad(set_to_none=True)
    channels = 4 if reference else model.out_channels
    params = parameters(model,head)
    before = snapshot(params,channels)
    traces,losses,components = {},[],{}
    selected = ['x_embedder.proj.weight','t_embedder.mlp.0.weight','blocks.2.adaLN_modulation.1.weight',
                'blocks.7.attn.qkv.weight','final_layer.linear.weight','ap_head.linear1.weight']
    for micro,fixture in enumerate(panel):
        st,tt = Trace(model,head),Trace(teacher,capture_head=False)
        try:
            with fixed_draws(fixture) as draws:
                if reference:
                    fn = loss_module.SRALoss(block_out_s=3,block_out_t=8,t_max=.2,loss_type='sml1')
                    gen,aux = fn(ReferenceClock(model),fixture['x'],ReferenceClock(teacher),fixture['y'])
                    fm = gen.mean()
                    if draws != dict(time=1,delta=1,noise=1,labels=1):
                        raise ValueError('Official random draw API changed: '+str(draws))
                else:
                    fm,aux = port_loss(model,teacher,head,fixture,mutation)
                    if mutation is None and draws != dict(time=0,delta=0,noise=0,labels=1):
                        raise ValueError('Candidate random draw API changed: '+str(draws))
            if not torch.isfinite(fm+aux):
                raise FloatingPointError('Nonfinite SRA objective')
            if micro == 0:
                for name,loss in (('fm',fm),('aux_weighted',.2*aux)):
                    grad = torch.autograd.grad(loss,[params[n] for n in selected],retain_graph=True,allow_unused=True)
                    components[name] = {n:None if v is None else canonical(n,v,channels).detach().cpu().clone()
                                        for n,v in zip(selected,grad)}
            ((fm+.2*aux)/len(panel)).backward()
            losses.append(torch.tensor([float(fm.detach()),float(aux.detach()),float((fm+.2*aux).detach())]))
            for prefix,trace in (('student',st),('teacher',tt)):
                traces.update({f'micro{micro}.{prefix}.{k}':v for k,v in trace.values.items() if not (prefix=='teacher' and k=='projected')})
        finally:
            st.close(); tt.close()
    if any(p.grad is not None for p in teacher.parameters()):
        raise ValueError('Gradient entered teacher')
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params.values()):
        raise FloatingPointError('Nonfinite gradient')
    joint = snapshot(params,channels,gradients=True)
    if joint['ap_head.linear1.weight'] is None or joint['ap_head.linear1.weight'].norm()==0:
        raise ValueError('Vacuous projector gradient')
    if joint['x_embedder.proj.weight'] is None or joint['x_embedder.proj.weight'].norm()==0:
        raise ValueError('Vacuous backbone gradient')
    unused_norm = 0.
    if not reference:
        for n in ('final_layer.linear.weight','final_layer.linear.bias'):
            g = params[n].grad.reshape(4,channels,*params[n].shape[1:])[:,4:]
            unused_norm += float(g.norm())
        if unused_norm != 0:
            raise ValueError('Gradient entered unused variance output channels')
    if recipe['clip'] is not None:
        norm = torch.nn.utils.clip_grad_norm_([params[n] for n in sorted(params)],recipe['clip'],foreach=False)
    else:
        norm = torch.stack([p.grad.detach().float().norm().square() for p in params.values() if p.grad is not None]).sum().sqrt()
    clipped = snapshot(params,channels,gradients=True)
    optimizer.step()
    after = snapshot(params,channels)
    delta = {n:after[n]-before[n] for n in after}
    moments = {}
    for n,p in params.items():
        for key,value in optimizer.state[p].items():
            moments[n+'.'+key] = (canonical(n,value,channels) if value.ndim else value).detach().cpu().clone()
    if reference:
        official_ema(teacher,model,decay=.9999)
    else:
        legacy.update_teacher(teacher,model,.9999)
    ema = model_state(teacher,channels=channels)
    # EMA head is unused by eval-mode teacher and absent from the legacy teacher.
    ema = {n:v for n,v in ema.items() if not n.startswith('ap_head.')}
    return dict(traces=traces,losses={str(i):x for i,x in enumerate(losses)},components=components,
        joint=joint,clipped=clipped,after=after,delta=delta,moments=moments,ema=ema,
        global_grad_norm=torch.as_tensor(float(norm)),unused_velocity_tail_grad_norm=unused_norm)


def compare(a,b):
    checks = Checks()
    for key in ('traces','losses','joint','clipped','after','moments','ema'):
        checks.maps(key,a[key],b[key])
    checks.maps('update_delta',a['delta'],b['delta'],atol=UPDATE_ATOL,rtol=UPDATE_RTOL)
    for name in a['components']:
        checks.maps('component.'+name,a['components'][name],b['components'][name])
    checks.tensor('global_grad_norm',a['global_grad_norm'],b['global_grad_norm'])
    return checks.result()


def ema_probe(sit,official_ema):
    """Large separated FP64 parameter fixture makes EMA innovation observable.

    In the real first steps, (1-.9999)*student_delta can be below FP32 ULP.
    Comparing only final teacher weights with a generic tolerance misses a no-op.
    This probe calls both REAL updater functions and compares the increments.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4001)
        ref_student=sit.SimpleHead(8,8).double()
        port_student=legacy.SimpleHead(8).double()
        port_student.load_state_dict(ref_student.state_dict(),strict=True)
    ref_teacher=copy.deepcopy(ref_student).requires_grad_(False)
    port_teacher=copy.deepcopy(port_student).requires_grad_(False)
    before={n:p.detach().clone() for n,p in ref_teacher.named_parameters()}
    with torch.no_grad():
        for model in (ref_student,port_student):
            for index,value in enumerate(model.parameters()):value.add_(.125*(index+1))
    official_ema(ref_teacher,ref_student,decay=.9999)
    legacy.update_teacher(port_teacher,port_student,.9999)
    reference={n:p.detach()-before[n] for n,p in ref_teacher.named_parameters()}
    actual={n:p.detach()-before[n] for n,p in port_teacher.named_parameters()}
    checks=Checks()
    checks.maps('EMA_FP64_increment',reference,actual,atol=1e-12,rtol=1e-9)
    if min(float(v.abs().min()) for v in reference.values())<1e-6:
        raise ValueError('Vacuous EMA probe')
    controls=[]
    for name,decay in (('no_op',None),('wrong_decay',.999)):
        candidate=copy.deepcopy(port_teacher)
        candidate.load_state_dict(before,strict=True)
        if decay is not None:
            legacy.update_teacher(candidate,port_student,decay)
        delta={n:p.detach()-before[n] for n,p in candidate.named_parameters()}
        c=Checks();c.maps(name,reference,delta,atol=1e-12,rtol=1e-9)
        controls.append(dict(mutation=name,detected=c.result()['status']=='MISMATCH'))
    result=checks.result()
    result['negative_controls']=controls
    result['reference_min_abs_increment']=min(float(v.abs().min()) for v in reference.values())
    if not all(c['detected'] for c in controls):result['status']='MISMATCH'
    return result


def run_case(full=False,device='cpu',checkpoint=None,recipe=None,rounds=2,negative_controls=False):
    loss,sit,ema,origin = upstream()
    ema_verification=ema_probe(sit,ema)
    recipe = recipe or dict(name='original_early_stage',lr=1e-4,clip=1.)
    official,ot,local,lt,head,info = build_pair(sit,device,full,checkpoint)
    initial = Checks()
    initial.maps('initial',model_state(official),model_state(local,head,local.out_channels),atol=0,rtol=0)
    panel = fixtures(device,32 if full else 8,batch=2 if full else 4,accum=2)
    ref_opt = torch.optim.AdamW([p for p in official.parameters() if p.requires_grad],lr=recipe['lr'],weight_decay=0,foreach=False)
    port_opt = torch.optim.AdamW(list(local.parameters())+list(head.parameters()),lr=recipe['lr'],weight_decay=0,foreach=False)
    results = []
    # All updates live in RAM only. No checkpoint is ever overwritten or saved.
    for step in range(1,rounds+1):
        a = execute(official,ot,None,ref_opt,panel,loss,ema,recipe,reference=True)
        b = execute(local,lt,head,port_opt,panel,loss,ema,recipe)
        row = compare(a,b)
        row.update(step=step,reference_losses=[v.tolist() for v in a['losses'].values()],
                   candidate_losses=[v.tolist() for v in b['losses'].values()],teacher_gradients_absent=True,
                   unused_output_gradient_norm=b['unused_velocity_tail_grad_norm'])
        results.append(row)
        print('[parity]', 'full' if full else 'tiny',recipe['name'],'step',step,row['status'],'failed',row['failed'],flush=True)
        del a,b
    controls = []
    if negative_controls:
        for mutation in ('time','noise','labels','beta','student_layer'):
            # Fresh common weights each time: controls are not confounded by update history.
            pair = build_pair(sit,device,False)
            ro,rt,pm,pt,ph,_ = pair
            r_opt = torch.optim.AdamW(parameters(ro).values(),lr=recipe['lr'],weight_decay=0,foreach=False)
            p_opt = torch.optim.AdamW(parameters(pm,ph).values(),lr=recipe['lr'],weight_decay=0,foreach=False)
            a = execute(ro,rt,None,r_opt,panel,loss,ema,recipe,reference=True)
            b = execute(pm,pt,ph,p_opt,panel,loss,ema,recipe,mutation=mutation)
            result = compare(a,b)
            controls.append(dict(mutation=mutation,detected=result['status']=='MISMATCH',
                failed_checks=result['failed'],first_failures=[r['name'] for r in result['failures'][:8]]))
            print('[negative control]',mutation,'detected=',controls[-1]['detected'],flush=True)
            del pair,ro,rt,pm,pt,ph,r_opt,p_opt,a,b
    good = ema_verification['status']=='MATCH' and initial.result()['status']=='MATCH' and all(r['status']=='MATCH' for r in results) and all(c['detected'] for c in controls)
    return dict(status='MATCH' if good else 'MISMATCH',full=full,recipe=recipe,initialization=info,
        initial_mapping=initial.result(),rounds=results,negative_controls=controls,ema_probe=ema_verification,upstream_commit=origin['commit'],
        scope='Loss/gradient/Adam/EMA parity after explicit time-coordinate and output-channel mapping; no FID or training-benefit claim')
