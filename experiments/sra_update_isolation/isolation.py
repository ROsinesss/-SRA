"""One-update isolation; never edits the legacy training implementation."""
import gc
from unittest.mock import patch
import torch
from torch.nn import functional as F
from experiments.sra_numeric_parity import parity as p
from experiments.sra_numeric_parity_v2 import diagnostics as d


def checks_result(checks):
    result = checks.result()
    result['rows'] = checks.rows
    result['bit_identical'] = result['status']=='MATCH' and all(
        row.get('max_abs') == 0 for row in checks.rows)
    return result


def actual_update_comparison(a, b):
    checks = d.DetailedChecks()
    # Reuse v1's comparison rules, retaining every small nonzero difference.
    with patch.object(p, 'Checks', lambda:checks):
        p.compare(a, b)
    result = checks_result(checks)
    result['nonidentical_by_category'] = {}
    for row in checks.rows:
        if row.get('max_abs'):
            category = row['name'].split('.')[0]
            result['nonidentical_by_category'][category] = result['nonidentical_by_category'].get(category, 0)+1
    return result


@torch.no_grad()
def load_common(model, state, head=None):
    """Copy ALL common state, including position buffers and the auxiliary head."""
    for name, value in model.state_dict().items():
        if name.startswith('ap_head.') and name not in state:
            continue  # eval teacher never uses this head
        if name not in state:
            raise ValueError('Missing common state: '+name)
        source = state[name].to(value)
        if name in ('final_layer.linear.weight', 'final_layer.linear.bias'):
            value.reshape(4, model.out_channels, *value.shape[1:])[:, :4].copy_(source.reshape(4, 4, *source.shape[1:]))
        else:
            value.copy_(source)
    if head is not None:
        for name, value in head.state_dict().items():
            value.copy_(state['ap_head.'+name].to(value))


def common_state_check(reference, candidate, head=None, teacher=False):
    a = p.model_state(reference)
    b = p.model_state(candidate, head, candidate.out_channels)
    if teacher:
        a = {n:v for n,v in a.items() if not n.startswith('ap_head.')}
        b = {n:v for n,v in b.items() if not n.startswith('ap_head.')}
    c = d.DetailedChecks()
    c.maps('common_state', a, b, atol=0, rtol=0)
    return checks_result(c)


def replay(pair, panel, loss, sit):
    official, ot, local, lt, head = pair[:5]
    rows = [d.forward_pair(official, ot, local, lt, head, f, loss, True, True, sit) for f in panel]
    exact = all(s.get('max_abs') == 0 and s['passed'] for row in rows
                for side in ('student', 'teacher') for s in row[side]['stages'])
    return dict(bit_identical_activations=exact, microbatches=rows,
                note='Activation exactness excludes scalar FM reduction; its values use original tolerances')


def adam_common_gradient(initial, gradient, channels, tail, device, recipe):
    """Real AdamW, one tensor at a time; optimizer states do not couple tensors.

    The SAME actual reference clipped gradient is replayed twice. The second
    step has nonzero moments. This is not two independent training steps.
    """
    checks = d.DetailedChecks()
    active = 0
    nonzero_second_moments = 0
    for name in sorted(gradient):
        g = gradient[name]
        if g is None:
            continue
        before = initial[name].to(device)
        ref = torch.nn.Parameter(before.clone())
        if name in tail:
            candidate_value = tail[name].to(device).clone()
            candidate_value.reshape(4, channels, *candidate_value.shape[1:])[:, :4].copy_(before.reshape(4, 4, *before.shape[1:]))
        else:
            candidate_value = before.clone()
        candidate = torch.nn.Parameter(candidate_value)
        optimizers = [torch.optim.AdamW([value], lr=recipe['lr'], weight_decay=0, foreach=False)
                      for value in (ref, candidate)]
        ref_gradient = g.to(device)
        candidate_gradient = p.expand_velocity(ref_gradient, channels) if name in tail else ref_gradient.clone()
        for step in (1, 2):
            prior = [value.detach().clone() for value in (ref, candidate)]
            for value, grad, optimizer in zip((ref, candidate), (ref_gradient, candidate_gradient), optimizers):
                value.grad = grad.clone()
                optimizer.step()
            prefix = 'adam.step'+str(step)+'.'+name
            checks.tensor(prefix+'.parameter', ref, p.canonical(name, candidate, channels))
            checks.tensor(prefix+'.delta', ref-prior[0], p.canonical(name, candidate-prior[1], channels),
                          atol=p.UPDATE_ATOL, rtol=p.UPDATE_RTOL)
            for key in ('exp_avg', 'exp_avg_sq', 'step'):
                a, b = optimizers[0].state[ref][key], optimizers[1].state[candidate][key]
                checks.tensor(prefix+'.'+key, a, p.canonical(name, b, channels) if b.ndim else b)
            if step == 2 and optimizers[0].state[ref]['exp_avg'].count_nonzero():
                nonzero_second_moments += 1
        active += 1
    if not active or not nonzero_second_moments:
        raise ValueError('Vacuous Adam isolation')
    result = checks_result(checks)
    result.update(active_parameters=active, nonzero_second_moment_parameters=nonzero_second_moments,
        common_gradient='actual reference first-update post-clip gradient, replayed twice',
        clipping='already applied once on reference; not recomputed independently',
        scope='Exact actual AdamW settings; per-tensor states independent because foreach=False')
    return result


def reduction_probe(prediction, target, device):
    results = {}
    for dtype in (torch.float32, torch.float64):
        a = prediction.to(device=device, dtype=dtype).detach().requires_grad_(True)
        b = a.detach().clone().requires_grad_(True)
        y = target.to(a)
        # Official reversed-coordinate residual: (-prediction)-(-target).
        la = (((-a)-(-y)).square()).mean(dim=(1, 2, 3)).mean()
        lb = F.mse_loss(b, y)
        ga, = torch.autograd.grad(la, a)
        gb, = torch.autograd.grad(lb, b)
        c = d.DetailedChecks()
        tol = dict(atol=1e-12, rtol=1e-9) if dtype==torch.float64 else {}
        c.tensor('fm.value', la, lb, **tol)
        c.tensor('fm.output_gradient', ga, gb, **tol)
        results[str(dtype)] = checks_result(c)
    return results


def linear_shape_probe(hidden, weight, bias, device):
    results = {}
    for dtype in (torch.float32, torch.float64):
        h = hidden.to(device=device, dtype=dtype)
        w, b = weight.to(h), bias.to(h)
        generator = torch.Generator(device='cpu').manual_seed(44591)
        cotangent = (torch.randn(*h.shape[:-1], 16, generator=generator)*.001).to(h)
        inputs, weights, biases, outputs, grads = [], [], [], [], []
        for channels in (4, 8):
            hx = h.detach().clone().requires_grad_(True)
            wx = (w.clone() if channels==4 else p.expand_velocity(w, 8)).detach().requires_grad_(True)
            bx = (b.clone() if channels==4 else p.expand_velocity(b, 8)).detach().requires_grad_(True)
            out = F.linear(hx, wx, bx)
            selected = out.reshape(*out.shape[:-1], 4, channels)[..., :4].reshape(*out.shape[:-1], 16)
            grad = torch.autograd.grad((selected*cotangent).sum(), (hx, wx, bx))
            inputs.append(hx); weights.append(wx); biases.append(bx); outputs.append(selected); grads.append(grad)
        c = d.DetailedChecks()
        tol = dict(atol=1e-12, rtol=1e-9) if dtype==torch.float64 else {}
        c.tensor('linear.output', outputs[0], outputs[1], **tol)
        c.tensor('linear.hidden_gradient', grads[0][0], grads[1][0], **tol)
        c.tensor('linear.weight_gradient', grads[0][1], p.velocity_rows(grads[1][1], 8), **tol)
        c.tensor('linear.bias_gradient', grads[0][2], p.velocity_rows(grads[1][2], 8), **tol)
        unused = float(grads[1][1].reshape(4, 8, *w.shape[1:])[:, 4:].abs().max())
        unused_bias = float(grads[1][2].reshape(4, 8)[:, 4:].abs().max())
        negative = d.DetailedChecks()
        negative.tensor('wrong_cotangent_sign', grads[0][0], -grads[0][0])
        results[str(dtype)] = dict(**checks_result(c), unused_weight_gradient_max=unused,
                                  unused_bias_gradient_max=unused_bias,
                                  wrong_cotangent_detected=negative.result()['status']=='MISMATCH')
    return results


@torch.no_grad()
def matched_candidate_ema(teacher, student, decay=.9999):
    """Counterfactual only: both arithmetic and fixed-position treatment matched."""
    student_parameters = dict(student.named_parameters())
    for name, value in teacher.named_parameters():
        value.mul_(decay).add_(student_parameters[name].detach(), alpha=1-decay)
    student_buffers = dict(student.named_buffers())
    for name, value in teacher.named_buffers():
        if name == 'pos_embed':
            value.mul_(decay).add_(student_buffers[name], alpha=1-decay)
        else:
            value.copy_(student_buffers[name])


def ema_checks(official, candidate):
    a = {n:v for n,v in p.model_state(official).items() if not n.startswith('ap_head.')}
    b = p.model_state(candidate, channels=candidate.out_channels)
    parameters, position = d.DetailedChecks(), d.DetailedChecks()
    for name in a:
        (position if name=='pos_embed' else parameters).tensor(name, a[name], b[name])
    return dict(parameters=checks_result(parameters), position=checks_result(position))


def run_case(full=False, device='cpu', checkpoint=None, recipe=None):
    recipe = recipe or dict(name='official_early_stage', lr=1e-4, clip=1.)
    loss, sit, official_ema, origin = p.upstream()
    pair = p.build_pair(sit, device, full, checkpoint)
    official, ot, local, lt, head, info = pair
    initial = p.model_state(official)
    tail = {n:v.detach().cpu().clone() for n,v in local.state_dict().items()
            if n in ('final_layer.linear.weight', 'final_layer.linear.bias')}
    panel = d.covered_fixtures(device, 32 if full else 8, batch=2 if full else 4, accum=2)
    before_check = common_state_check(official, local, head)
    if not before_check['bit_identical']:
        raise ValueError('Initial common state differs')
    hidden = []
    def capture(_module, args):
        if not hidden:
            hidden.append(args[0].detach().cpu().clone())
    handle = official.final_layer.linear.register_forward_pre_hook(capture)
    ref_optimizer = torch.optim.AdamW(p.parameters(official).values(), lr=recipe['lr'], weight_decay=0, foreach=False)
    port_optimizer = torch.optim.AdamW(p.parameters(local, head).values(), lr=recipe['lr'], weight_decay=0, foreach=False)
    try:
        with d.official_frequency(local, sit, True), d.official_frequency(lt, sit, True), \
             patch.object(p, 'port_loss', d.compatible_port_loss), patch.object(p, 'Trace', d.DetailedTrace), \
             patch.object(p, 'Checks', d.DetailedChecks):
            a = p.execute(official, ot, None, ref_optimizer, panel, loss, official_ema, recipe, reference=True)
            b = p.execute(local, lt, head, port_optimizer, panel, loss, official_ema, recipe)
    finally:
        handle.remove()
    actual_step = actual_update_comparison(a, b)
    print('[isolate]', 'full' if full else 'tiny', recipe['name'], 'actual_first_update', actual_step['status'], flush=True)
    original_replay = replay(pair, panel, loss, sit)
    actual_prediction = a['traces']['micro0.student.velocity']
    target = (panel[0]['x']-panel[0]['noise']).detach().cpu()
    fm = reduction_probe(actual_prediction, target, device)
    linear = linear_shape_probe(hidden[0], initial['final_layer.linear.weight'], initial['final_layer.linear.bias'], device)
    adam = adam_common_gradient(initial, a['clipped'], local.out_channels, tail, device, recipe)
    print('[isolate] common_gradient_Adam', adam['status'], 'bit_identical', adam['bit_identical'], flush=True)

    post_student = dict(initial, **a['after'])
    # First intervention: common student + head, independent actual teachers.
    load_common(local, post_student, head)
    common_student = common_state_check(official, local, head)
    student_synced_replay = replay(pair, panel, loss, sit)
    # Second intervention: also copy every teacher state, including pos_embed.
    load_common(lt, a['ema'])
    common_teacher = common_state_check(ot, lt, teacher=True)
    all_synced_replay = replay(pair, panel, loss, sit)

    # Both EMA functions receive exactly the SAME pre-update teacher and the
    # SAME updated student; differences cannot originate in different gradients.
    ema_variants = {}
    for name, updater in (('native', p.legacy.update_teacher), ('matched_arithmetic_and_position', matched_candidate_ema)):
        load_common(ot, initial)
        load_common(lt, initial)
        pre_ema = common_state_check(ot, lt, teacher=True)
        if not pre_ema['bit_identical']:
            raise ValueError('EMA starting states differ')
        official_ema(ot, official, decay=.9999)
        updater(lt, local, .9999)
        ema_variants[name] = dict(state=ema_checks(ot, lt), replay=replay(pair, panel, loss, sit))
        print('[isolate] EMA', name, 'parameter_exact', ema_variants[name]['state']['parameters']['bit_identical'],
              'position_exact', ema_variants[name]['state']['position']['bit_identical'], flush=True)
    ema_formula = p.ema_probe(sit, official_ema)
    controls = sensitivity_controls(initial, a['clipped'], device, recipe)
    gates = dict(initial_common_state=before_check['bit_identical'], actual_first_update=actual_step['status']=='MATCH',
        common_gradient_adam=adam['status']=='MATCH', common_gradient_adam_exact=adam['bit_identical'],
        all_student_state_copied=common_student['bit_identical'], all_teacher_state_copied=common_teacher['bit_identical'],
        common_all_state_replay=all_synced_replay['bit_identical_activations'],
        matched_ema_parameters=ema_variants['matched_arithmetic_and_position']['state']['parameters']['bit_identical'],
        matched_ema_position=ema_variants['matched_arithmetic_and_position']['state']['position']['bit_identical'],
        matched_ema_replay=ema_variants['matched_arithmetic_and_position']['replay']['bit_identical_activations'],
        ema_formula=ema_formula['status']=='MATCH', fp64_fm=fm['torch.float64']['status']=='MATCH',
        fp64_linear=linear['torch.float64']['status']=='MATCH',
        fp32_fm=fm['torch.float32']['status']=='MATCH', fp32_linear=linear['torch.float32']['status']=='MATCH',
        native_ema_within_original_tolerance=all(v['status']=='MATCH' for v in ema_variants['native']['state'].values()),
        linear_unused_gradient_zero=linear['torch.float32']['unused_weight_gradient_max']==0 and
                                    linear['torch.float32']['unused_bias_gradient_max']==0,
        negative_controls=all(controls.values()) and linear['torch.float32']['wrong_cotangent_detected'])
    result = dict(status='ISOLATION_GATES_PASS' if all(gates.values()) else 'ISOLATION_REQUIRES_ATTENTION',
        full=full, recipe=recipe, initialization=info, upstream_commit=origin['commit'], gates=gates,
        initial_state=before_check, actual_first_update=actual_step,
        native_post_update_replay=original_replay, common_student_state=common_student,
        common_student_replay=student_synced_replay, common_teacher_state=common_teacher,
        common_all_state_replay=all_synced_replay, adam=adam, fm_reduction=fm,
        linear_shape=linear, ema=ema_variants, ema_formula_probe=ema_formula, negative_controls=controls,
        noise_times=[.015625, .25, .625, .9375],
        scope='One actual update + isolated replays, not long training or FID; v2 MISMATCH unchanged')
    del a, b, pair, official, ot, local, lt, head, ref_optimizer, port_optimizer
    gc.collect()
    if device=='cuda':
        torch.cuda.empty_cache()
    return result


def sensitivity_controls(initial, gradients, device, recipe):
    """Real update sensitivity, using a nonzero backbone gradient tensor."""
    name = 'final_layer.linear.weight'
    parameter = initial[name].to(device)
    gradient = gradients[name].to(device)
    outputs = []
    for lr, enabled in ((recipe['lr'], True), (recipe['lr'], False), (recipe['lr']*10, True)):
        value = torch.nn.Parameter(parameter.clone())
        optimizer = torch.optim.AdamW([value], lr=lr, weight_decay=0, foreach=False)
        value.grad = gradient.clone()
        if enabled:
            optimizer.step()
        outputs.append(value.detach()-parameter)
    detected = {}
    for label, delta in zip(('no_op_adam', 'wrong_learning_rate'), outputs[1:]):
        checks = d.DetailedChecks()
        checks.tensor(label, outputs[0], delta, atol=p.UPDATE_ATOL, rtol=p.UPDATE_RTOL)
        detected[label] = checks.result()['status']=='MISMATCH'
    return detected
