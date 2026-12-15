"""Localize SRA numeric differences without editing either legacy or vendor code.

The original path remains a separate result. Compatibility changes are opt-in,
candidate-side only, and never alter the official oracle or the tolerances.
"""
from contextlib import contextmanager
import gc
from unittest.mock import patch
import torch
from torch.nn import functional as F
from experiments.sra_numeric_parity import parity as p


class DetailedChecks(p.Checks):
    def tensor(self, name, a, b, atol=p.ATOL, rtol=p.RTOL):
        passed = super().tensor(name, a, b, atol=atol, rtol=rtol)
        row = self.rows[-1]
        if a is not None and b is not None and a.shape == b.shape and row.get('max_abs') is not None:
            a, b = a.detach().cpu().double(), b.detach().cpu().double()
            if a.numel():
                error = (a-b).abs()
                allowance = atol+rtol*b.abs()
                bad = error > allowance
                ratio = error/allowance.clamp_min(1e-300)
                index = int(ratio.reshape(-1).argmax())
                row.update(elements=a.numel(), failed_elements=int(bad.sum()),
                    reference_rms=float(a.square().mean().sqrt()),
                    candidate_rms=float(b.square().mean().sqrt()),
                    max_tolerance_ratio=float(ratio.max()),
                    worst_element=dict(flat_index=index, reference=float(a.reshape(-1)[index]),
                        candidate=float(b.reshape(-1)[index]),
                        abs_error=float(error.reshape(-1)[index]), allowance=float(allowance.reshape(-1)[index])))
                if a.numel() <= 8:
                    row.update(reference_values=a.reshape(-1).tolist(), candidate_values=b.reshape(-1).tolist())
        return passed

    def result(self):
        result = super().result()
        categories = {}
        for row in self.rows:
            category = row['name'].split('.')[0]
            item = categories.setdefault(category, dict(checks=0, failed=0))
            item['checks'] += 1
            item['failed'] += not row['passed']
        result['categories'] = categories
        return result


class DetailedTrace(p.Trace):
    """Trace actual modules, rather than recomputing a substitute network."""
    def __init__(self, model, head=None, capture_head=True):
        super().__init__(model, head, capture_head)
        def hook(name, tuple_first=False):
            def capture(_module, _args, out):
                if tuple_first and isinstance(out, tuple):
                    out = out[0]
                self.values[name] = out.detach().cpu().clone()
            return capture
        self.handles.append(model.x_embedder.register_forward_hook(hook('patch_output')))
        self.handles.append(model.t_embedder.register_forward_hook(hook('time_output')))
        self.handles.append(model.y_embedder.register_forward_hook(hook('class_embedding', True)))
        def block_input(_module, args):
            self.values['preblock_x'] = args[0].detach().cpu().clone()
            self.values['condition'] = args[1].detach().cpu().clone()
        self.handles.append(model.blocks[0].register_forward_pre_hook(block_input))
        for index, block in enumerate(model.blocks):
            if index not in (2, 7):
                self.handles.append(block.register_forward_hook(hook('h'+str(index))))


@contextmanager
def official_frequency(model, sit, enabled):
    """Use the oracle's CPU-generated frequencies, only on the candidate instance."""
    if not enabled:
        yield
        return
    with patch.object(model.t_embedder, 'timestep_embedding', sit.TimestepEmbedder.positional_embedding):
        yield


def paired_noise_clock_inputs(x, noise, sigma, uniform):
    """Preserve the official CPU teacher-time arithmetic before device transfer.

    sigma is data-to-noise time, not the project's reverse clock r. There is
    no roundtrip sigma -> r -> sigma when building teacher inputs.
    """
    sigma_cpu = sigma.detach().cpu().float().reshape(-1, 1, 1, 1)
    delta_cpu = uniform.detach().cpu().float().reshape_as(sigma_cpu)
    teacher_cpu = (sigma_cpu-.2*delta_cpu).clamp(0, 1)
    s = sigma_cpu.to(device=x.device, dtype=x.dtype)
    st = teacher_cpu.to(device=x.device, dtype=x.dtype)
    return ((1-s)*x+s*noise, (1-s).flatten(),
            (1-st)*x+st*noise, (1-st).flatten())


def compatible_port_loss(model, teacher, head, fixture, mutation=None):
    """Candidate SRA loss with only the noise-clock arithmetic changed."""
    x, noise, y = fixture['x'], fixture['noise'], fixture['y']
    generator = torch.Generator(device=x.device).manual_seed(fixture['delta_seed'])
    uniform = torch.rand(fixture['sigma'].shape, device=x.device, dtype=x.dtype, generator=generator)
    xt, r, tx, tr = paired_noise_clock_inputs(x, noise, fixture['sigma'], uniform)
    pred, hidden, actual = p.legacy.student_forward(model, xt, r, y)
    if mutation == 'student_layer':
        _, hidden = p.legacy.guide.forward_features(model, xt, r, actual, (3,))
        source = hidden[3]
    else:
        source = hidden[2]
    if mutation == 'time':
        tr = (r-.2*uniform).clamp(0, 1)
        tx = (1-tr[:, None, None, None])*noise+tr[:, None, None, None]*x
    if mutation == 'noise':
        tx = (1-tr[:, None, None, None])*(-noise)+tr[:, None, None, None]*x
    labels = y if mutation == 'labels' else actual
    with torch.no_grad():
        _, target = p.legacy.guide.forward_features(teacher, tx, tr, labels, (7,))
    projected = head(source.float())
    aux = p.legacy.alignment_loss(projected, target[7])
    if mutation == 'beta':
        aux = F.smooth_l1_loss(projected.float(), target[7].detach().float(), beta=.5)
    return F.mse_loss(pred.float(), (x-noise).float()), aux


def covered_fixtures(device, size, batch=4, accum=2):
    panel = p.fixtures(device, size, batch=batch, accum=accum)
    if batch == 2:
        for index, fixture in enumerate(panel):
            # Two full-size microbatches collectively cover all four noise times.
            points = [.015625, .25] if index % 2 == 0 else [.625, .9375]
            fixture['sigma'] = torch.tensor(points, device=device)
    return panel


STAGES = ['input', 'model_time', 'labels', 'patch_output', 'time_output',
          'class_embedding', 'preblock_x', 'condition']+['h'+str(i) for i in range(12)]+['projected', 'velocity']


def trace_comparison(reference, candidate, prefix):
    checks = DetailedChecks()
    for name in STAGES:
        if name in reference or name in candidate:
            checks.tensor(prefix+'.'+name, reference.get(name), candidate.get(name))
    result = checks.result()
    result['stages'] = checks.rows
    result['first_nonidentical'] = next((r['name'] for r in checks.rows if r.get('max_abs', 0)), None)
    result['first_over_tolerance'] = next((r['name'] for r in checks.rows if not r['passed']), None)
    return result


def forward_pair(official, ot, local, lt, head, fixture, loss, frequency, clock, sit):
    official.train(); local.train(); ot.eval(); lt.eval()
    results = []
    for reference, model, teacher, projector in ((True, official, ot, None), (False, local, lt, head)):
        st, tt = DetailedTrace(model, projector), DetailedTrace(teacher, capture_head=False)
        try:
            with torch.no_grad(), official_frequency(model, sit, frequency and not reference), \
                 official_frequency(teacher, sit, frequency and not reference), p.fixed_draws(fixture):
                if reference:
                    fm, aux = loss.SRALoss(block_out_s=3, block_out_t=8, t_max=.2, loss_type='sml1')(
                        p.ReferenceClock(model), fixture['x'], p.ReferenceClock(teacher), fixture['y'])
                    fm = fm.mean()
                else:
                    fm, aux = (compatible_port_loss if clock else p.port_loss)(model, teacher, head, fixture)
            results.append(dict(student=st.values, teacher=tt.values, losses=[float(fm), float(aux)]))
        finally:
            st.close(); tt.close()
    a, b = results
    c = DetailedChecks(); c.tensor('losses', torch.tensor(a['losses']), torch.tensor(b['losses']))
    result = dict(frequency_compat=frequency, clock_compat=clock,
        student=trace_comparison(a['student'], b['student'], 'student'),
        teacher=trace_comparison(a['teacher'], b['teacher'], 'teacher'), losses=c.result())
    # Input and time values are small summaries; full activations are not archived.
    return result


def diagnose(full, device, checkpoint=None):
    loss, sit, _, _ = p.upstream()
    official, ot, local, lt, head, info = p.build_pair(sit, device, full, checkpoint)
    # Keep the old full-size fixture here so pre-fix differences remain comparable.
    panel = p.fixtures(device, 32 if full else 8, batch=2 if full else 4, accum=2)
    variants = []
    for frequency, clock in ((False, False), (True, False), (False, True), (True, True)):
        rows = [forward_pair(official, ot, local, lt, head, fixture, loss, frequency, clock, sit)
                for fixture in panel]
        name = ('frequency' if frequency else 'legacy')+('_clock' if clock else '')
        print('[diagnose]', 'full' if full else 'tiny', name,
              [(x['student']['first_over_tolerance'], x['teacher']['first_over_tolerance']) for x in rows], flush=True)
        variants.append(dict(name=name, microbatches=rows))
    frequency_check = DetailedChecks()
    r = 1-panel[0]['sigma']
    frequency_check.tensor('frequency_embedding', sit.TimestepEmbedder.positional_embedding(r, 256),
                          local.t_embedder.timestep_embedding(r, 256))
    del official, ot, local, lt, head
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return dict(full=full, initialization=info, variants=variants,
                raw_frequency_embedding=frequency_check.result(),
                raw_frequency_embedding_details=frequency_check.rows,
                scope='Forward-only 2x2 ablation on fresh common weights; no optimizer updates')


def run_compatible_case(full=False, device='cpu', checkpoint=None, recipe=None, negative_controls=False):
    """Use the original independent oracle/executor, with explicit candidate fixes."""
    original_build = p.build_pair
    original_fixtures = p.fixtures
    def build(sit, *args, **kwargs):
        pair = original_build(sit, *args, **kwargs)
        # Install only on the candidate instances; state_dict remains unchanged.
        for model in pair[2:4]:
            model.t_embedder.timestep_embedding = sit.TimestepEmbedder.positional_embedding
        return pair
    def fixtures(*args, **kwargs):
        with patch.object(p, 'fixtures', original_fixtures):
            return covered_fixtures(*args, **kwargs)
    with patch.object(p, 'build_pair', build), patch.object(p, 'port_loss', compatible_port_loss), \
         patch.object(p, 'fixtures', fixtures), patch.object(p, 'Trace', DetailedTrace), \
         patch.object(p, 'Checks', DetailedChecks):
        result = p.run_case(full=full, device=device, checkpoint=checkpoint, recipe=recipe,
                            rounds=2, negative_controls=negative_controls)
    result['candidate_mode'] = 'official CPU frequency + noise-clock paired-input arithmetic'
    result['noise_time_coverage'] = [.015625, .25, .625, .9375]
    return result
