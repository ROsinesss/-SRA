"""Real tiny pinned-SRA CPU tests; no A100, 1K-training, or FID claim."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_official_pilot import core as base
from experiments.sra_residual_target import core
from experiments.sra_residual_target.moments import OnlineResidual


ROOT = Path(__file__).resolve().parents[1]


class ResidualTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        base.seed_all(19)
        self.temp = tempfile.TemporaryDirectory(prefix='sra_residual_test_', dir=ROOT/'tmp')
        self.folder = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def pair(self):
        student = base.make_model('cpu', hidden=32, size=8, classes=3, heads=4, depth=12)
        # The stock random SiT initializes every residual gate and output to zero.
        # Nonzero gates exercise actual depth-dependent features and backbone gradients.
        with torch.no_grad():
            for block in student.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            student.final_layer.linear.weight.normal_(std=.02)
        teacher = copy.deepcopy(student).requires_grad_(False).eval()
        return student, teacher, fast.optimizer(student)

    def batches(self):
        g = torch.Generator().manual_seed(818)
        x = torch.randn(4, 4, 8, 8, generator=g)
        y = torch.arange(4) % 3
        return [(x[:2], y[:2]), (x[2:], y[2:])]

    def statistics(self, dim=32, **kwargs):
        return OnlineResidual(dim=dim, decay=.95, refresh=50, ridge=.01,
                              epsilon=.05, device='cpu', **kwargs)

    def examples(self, dim=4, count=5, tokens=7):
        g = torch.Generator().manual_seed(252)
        shallow = torch.randn(count, tokens, dim, generator=g, dtype=torch.float64)
        shallow -= shallow.mean(1, keepdim=True)
        mapping = torch.randn(dim, dim, generator=g, dtype=torch.float64)
        deep = shallow@mapping + .3*torch.randn(count, tokens, dim, generator=g,
                                               dtype=torch.float64)
        deep -= deep.mean(1, keepdim=True)
        return shallow, deep

    def assert_tree_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b), 'tensor mismatch')
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_tree_equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for aa, bb in zip(a, b):
                self.assert_tree_equal(aa, bb)
        else:
            self.assertEqual(a, b)

    def assert_tree_finite(self, tree):
        if torch.is_tensor(tree):
            self.assertTrue(bool(torch.isfinite(tree).all()))
            self.assertFalse(tree.requires_grad)
            self.assertIsNone(tree.grad_fn)
        elif isinstance(tree, dict):
            for value in tree.values():
                self.assert_tree_finite(value)
        elif isinstance(tree, (tuple, list)):
            for value in tree:
                self.assert_tree_finite(value)
        elif isinstance(tree, float):
            self.assertTrue(math.isfinite(tree))

    def ready_statistics(self, dim=32):
        stats = self.statistics(dim)
        cs, cd = self.examples(dim=dim)
        stats.begin_step()
        stats.observe(cs, cd)
        stats.end_step(1)
        return stats

    def test_known_global_ridge_residual_then_symmetric_soft_zca(self):
        cs, cd = self.examples()
        stats = self.statistics(4)
        stats.begin_step()
        self.assertTrue(torch.equal(stats.target(cs, cd), torch.zeros_like(cd)))
        stats.observe(cs, cd)
        stats.end_step(1)
        xs, xd = cs.flatten(0, 1), cd.flatten(0, 1)
        ss, sd = xs.T@xs/len(xs), xs.T@xd/len(xs)
        ridge = .01*torch.trace(ss)/4
        a = torch.linalg.solve(ss+ridge*torch.eye(4, dtype=torch.float64), sd)
        residual = xd-xs@a
        rr = residual.T@residual/len(residual)
        eigenvalues, vectors = torch.linalg.eigh(rr)
        w = (vectors*(eigenvalues+.05).rsqrt())@vectors.T
        expected = ((xd-xs@a)@w).reshape_as(cd)
        actual = stats.target(cs, cd)
        torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)
        # Soft whitening leaves eigenvalue/(eigenvalue+epsilon), not identity.
        covariance = expected.flatten(0, 1).T@expected.flatten(0, 1)/len(xs)
        torch.testing.assert_close(torch.linalg.eigvalsh(covariance),
                                   eigenvalues/(eigenvalues+.05), atol=1e-10, rtol=1e-10)
        self.assertFalse(torch.allclose(covariance, torch.eye(4, dtype=torch.float64)))
        self.assertFalse(torch.allclose(actual.norm(dim=-1), torch.ones_like(actual[..., 0])))
        # Symmetric ZCA is invariant to arbitrary eigenvector sign flips.
        flipped = vectors*torch.tensor([-1., 1., -1., 1.], dtype=torch.float64)
        flipped_w = (flipped*(eigenvalues+.05).rsqrt())@flipped.T
        torch.testing.assert_close(w, flipped_w, atol=0., rtol=0.)

    def test_full_token_covariances_are_invariant_to_unequal_microbatch_splits(self):
        cs, cd = self.examples(count=5)
        full, split = self.statistics(4), self.statistics(4)
        full.begin_step()
        full.observe(cs, cd)
        full.end_step(1)
        split.begin_step()
        for start, end in ((0, 1), (1, 4), (4, 5)):
            split.observe(cs[start:end], cd[start:end])
        split.end_step(1)
        torch.testing.assert_close(full.target(cs, cd), split.target(cs, cd), atol=2e-5, rtol=2e-5)
        # A deliberately biased per-microbatch average would fail this reference.
        self.assert_tree_finite(full.state_dict())
        self.assert_tree_finite(split.state_dict())

    def test_statistics_never_backpropagate_and_the_initial_step_is_fm_only(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        rng = copy.deepcopy(base.legacy.capture_rng_state())
        outputs = []
        for implementation in ('baseline', 'residual'):
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            opt = fast.optimizer(student)
            base.legacy.restore_rng_state(rng)
            if implementation == 'baseline':
                values = fast.update(student, teacher, opt, self.batches(), 'baseline', 1)
            else:
                stats = self.statistics()
                values = core.update(student, teacher, opt, self.batches(), stats, 1)
                self.assert_tree_finite(stats.state_dict())
                self.assertGreater(float(stats.target(*self.examples(dim=32)).abs().sum()), 0.)
            self.assertEqual(values['alignment_weight'], 0.)
            self.assertEqual(values['objective'], values['fm'])
            self.assertFalse(values['head_has_grad'])
            self.assertTrue(all(p.grad is None and p not in opt.state for p in student.ap_head.parameters()))
            outputs.append(copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                opt=opt.state_dict(), rng=base.legacy.capture_rng_state(), fm=values['fm'])))
        self.assert_tree_equal(outputs[0], outputs[1])

    def test_nonzero_auxiliary_updates_head_and_ema_exactly_once(self):
        student, teacher, opt = self.pair()
        stats = self.ready_statistics()
        before = {name:p.detach().clone() for name, p in teacher.named_parameters()}
        head = copy.deepcopy(student.ap_head.state_dict())
        values = core.update(student, teacher, opt, self.batches(), stats, 2)
        self.assertEqual(values['alignment_weight'], .2/199)
        self.assertTrue(values['head_has_grad'])
        self.assertTrue(all(p.grad is not None and p in opt.state for p in student.ap_head.parameters()))
        self.assertTrue(any(not torch.equal(value, student.ap_head.state_dict()[name])
                            for name, value in head.items()))
        for name, p in teacher.named_parameters():
            expected = before[name].clone().mul_(.99).add_(dict(student.named_parameters())[name].detach(), alpha=1-.99)
            self.assertTrue(torch.equal(p, expected), name)
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
        self.assertAlmostEqual(values['objective'], values['fm']+(.2/199)*values['alignment'], places=12)
        self.assert_tree_finite(stats.state_dict())

    def test_residual_update_consumes_same_rng_draws_and_fm_as_official_sra(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        rng = copy.deepcopy(base.legacy.capture_rng_state())
        values, rngs = [], []
        for implementation in ('official', 'residual'):
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            base.legacy.restore_rng_state(rng)
            opt = fast.optimizer(student)
            if implementation == 'official':
                values.append(fast.update(student, teacher, opt, self.batches(), 'sra', 2))
            else:
                values.append(core.update(student, teacher, opt, self.batches(), self.ready_statistics(), 2))
            rngs.append(copy.deepcopy(base.legacy.capture_rng_state()))
        self.assertEqual(values[0]['fm'], values[1]['fm'])
        self.assert_tree_equal(rngs[0], rngs[1])
        self.assertNotEqual(values[0]['alignment'], values[1]['alignment'])

    def test_teacher_target_clock_one_forward_and_correct_centered_h2_h10(self):
        _, teacher, _ = self.pair()
        stats = self.ready_statistics()
        x, y = self.batches()[0]
        sigma = torch.tensor([.2, .8])
        captured = {}
        handles = []
        for layer in (2, 10):
            handles.append(teacher.blocks[layer].register_forward_hook(
                lambda module, args, output, layer=layer: captured.__setitem__(layer, output.detach().clone())))
        calls = []
        handles.append(teacher.register_forward_pre_hook(lambda module, args: calls.append(1)))
        stats.begin_step()
        try:
            output, target, actual_labels = core.TeacherTargetClock(teacher, stats)(x, sigma, y, ad=8)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(len(calls), 1)
        cs = captured[2]-captured[2].mean(1, keepdim=True)
        cd = captured[10]-captured[10].mean(1, keepdim=True)
        torch.testing.assert_close(target, stats.target(cs, cd), atol=0., rtol=0.)
        self.assert_tree_equal(actual_labels, y)
        with torch.no_grad():
            native_output = teacher(x, 1-sigma, y, ad=11)[0]
        torch.testing.assert_close(output, -native_output, atol=0., rtol=0.)
        self.assertFalse(target.requires_grad)

    def test_exact_next_update_resume_restores_statistics_optimizer_rng_and_sampler(self):
        student, teacher, opt = self.pair()
        stats = self.statistics()
        sampler = base.legacy.ShuffledMemmapSampler(7, 0)
        data = torch.randn(7, 4, 8, 8)
        labels = torch.arange(7) % 3

        def advance(s, t, o, statistics, sam, step):
            ids = sam.next_indices(4)
            values = core.update(s, t, o, [(data[ids[:2]], labels[ids[:2]]),
                (data[ids[2:]], labels[ids[2:]])], statistics, step)
            return values, ids

        advance(student, teacher, opt, stats, sampler, 1)
        saved = copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
            optimizer=opt.state_dict(), statistics=stats.state_dict(), sampler=sampler.state_dict(),
            rng=base.legacy.capture_rng_state()))
        expected_values, expected_ids = advance(student, teacher, opt, stats, sampler, 2)
        expected = copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
            optimizer=opt.state_dict(), statistics=stats.state_dict(), sampler=sampler.state_dict(),
            rng=base.legacy.capture_rng_state()))
        resumed, resumed_teacher, resumed_opt = self.pair()
        resumed_stats = self.statistics()
        resumed_sampler = base.legacy.ShuffledMemmapSampler(7, 999)
        resumed.load_state_dict(saved['model'])
        resumed_teacher.load_state_dict(saved['ema'])
        resumed_opt.load_state_dict(saved['optimizer'])
        resumed_stats.load_state_dict(saved['statistics'])
        resumed_sampler.load_state_dict(saved['sampler'])
        base.legacy.restore_rng_state(saved['rng'])
        actual_values, actual_ids = advance(resumed, resumed_teacher, resumed_opt, resumed_stats,
                                             resumed_sampler, 2)
        self.assertEqual(expected_values, actual_values)
        np.testing.assert_array_equal(expected_ids, actual_ids)
        actual = dict(model=resumed.state_dict(), ema=resumed_teacher.state_dict(),
            optimizer=resumed_opt.state_dict(), statistics=resumed_stats.state_dict(),
            sampler=resumed_sampler.state_dict(), rng=base.legacy.capture_rng_state())
        self.assert_tree_equal(expected, actual)

    def test_global_batch_ema_and_refresh_boundaries_keep_old_target_within_step(self):
        cs, cd = self.examples()
        stats = self.statistics(4)
        stats.begin_step()
        stats.observe(cs, cd)
        first = stats.end_step(1)
        self.assertTrue(first['ready'])
        self.assertEqual((first['updates'], first['refresh_step']), (1, 1))
        first_a, first_w = stats.A.clone(), stats.W.clone()
        old_ss, old_sd, old_dd = stats.ss.clone(), stats.sd.clone(), stats.dd.clone()
        cs2, cd2 = 1.1*cs, 2.*cd
        x, y = cs2.flatten(0, 1), cd2.flatten(0, 1)
        stats.begin_step()
        reference = stats.target(cs2, cd2)
        stats.observe(cs2[:1], cd2[:1])
        torch.testing.assert_close(stats.target(cs2, cd2), reference, atol=0., rtol=0.)
        stats.observe(cs2[1:], cd2[1:])
        torch.testing.assert_close(stats.target(cs2, cd2), reference, atol=0., rtol=0.)
        second = stats.end_step(2)
        self.assertEqual((second['updates'], second['refresh_step']), (2, 1))
        self.assertTrue(torch.equal(stats.A, first_a))
        self.assertTrue(torch.equal(stats.W, first_w))
        for actual, old, fresh in ((stats.ss, old_ss, x.T@x/len(x)),
                                  (stats.sd, old_sd, x.T@y/len(x)),
                                  (stats.dd, old_dd, y.T@y/len(y))):
            torch.testing.assert_close(actual, .95*old+.05*fresh, atol=2e-14, rtol=2e-14)
        for step in range(3, 50):
            stats.begin_step()
            stats.observe(cs2, cd2)
            stats.end_step(step)
        self.assertEqual(stats.summary()['refresh_step'], 1)
        self.assertTrue(torch.equal(stats.W, first_w))
        saved_at_49 = copy.deepcopy(stats.state_dict())
        stats.begin_step()
        stats.observe(cs2, cd2)
        torch.testing.assert_close(stats.target(cs2, cd2), reference, atol=0., rtol=0.)
        stats.end_step(50)
        self.assertEqual(stats.summary()['refresh_step'], 50)
        self.assertFalse(torch.equal(stats.W, first_w))
        self.assertEqual(stats.summary()['total_tokens'], 50*cs.shape[0]*cs.shape[1])
        restored = self.statistics(4)
        restored.load_state_dict(saved_at_49)
        restored.begin_step()
        restored.observe(cs2, cd2)
        restored.end_step(50)
        self.assert_tree_equal(stats.state_dict(), restored.state_dict())

    def test_observations_and_targets_are_detached_even_for_grad_enabled_inputs(self):
        cs, cd = self.examples()
        cs, cd = cs.requires_grad_(True), cd.requires_grad_(True)
        stats = self.statistics(4)
        stats.begin_step()
        stats.observe(cs, cd)
        stats.end_step(1)
        target = stats.target(cs, cd)
        self.assertFalse(target.requires_grad)
        self.assertIsNone(target.grad_fn)
        self.assertIsNone(cs.grad)
        self.assertIsNone(cd.grad)
        self.assert_tree_finite(stats.state_dict())

    def test_teacher_and_student_share_clean_noise_and_actual_cfg_labels(self):
        student, teacher, opt = self.pair()
        stats = self.statistics()
        student_calls, teacher_calls = [], []

        def student_hook(module, args, kwargs, result):
            student_calls.append(dict(x=args[0].detach().clone(), native_time=args[1].clone(),
                                      actual_labels=result[2].detach().clone(), ad=kwargs['ad']))

        def teacher_hook(module, args, kwargs, result):
            teacher_calls.append(dict(x=args[0].detach().clone(), native_time=args[1].clone(),
                                      labels=args[2].detach().clone(), ad=kwargs['ad']))

        a = student.register_forward_hook(student_hook, with_kwargs=True)
        b = teacher.register_forward_hook(teacher_hook, with_kwargs=True)
        try:
            batches = self.batches()
            core.update(student, teacher, opt, batches, stats, 1)
        finally:
            a.remove()
            b.remove()
        self.assertEqual(len(student_calls), len(batches))
        self.assertEqual(len(teacher_calls), len(batches))
        for (clean, _), s, t in zip(batches, student_calls, teacher_calls):
            sigma = (1-s['native_time']).reshape(-1, 1, 1, 1)
            teacher_sigma = (1-t['native_time']).reshape(-1, 1, 1, 1)
            noise = (s['x']-(1-sigma)*clean)/sigma
            expected_teacher = (1-teacher_sigma)*clean+teacher_sigma*noise
            torch.testing.assert_close(t['x'], expected_teacher, atol=1e-6, rtol=1e-6)
            self.assertTrue(bool((teacher_sigma <= sigma+1e-7).all()))
            self.assertTrue(bool((sigma-teacher_sigma <= .2+1e-7).all()))
            self.assertTrue(torch.equal(s['actual_labels'], t['labels']))
            self.assertEqual((s['ad'], t['ad']), (3, 11))

    def test_statistics_reject_pending_checkpoint_bad_shapes_and_step_jumps(self):
        cs, cd = self.examples()
        stats = self.statistics(4)
        with self.assertRaises(RuntimeError):
            stats.observe(cs, cd)
        stats.begin_step()
        with self.assertRaises(RuntimeError):
            stats.begin_step()
        with self.assertRaises(RuntimeError):
            stats.state_dict()
        with self.assertRaises(ValueError):
            stats.observe(cs, cd[..., :3])
        stats.observe(cs, cd)
        with self.assertRaises(ValueError):
            stats.end_step(2)
        stats.end_step(1)
        with self.assertRaises((ValueError, RuntimeError)):
            stats.end_step(1)
        altered = copy.deepcopy(stats.state_dict())
        altered['config']['epsilon'] = .1
        with self.assertRaises(ValueError):
            self.statistics(4).load_state_dict(altered)

    def test_real_training_entrypoint_interrupt_and_resume_restores_next_update_exactly(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        cfg = dict(version='residual_tiny_e2e', initial_checkpoint='unused.pt', seed=0,
                   steps=2, target=dict(shallow='h2', deep='h10', epsilon=.05))
        g = np.random.default_rng(989)
        arrays = dict(latents=g.normal(size=(300, 4, 8, 8)).astype(np.float16),
                      labels=(np.arange(300) % 3).astype(np.int64))
        rows = np.arange(300)
        initialization = dict(initial_state_sha256=base.state_digest(initial),
                              fixture='tiny official twelve blocks; synthetic latents')

        def initialize(checkpoint, device):
            s, t, _ = self.pair()
            s.load_state_dict(initial)
            t.load_state_dict(initial)
            base.seed_all(0)
            return s, t, copy.deepcopy(initialization)

        uninterrupted = self.folder/'uninterrupted'
        resumed = self.folder/'resumed'
        original_update = core.update
        counter = [0]

        def interrupt_on_second(*args, **kwargs):
            counter[0] += 1
            if counter[0] == 2:
                raise RuntimeError('intentional interruption after durable update one')
            return original_update(*args, **kwargs)

        with patch.object(core.fast, 'initialize', side_effect=initialize), \
             patch.object(core, 'STEPS', 2), patch.object(core.fast, 'STEPS', 2):
            core.train(self.folder, uninterrupted, cfg, arrays, rows, device='cpu')
            with patch.object(core, 'update', side_effect=interrupt_on_second):
                with self.assertRaisesRegex(RuntimeError, 'intentional interruption'):
                    core.train(self.folder, resumed, cfg, arrays, rows, device='cpu')
            checkpoint = torch.load(resumed/'train/sra/latest.pt', weights_only=False)
            self.assertEqual(checkpoint['step'], 1)
            self.assertEqual(checkpoint['statistics']['updates'], 1)
            core.train(self.folder, resumed, cfg, arrays, rows, device='cpu')
            protocol = core.training_protocol(cfg)
            self.assertTrue(base.verified_training(uninterrupted/'train/sra', protocol))
            self.assertTrue(base.verified_training(resumed/'train/sra', protocol))
            expected = torch.load(uninterrupted/'train/sra/latest.pt', weights_only=False)
            actual = torch.load(resumed/'train/sra/latest.pt', weights_only=False)
            self.assert_tree_equal(expected, actual)
            final = torch.load(resumed/'train/sra/checkpoint_final.pt', weights_only=False)
            self.assertEqual(final['step'], 2)
            self.assert_tree_equal(final['model'], actual['model'])
            self.assert_tree_equal(final['ema'], actual['ema'])

    def test_protocol_retains_official_control_schedule_and_names_new_method(self):
        cfg = dict(version='residual_fixture', seed=0, steps=1000,
                   target=dict(shallow='h2', deep='h10', epsilon=.05))
        protocol = core.training_protocol(cfg)
        self.assertEqual(protocol['workflow'], base.signature(cfg))
        self.assertEqual(protocol['arm'], 'sra')
        self.assertEqual(protocol['method'], 'residual_whitened_h2')
        self.assertEqual(protocol['steps'], 1000)
        self.assertEqual(protocol['ema_decay'], .99)
        self.assertEqual(protocol['warmup_updates'], 200)
        self.assertEqual(protocol['auxiliary_max'], .2)
        student, _, opt = self.pair()
        group = opt.param_groups[0]
        self.assertEqual((group['lr'], group['betas'], group['eps'], group['weight_decay']),
                         (1e-4, (.9, .999), 1e-8, 0.))
        self.assertEqual(student.ap_head.linear1.in_features, 32)
        self.assertEqual(student.ap_head.linear1.out_features, 64)
        self.assertEqual(student.ap_head.linear2.out_features, 32)


if __name__ == '__main__':
    unittest.main()
