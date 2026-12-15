"""Only the ambient-space student nullspace penalty changes in this control."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_official_pilot import core as base
from experiments.sra_residual_ablation import core as old
from experiments.sra_residual_ablation.moments import OnlineResidual as OldStatistics
from experiments.sra_top64_subspace import core
from experiments.sra_top64_subspace.moments import OnlineResidual


ROOT = Path(__file__).resolve().parents[1]


class Top64SubspaceCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT / 'tmp').mkdir(exist_ok=True)

    def setUp(self):
        base.seed_all(19)
        self.temp = tempfile.TemporaryDirectory(prefix='sra_top64_subspace_', dir=ROOT / 'tmp')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def assert_tree_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b), 'tensor mismatch')
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_tree_equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(a, b)

    def cfg(self):
        return dict(version='tiny_subspace', seed=0, steps=1000,
                    initial_checkpoint='unused.pt', ablation_mode='top64',
                    target=dict(ablation_mode='top64', top_k=64, epsilon=.05,
                                shallow_h=2, deep_h=10, student_h=2),
                    student_projection=copy.deepcopy(core.STUDENT_PROJECTION))

    def features(self, dim=80):
        g = torch.Generator().manual_seed(626)
        cs = torch.randn(12, 16, dim, generator=g, dtype=torch.float64)
        cs -= cs.mean(1, keepdim=True)
        matrix = torch.randn(dim, dim, generator=g, dtype=torch.float64)
        cd = cs @ matrix + .3 * torch.randn(12, 16, dim, generator=g, dtype=torch.float64)
        cd -= cd.mean(1, keepdim=True)
        return cs, cd

    def ready(self, dim=80, **kwargs):
        stats = OnlineResidual(dim=dim, **kwargs)
        cs, cd = self.features(dim)
        stats.begin_step()
        stats.observe(cs, cd)
        stats.end_step(1)
        return stats

    def pair(self, hidden=32):
        model = base.make_model('cpu', hidden=hidden, size=8, classes=3, heads=4, depth=12)
        with torch.no_grad():
            for block in model.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            model.final_layer.linear.weight.normal_(std=.02)
        return model, copy.deepcopy(model).requires_grad_(False).eval(), fast.optimizer(model)

    def batches(self):
        g = torch.Generator().manual_seed(818)
        x = torch.randn(4, 4, 8, 8, generator=g)
        y = torch.arange(4) % 3
        return [(x[:2], y[:2]), (x[2:], y[2:])]

    def test_teacher_moments_a_w_targets_are_exactly_the_old_top64(self):
        cs, cd = self.features()
        new, previous = OnlineResidual(dim=80), OldStatistics('top64', dim=80)
        for stat in (new, previous):
            stat.begin_step()
            for lo, hi in ((0, 1), (1, 5), (5, 12)):
                stat.observe(cs[lo:hi], cd[lo:hi])
            stat.end_step(1)
        for key in ('ss', 'sd', 'dd', 'A', 'W'):
            self.assertTrue(torch.equal(getattr(new, key), getattr(previous, key)), key)
        self.assertTrue(torch.equal(new.target(cs, cd), previous.target(cs, cd)))
        self.assertEqual(new.Q.dtype, torch.float64)
        self.assertEqual(new._Q_device.dtype, torch.float32)
        torch.testing.assert_close(new.Q @ new.W, new.W, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(new.Q @ new.Q, new.Q, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(float(torch.trace(new.Q)), 64., places=10)

    def test_nullspace_perturbations_leave_loss_and_gradients_unchanged(self):
        stats = self.ready()
        generator = torch.Generator().manual_seed(73)
        z = torch.randn(2, 5, 80, generator=generator, requires_grad=True)
        target = torch.randn(2, 5, 80, generator=generator) @ stats._Q_device
        null = torch.randn(2, 5, 80, generator=generator) @ (torch.eye(80)-stats._Q_device)
        changed = (z.detach()+null).requires_grad_()
        loss = F.smooth_l1_loss(stats.project(z), target, beta=.05, reduction='mean')
        other = F.smooth_l1_loss(stats.project(changed), target, beta=.05, reduction='mean')
        gradient, = torch.autograd.grad(loss, z)
        other_gradient, = torch.autograd.grad(other, changed)
        torch.testing.assert_close(loss, other, atol=2e-7, rtol=2e-7)
        torch.testing.assert_close(gradient, other_gradient, atol=1e-8, rtol=1e-5)
        self.assertGreater(float(gradient.norm()), 0.)
        self.assertLess(float((gradient @ (torch.eye(80)-stats._Q_device)).abs().max()), 1e-8)
        exact = F.smooth_l1_loss(z @ stats._Q_device, target, beta=.05, reduction='mean')
        torch.testing.assert_close(loss, exact, atol=0., rtol=0.)
        self.assertEqual(tuple(stats.project(z).shape), (2, 5, 80))

    def test_full_k_is_identity_and_no_ready_projection_is_zero(self):
        stat = OnlineResidual(dim=16)
        value = torch.randn(2, 3, 16, requires_grad=True)
        self.assertTrue(torch.equal(stat.project(value), torch.zeros_like(value)))
        self.assertTrue(stat.project(value).requires_grad)
        cs, cd = self.features(16)
        stat.begin_step()
        stat.observe(cs, cd)
        stat.end_step(1)
        self.assertTrue(torch.equal(stat.Q, torch.eye(16, dtype=torch.float64)))
        self.assertTrue(torch.equal(stat.project(value), value))

    def test_q_and_w_refresh_only_at_same_completed_boundary_and_resume_exactly(self):
        stats = self.ready()
        cs, cd = self.features()
        z = cd.float()
        original_q, original_w = stats.Q.clone(), stats.W.clone()
        projected, target = stats.project(z).clone(), stats.target(cs, cd).clone()
        for step in range(2, 50):
            stats.begin_step()
            stats.observe(cs*.7, cd*1.9)
            self.assertTrue(torch.equal(stats.project(z), projected))
            self.assertTrue(torch.equal(stats.target(cs, cd), target))
            stats.end_step(step)
        self.assertTrue(torch.equal(stats.Q, original_q))
        self.assertTrue(torch.equal(stats.W, original_w))
        saved = copy.deepcopy(stats.state_dict())
        restored = OnlineResidual(dim=80).load_state_dict(saved)
        self.assert_tree_equal(saved, restored.state_dict())
        for item in (stats, restored):
            item.begin_step()
            item.observe(cs*.7, cd*1.9)
            item.end_step(50)
        self.assertEqual(stats.refresh_step, 50)
        self.assertFalse(torch.equal(stats.W, original_w))
        self.assert_tree_equal(stats.state_dict(), restored.state_dict())
        torch.testing.assert_close(stats.Q @ stats.W, stats.W, atol=1e-12, rtol=1e-12)

    def test_schema_identity_and_corrupt_q_fail_closed(self):
        state = self.ready().state_dict()
        self.assertEqual(state['version'], 3)
        self.assertIn('student_projection', state['config'])
        old_stats = OldStatistics('top64', dim=80)
        with self.assertRaises(ValueError):
            old_stats.load_state_dict(copy.deepcopy(state))
        cs, cd = self.features()
        old_stats.begin_step()
        old_stats.observe(cs, cd)
        old_stats.end_step(1)
        with self.assertRaises(ValueError):
            OnlineResidual(dim=80).load_state_dict(old_stats.state_dict())
        corruptions = [torch.zeros_like(state['Q']), torch.full_like(state['Q'], float('nan')),
                       torch.eye(80, dtype=torch.float64), state['Q'].float(), state['Q'][:2]]
        for bad in corruptions:
            wrong = copy.deepcopy(state)
            wrong['Q'] = bad
            with self.assertRaises(ValueError):
                OnlineResidual(dim=80).load_state_dict(wrong)
        # An equally ranked projector onto a different range must also fail.
        wrong = copy.deepcopy(state)
        wrong['Q'] = torch.diag(torch.tensor([1.]*64+[0.]*16, dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, 'different subspaces'):
            OnlineResidual(dim=80).load_state_dict(wrong)
        wrong = copy.deepcopy(state)
        wrong.pop('Q')
        with self.assertRaises(ValueError):
            OnlineResidual(dim=80).load_state_dict(wrong)

    def test_protocol_factory_keeps_head_target_schedule_and_loss_scale(self):
        cfg = self.cfg()
        stat = core.make_statistics(cfg, 'cpu')
        self.assertEqual((stat.dim, stat.top_k, stat.refresh, stat.epsilon), (768, 64, 50, .05))
        protocol = core.training_protocol(cfg)
        self.assertEqual(protocol['target'], cfg['target'])
        self.assertEqual(protocol['student_projection'], cfg['student_projection'])
        self.assertEqual((protocol['steps'], protocol['ema_decay'], protocol['auxiliary_max'], protocol['warmup_updates']),
                         (1000, .99, .2, 200))
        self.assertEqual(core.make_statistics(cfg, 'cpu', dim=32).top_k, 32)
        self.assertEqual(core.make_statistics(cfg, 'cpu', dim=80).top_k, 64)
        for key, value in (('top_k', 63), ('epsilon', .1), ('ablation_mode', 'residual_only')):
            wrong = copy.deepcopy(cfg)
            wrong['target'][key] = value
            with self.assertRaises(ValueError):
                core.training_protocol(wrong)
        wrong = copy.deepcopy(cfg)
        wrong['student_projection']['scale_multiplier'] = 12.
        with self.assertRaises(ValueError):
            core.make_statistics(wrong, 'cpu')

    def test_real_clock_changes_only_head_output_not_velocity_labels_or_rng(self):
        model, _, _ = self.pair(hidden=80)
        model.train()
        stats = self.ready()
        x, y = self.batches()[0]
        t = torch.tensor([.3, .7])
        rng = copy.deepcopy(base.legacy.capture_rng_state())
        v, hidden, labels = base.ReferenceClock(model)(x, t, y, ad=3)
        expected_rng = copy.deepcopy(base.legacy.capture_rng_state())
        base.legacy.restore_rng_state(rng)
        actual_v, projected, actual_labels = core.SubspaceReferenceClock(model, stats)(x, t, y, ad=3)
        self.assertTrue(torch.equal(v, actual_v))
        self.assertTrue(torch.equal(labels, actual_labels))
        self.assertTrue(torch.equal(projected, stats.project(hidden)))
        self.assert_tree_equal(expected_rng, base.legacy.capture_rng_state())
        projected.square().mean().backward()
        self.assertGreater(sum(float(p.grad.norm()) for p in model.ap_head.parameters() if p.grad is not None), 0.)
        self.assertGreater(sum(float(p.grad.norm()) for p in model.blocks[2].parameters() if p.grad is not None), 0.)

    def test_official_loss_still_shares_clean_noise_and_actual_cfg_labels(self):
        model, teacher, _ = self.pair(hidden=80)
        stats = self.ready()
        x, y = self.batches()[0]
        student = core.SubspaceReferenceClock(model, stats)
        target = core.TeacherTargetClock(teacher, stats)
        seen = {}
        student_forward, teacher_forward = student.forward, target.forward
        def record_student(noisy, t, y, ad):
            result = student_forward(noisy, t, y, ad)
            seen['student'] = (noisy.detach(), t.detach(), result[2].detach())
            seen['projected'] = result[1]
            return result
        def record_teacher(noisy, t, y, ad):
            seen['teacher'] = (noisy.detach(), t.detach(), y.detach())
            result = teacher_forward(noisy, t, y, ad)
            seen['target'] = result[1]
            return result
        stats.begin_step()
        with patch.object(student, 'forward', side_effect=record_student), \
             patch.object(target, 'forward', side_effect=record_teacher):
            fm, aux = base.make_loss()(student, x, target, y)
        self.assertTrue(torch.isfinite(fm).all() and torch.isfinite(aux))
        expected_aux = F.smooth_l1_loss(seen['projected'], seen['target'], beta=.05, reduction='mean')
        torch.testing.assert_close(aux, expected_aux, atol=0., rtol=0.)
        xs, ts, ys = seen['student']
        xt, tt, yt = seen['teacher']
        self.assertTrue(torch.equal(ys, yt))
        sigma_s = ts.view(-1, 1, 1, 1)
        sigma_t = tt.view(-1, 1, 1, 1)
        epsilon_s = (xs-(1-sigma_s)*x)/sigma_s
        expected_teacher = (1-sigma_t)*x + sigma_t*epsilon_s
        torch.testing.assert_close(xt, expected_teacher, atol=2e-5, rtol=2e-5)
        self.assertTrue(bool((tt <= ts).all()))
        stats.end_step(2)

    def test_real_first_fm_update_is_exact_baseline_and_old_top64(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        rng = copy.deepcopy(base.legacy.capture_rng_state())
        outcomes = []
        for mode in ('baseline', 'old', 'new'):
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            opt = fast.optimizer(student)
            base.legacy.restore_rng_state(rng)
            if mode == 'baseline':
                value = fast.update(student, teacher, opt, self.batches(), 'baseline', 1)
            else:
                stat = (old.make_statistics(self.cfg(), 'cpu', dim=32) if mode == 'old'
                        else core.make_statistics(self.cfg(), 'cpu', dim=32))
                value = (old.update if mode == 'old' else core.update)(student, teacher, opt, self.batches(), stat, 1)
            self.assertFalse(value['head_has_grad'])
            self.assertTrue(all(p.grad is None and p not in opt.state for p in student.ap_head.parameters()))
            outcomes.append(copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                optimizer=opt.state_dict(), rng=base.legacy.capture_rng_state(), fm=value['fm'])))
        self.assert_tree_equal(outcomes[0], outcomes[1])
        self.assert_tree_equal(outcomes[0], outcomes[2])

    def test_real_truncated_pipeline_updates_head_and_teacher_once(self):
        student, teacher, opt = self.pair(hidden=80)
        stat = core.make_statistics(self.cfg(), 'cpu', dim=80)
        core.update(student, teacher, opt, self.batches(), stat, 1)
        before = {name: p.detach().clone() for name, p in teacher.named_parameters()}
        head = copy.deepcopy(student.ap_head.state_dict())
        value = core.update(student, teacher, opt, self.batches(), stat, 2)
        self.assertTrue(value['head_has_grad'])
        self.assertEqual(value['alignment_weight'], .2/199)
        self.assertEqual(stat.summary()['student_projection_rank'], 64)
        self.assertTrue(any(not torch.equal(v, student.ap_head.state_dict()[n]) for n, v in head.items()))
        for name, p in teacher.named_parameters():
            expected = before[name].clone().mul_(.99).add_(dict(student.named_parameters())[name].detach(), alpha=1-.99)
            self.assertTrue(torch.equal(p, expected), name)
            self.assertIsNone(p.grad)

    def test_global256_training_interruption_resume_is_exact_including_q_and_rng(self):
        student, _, _ = self.pair(hidden=80)
        initial = copy.deepcopy(student.state_dict())
        generator = np.random.default_rng(989)
        arrays = dict(latents=generator.normal(size=(300, 4, 8, 8)).astype(np.float16),
                      labels=(np.arange(300) % 3).astype(np.int64))
        rows = np.arange(300)
        receipt = dict(initial_state_sha256=base.state_digest(initial), fixture='tiny official twelve-block synthetic')
        def initialize(checkpoint, device):
            s, t, _ = self.pair(hidden=80)
            s.load_state_dict(initial)
            t.load_state_dict(initial)
            base.seed_all(0)
            return s, t, copy.deepcopy(receipt)
        cfg = self.cfg()
        cfg['steps'] = 2
        cfg['comparison'] = dict(initialization=receipt)
        uninterrupted, resumed = self.folder/'whole', self.folder/'resume'
        original_update = core.update
        count = [0]
        def interrupt(*args, **kwargs):
            count[0] += 1
            if count[0] == 2:
                raise RuntimeError('intentional completed-step interruption')
            return original_update(*args, **kwargs)
        with patch.object(core.fast, 'initialize', side_effect=initialize), \
             patch.object(core, 'STEPS', 2), patch.object(core.fast, 'STEPS', 2):
            core.train(self.folder, uninterrupted, cfg, arrays, rows, device='cpu')
            with patch.object(core, 'update', side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, 'intentional completed-step'):
                    core.train(self.folder, resumed, cfg, arrays, rows, device='cpu')
            saved = torch.load(resumed/'train/sra/latest.pt', weights_only=False)
            self.assertEqual(saved['step'], 1)
            self.assertEqual(saved['statistics']['version'], 3)
            self.assertIn('Q', saved['statistics'])
            core.train(self.folder, resumed, cfg, arrays, rows, device='cpu')
            protocol = core.training_protocol(cfg)
            for folder in (uninterrupted, resumed):
                self.assertTrue(base.verified_training(folder/'train/sra', protocol))
            expected = torch.load(uninterrupted/'train/sra/latest.pt', weights_only=False)
            actual = torch.load(resumed/'train/sra/latest.pt', weights_only=False)
            self.assert_tree_equal(expected, actual)
            stats = torch.load(resumed/'train/sra/statistics.pt', weights_only=True)
            self.assert_tree_equal(stats['statistics'], actual['statistics'])
            done = json.loads((resumed/'train/sra/TRAIN_DONE.json').read_text())
            self.assertEqual(done['step'], 2)


if __name__ == '__main__':
    unittest.main()
