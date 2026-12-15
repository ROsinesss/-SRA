"""Real tiny-pipeline and spectral checks for the two target-only ablations."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_official_pilot import core as base
from experiments.sra_residual_target import core as previous
from experiments.sra_residual_target.moments import OnlineResidual as FullResidual
from experiments.sra_residual_ablation import core
from experiments.sra_residual_ablation.moments import OnlineResidual


ROOT = Path(__file__).resolve().parents[1]


class ResidualAblationCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT / 'tmp').mkdir(exist_ok=True)

    def setUp(self):
        base.seed_all(19)
        self.temp = tempfile.TemporaryDirectory(prefix='sra_residual_ablation_', dir=ROOT / 'tmp')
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

    def features(self, dim=6):
        g = torch.Generator().manual_seed(626)
        cs = torch.randn(5, 9, dim, generator=g, dtype=torch.float64)
        cs -= cs.mean(1, keepdim=True)
        matrix = torch.randn(dim, dim, generator=g, dtype=torch.float64)
        cd = cs @ matrix + .3 * torch.randn(5, 9, dim, generator=g, dtype=torch.float64)
        cd -= cd.mean(1, keepdim=True)
        return cs, cd

    def ready(self, mode, dim=32, **kwargs):
        stats = OnlineResidual(mode, dim=dim, **kwargs)
        cs, cd = self.features(dim)
        stats.begin_step()
        stats.observe(cs, cd)
        stats.end_step(1)
        return stats

    def cfg(self, mode):
        return dict(version='tiny_residual_ablation', seed=0, steps=1000,
                    initial_checkpoint='unused.pt', ablation_mode=mode,
                    target=dict(ablation_mode=mode, top_k=64 if mode == 'top64' else None,
                                shallow_h=2, deep_h=10, student_h=2, epsilon=.05))

    def pair(self, hidden=32):
        model = base.make_model('cpu', hidden=hidden, size=8, classes=3, heads=4, depth=12)
        with torch.no_grad():
            for block in model.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            model.final_layer.linear.weight.normal_(std=.02)
        teacher = copy.deepcopy(model).requires_grad_(False).eval()
        return model, teacher, fast.optimizer(model)

    def batches(self):
        g = torch.Generator().manual_seed(818)
        x = torch.randn(4, 4, 8, 8, generator=g)
        y = torch.arange(4) % 3
        return [(x[:2], y[:2]), (x[2:], y[2:])]

    def test_top_k_uses_largest_eigendirections_soft_floor_and_original_coordinates(self):
        dim = 80
        stats = OnlineResidual('top64', dim=dim)
        ss = torch.eye(dim, dtype=torch.float64)
        sd = torch.zeros_like(ss)
        dd = torch.diag(torch.arange(1, dim + 1, dtype=torch.float64))
        a, w, diagnostic = stats._solve(ss, sd, dd, 1)
        expected = torch.zeros(dim, dtype=torch.float64)
        expected[-64:] = (torch.arange(17, 81, dtype=torch.float64) + .05).rsqrt()
        torch.testing.assert_close(w, torch.diag(expected), atol=0., rtol=0.)
        self.assertTrue(torch.equal(a, torch.zeros_like(a)))
        self.assertEqual(diagnostic['transform_rank'], 64)
        self.assertEqual(diagnostic['softened_variance_min'], 0.)
        self.assertLess(diagnostic['softened_variance_max'], 1.)
        self.assertAlmostEqual(diagnostic['retained_residual_variance_fraction'],
                               sum(range(17, 81)) / sum(range(1, 81)))
        self.assertAlmostEqual(diagnostic['output_cov_trace'],
                               float((torch.arange(17, 81) / (torch.arange(17, 81) + .05)).sum()), places=5)

    def test_same_ridge_residual_and_moments_as_full_rank_with_only_transform_changed(self):
        cs, cd = self.features()
        full = FullResidual(dim=6)
        top = OnlineResidual('top64', dim=6, top_k=2)
        raw = OnlineResidual('residual_only', dim=6)
        for stat in (full, top, raw):
            stat.begin_step()
            stat.observe(cs, cd)
            stat.end_step(1)
        for stat in (top, raw):
            for key in ('ss', 'sd', 'dd', 'A'):
                self.assertTrue(torch.equal(getattr(stat, key), getattr(full, key)), key)
        residual = cd - cs @ full.A
        rr = residual.flatten(0, 1).T @ residual.flatten(0, 1) / (cs.shape[0] * cs.shape[1])
        values, vectors = torch.linalg.eigh(rr)
        gain = torch.zeros_like(values)
        gain[-2:] = (values[-2:] + .05).rsqrt()
        expected_w = (vectors * gain.unsqueeze(0)) @ vectors.T
        torch.testing.assert_close(top.W, expected_w, atol=2e-12, rtol=2e-12)
        expected = ((cd.float() - cs.float() @ top.A.float()) @ top.W.float())
        self.assertEqual(tuple(top.target(cs, cd).shape), (5, 9, 6))
        torch.testing.assert_close(top.target(cs, cd), expected, atol=0., rtol=0.)
        projected = vectors[:, :-2].T @ top.W
        self.assertLess(float(projected.abs().max()), 1e-12)
        self.assertTrue(torch.equal(raw.W, torch.eye(6, dtype=torch.float64)))
        torch.testing.assert_close(raw.target(cs, cd), cd.float() - cs.float() @ raw.A.float(), atol=0., rtol=0.)
        self.assertFalse(torch.allclose(raw.target(cs, cd).norm(dim=-1), torch.ones_like(cd[..., 0]).float()))
        self.assertAlmostEqual(raw.summary()['output_cov_trace'], float(torch.trace(rr)), places=10)

    def test_full_k_reduces_to_old_soft_zca_without_an_extra_scale(self):
        cs, cd = self.features()
        full, top = FullResidual(dim=6), OnlineResidual('top64', dim=6, top_k=6)
        for stat in (full, top):
            stat.begin_step()
            stat.observe(cs, cd)
            stat.end_step(1)
        self.assertTrue(torch.equal(full.A, top.A))
        torch.testing.assert_close(full.W, top.W, atol=0., rtol=0.)
        torch.testing.assert_close(full.target(cs, cd), top.target(cs, cd), atol=0., rtol=0.)

    def test_mode_and_k_are_checkpoint_identity_and_invalid_modes_fail(self):
        for bad in ('full', 'raw', '', None):
            with self.assertRaises(ValueError):
                OnlineResidual(bad, dim=6)
        for bad in (0, 7, True, 2.5):
            with self.assertRaises(ValueError):
                OnlineResidual('top64', dim=6, top_k=bad)
        with self.assertRaises(ValueError):
            OnlineResidual('residual_only', dim=6, top_k=2)
        state = self.ready('top64', dim=6, top_k=2).state_dict()
        for wrong in (OnlineResidual('residual_only', dim=6), OnlineResidual('top64', dim=6, top_k=3), FullResidual(dim=6)):
            with self.assertRaises(ValueError):
                wrong.load_state_dict(state)
        restored = OnlineResidual('top64', dim=6, top_k=2)
        restored.load_state_dict(copy.deepcopy(state))
        self.assert_tree_equal(restored.state_dict(), state)

    def test_unequal_microbatch_moments_and_previous_completed_transform_refresh(self):
        cs, cd = self.features()
        for mode in core.MODES:
            with self.subTest(mode=mode):
                kwargs = dict(top_k=2) if mode == 'top64' else {}
                whole = OnlineResidual(mode, dim=6, **kwargs)
                split = OnlineResidual(mode, dim=6, **kwargs)
                whole.begin_step()
                whole.observe(cs, cd)
                whole.end_step(1)
                split.begin_step()
                for lo, hi in ((0, 1), (1, 4), (4, 5)):
                    split.observe(cs[lo:hi], cd[lo:hi])
                split.end_step(1)
                torch.testing.assert_close(whole.A, split.A, atol=1e-11, rtol=1e-11)
                torch.testing.assert_close(whole.W, split.W, atol=1e-11, rtol=1e-11)
                before = split.target(cs, cd)
                a, w = split.A.clone(), split.W.clone()
                for step in range(2, 50):
                    split.begin_step()
                    split.observe(cs * 1.1, cd * 2)
                    self.assertTrue(torch.equal(split.target(cs, cd), before))
                    split.end_step(step)
                self.assertTrue(torch.equal(a, split.A))
                self.assertTrue(torch.equal(w, split.W))
                saved = copy.deepcopy(split.state_dict())
                split.begin_step()
                split.observe(cs, cd)
                split.end_step(50)
                restored = OnlineResidual(mode, dim=6, **kwargs)
                restored.load_state_dict(saved)
                restored.begin_step()
                restored.observe(cs, cd)
                restored.end_step(50)
                self.assert_tree_equal(split.state_dict(), restored.state_dict())

    def test_factory_and_protocol_freeze_the_selected_target_mode(self):
        for mode in core.MODES:
            cfg = self.cfg(mode)
            stat = core.make_statistics(cfg, 'cpu')
            self.assertEqual(stat.dim, 768)
            self.assertEqual(stat.top_k, 64 if mode == 'top64' else None)
            self.assertEqual(stat.epsilon, .05)
            protocol = core.training_protocol(cfg)
            self.assertEqual(protocol['ablation_mode'], mode)
            self.assertEqual(protocol['arm'], 'sra')
            self.assertEqual(protocol['steps'], 1000)
            self.assertEqual(protocol['ema_decay'], .99)
            self.assertEqual(protocol['auxiliary_max'], .2)
            self.assertEqual(protocol['warmup_updates'], 200)
            self.assertEqual(protocol['workflow'], base.signature(cfg))
            self.assertEqual(core.make_statistics(cfg, 'cpu', dim=32).top_k,
                             32 if mode == 'top64' else None)
        wrong = self.cfg('top64')
        wrong['target']['top_k'] = 63
        with self.assertRaises(ValueError):
            core.make_statistics(wrong, 'cpu')
        wrong = self.cfg('top64')
        wrong['target']['ablation_mode'] = 'residual_only'
        with self.assertRaises(ValueError):
            core.training_protocol(wrong)
        wrong = self.cfg('top64')
        wrong['target']['epsilon'] = .1
        with self.assertRaises(ValueError):
            core.make_statistics(wrong, 'cpu')
        self.assertIs(core.update, previous.update)
        self.assertIs(core.TeacherTargetClock, previous.TeacherTargetClock)

    def test_real_first_step_matches_baseline_parameters_optimizer_and_rng_exactly(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        rng = copy.deepcopy(base.legacy.capture_rng_state())
        outputs = []
        for mode in ('baseline',) + core.MODES:
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            opt = fast.optimizer(student)
            base.legacy.restore_rng_state(rng)
            if mode == 'baseline':
                val = fast.update(student, teacher, opt, self.batches(), 'baseline', 1)
            else:
                stat = core.make_statistics(self.cfg(mode), 'cpu', dim=32)
                val = core.update(student, teacher, opt, self.batches(), stat, 1)
                self.assertEqual(stat.updates, 1)
                self.assertTrue(stat.ready)
                self.assertEqual(stat.total_tokens, 64)
            self.assertFalse(val['head_has_grad'])
            self.assertTrue(all(p.grad is None and p not in opt.state for p in student.ap_head.parameters()))
            outputs.append(copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                opt=opt.state_dict(), rng=base.legacy.capture_rng_state(), fm=val['fm'])))
        self.assert_tree_equal(outputs[0], outputs[1])
        self.assert_tree_equal(outputs[0], outputs[2])

    def test_real_nonzero_alignment_updates_head_and_teacher_once_with_detached_targets(self):
        for mode in core.MODES:
            student, teacher, opt = self.pair()
            stat = core.make_statistics(self.cfg(mode), 'cpu', dim=32)
            core.update(student, teacher, opt, self.batches(), stat, 1)
            before = {n:p.detach().clone() for n,p in teacher.named_parameters()}
            head = copy.deepcopy(student.ap_head.state_dict())
            val = core.update(student, teacher, opt, self.batches(), stat, 2)
            self.assertTrue(val['head_has_grad'])
            self.assertEqual(val['alignment_weight'], .2 / 199)
            self.assertTrue(any(not torch.equal(v, student.ap_head.state_dict()[n]) for n,v in head.items()))
            for name, p in teacher.named_parameters():
                expected = before[name].clone().mul_(.99).add_(dict(student.named_parameters())[name].detach(), alpha=1-.99)
                self.assertTrue(torch.equal(p, expected), name)
                self.assertIsNone(p.grad)
            cs, cd = self.features(32)
            target = stat.target(cs.requires_grad_(), cd.requires_grad_())
            self.assertFalse(target.requires_grad)
            self.assertIsNone(target.grad_fn)

    def test_real_twelve_block_pipeline_exercises_truncation_below_feature_dimension(self):
        student, teacher, opt = self.pair(hidden=80)
        stat = core.make_statistics(self.cfg('top64'), 'cpu', dim=80)
        core.update(student, teacher, opt, self.batches(), stat, 1)
        before = copy.deepcopy(student.ap_head.state_dict())
        val = core.update(student, teacher, opt, self.batches(), stat, 2)
        self.assertEqual(stat.top_k, 64)
        self.assertEqual(stat.summary()['transform_rank'], 64)
        self.assertTrue(val['head_has_grad'])
        self.assertTrue(any(not torch.equal(v, student.ap_head.state_dict()[n]) for n,v in before.items()))
        eigenvalues = torch.linalg.eigvalsh(stat.W)
        self.assertEqual(int((eigenvalues.abs() < 1e-10).sum()), 16)
        self.assertGreater(float(eigenvalues[-64]), 0.)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_real_training_entrypoint_interruption_and_resume_exact_for_both_modes(self):
        student, _, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        generator = np.random.default_rng(989)
        arrays = dict(latents=generator.normal(size=(300, 4, 8, 8)).astype(np.float16),
                      labels=(np.arange(300) % 3).astype(np.int64))
        rows = np.arange(300)
        receipt = dict(initial_state_sha256=base.state_digest(initial), fixture='tiny official twelve-block synthetic')

        def initialize(checkpoint, device):
            s, t, _ = self.pair()
            s.load_state_dict(initial)
            t.load_state_dict(initial)
            base.seed_all(0)
            return s, t, copy.deepcopy(receipt)

        for mode in core.MODES:
            with self.subTest(mode=mode):
                cfg = self.cfg(mode)
                cfg['steps'] = 2
                cfg['comparison'] = dict(initialization=receipt)
                uninterrupted, resumed = self.folder/(mode+'_whole'), self.folder/(mode+'_resume')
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
                    self.assertEqual(saved['statistics']['config']['mode'], mode)
                    core.train(self.folder, resumed, cfg, arrays, rows, device='cpu')
                    protocol = core.training_protocol(cfg)
                    self.assertTrue(base.verified_training(uninterrupted/'train/sra', protocol))
                    self.assertTrue(base.verified_training(resumed/'train/sra', protocol))
                    expected = torch.load(uninterrupted/'train/sra/latest.pt', weights_only=False)
                    actual = torch.load(resumed/'train/sra/latest.pt', weights_only=False)
                    self.assert_tree_equal(expected, actual)
                    stats = torch.load(resumed/'train/sra/statistics.pt', weights_only=True)
                    self.assert_tree_equal(stats['statistics'], actual['statistics'])
                    done = json.loads((resumed/'train/sra/TRAIN_DONE.json').read_text())
                    self.assertEqual(done['step'], 2)
                    self.assertEqual(done['signature'], base.signature(protocol))


if __name__ == '__main__':
    unittest.main()
