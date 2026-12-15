"""Real tiny-SiT CPU checks for projector/teacher diagnostics, not FID evidence."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.sra_projector_diagnostics import core
from experiments.sra_projector_diagnostics import metrics


ROOT = Path(__file__).resolve().parents[1]


class ProjectorDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        core.base.seed_all(19)
        self.temp = tempfile.TemporaryDirectory(prefix='sra_projector_test_', dir=ROOT/'tmp')
        self.folder = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def pair(self):
        student = core.base.make_model('cpu', hidden=32, size=8, classes=3, heads=4, depth=12)
        teacher = copy.deepcopy(student).requires_grad_(False).eval()
        return student, teacher, core.base.optimizer(student)

    def batches(self):
        generator = torch.Generator().manual_seed(818)
        x = torch.randn(4, 4, 8, 8, generator=generator)
        y = torch.arange(4) % 3
        return [(x[:2], y[:2]), (x[2:], y[2:])]

    def assert_nested_equal(self, left, right):
        if torch.is_tensor(left):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def assert_finite_tree(self, value):
        if isinstance(value, dict):
            for item in value.values():
                self.assert_finite_tree(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                self.assert_finite_tree(item)
        elif isinstance(value, float):
            self.assertTrue(math.isfinite(value))

    def test_preserve_rng_restores_python_numpy_and_torch_on_success_and_failure(self):
        for fail in (False, True):
            before = copy.deepcopy(core.base.legacy.capture_rng_state())
            try:
                with core.preserve_rng():
                    random.random()
                    np.random.rand(5)
                    torch.randn(5)
                    if fail:
                        raise RuntimeError('intentional test failure')
            except RuntimeError:
                self.assertTrue(fail)
            self.assert_nested_equal(before, core.base.legacy.capture_rng_state())

    def test_install_prefit_changes_only_student_head_and_preserves_teacher_and_rng(self):
        student, teacher, _ = self.pair()
        before = copy.deepcopy(student.state_dict())
        teacher_before = copy.deepcopy(teacher.state_dict())
        replacement = {name:value.clone()+.03 for name, value in student.ap_head.state_dict().items()}
        rng_before = copy.deepcopy(core.base.legacy.capture_rng_state())
        core.install_prefit(student, teacher, replacement)
        for name, value in student.state_dict().items():
            if name.startswith('ap_head.'):
                self.assertTrue(torch.equal(value, replacement[name.removeprefix('ap_head.')]))
            else:
                self.assertTrue(torch.equal(value, before[name]), name)
        self.assert_nested_equal(teacher_before, teacher.state_dict())
        self.assert_nested_equal(rng_before, core.base.legacy.capture_rng_state())
        self.assertTrue(all(p.grad is None for p in student.parameters()))
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))

    def test_prefit_is_head_only_private_rng_and_generalizes_to_independent_features(self):
        student, teacher, _ = self.pair()
        before = copy.deepcopy(student.state_dict())
        teacher_before = copy.deepcopy(teacher.state_dict())
        rng_before = copy.deepcopy(core.base.legacy.capture_rng_state())
        generator = torch.Generator().manual_seed(333)

        def features(count):
            raw = torch.randn(count, 4, 32, generator=generator)
            return dict(student=raw, teacher=.2*raw)

        train, valid = features(24), features(12)
        receipt = core.prefit_head(student.ap_head, train, valid, steps=200, batch=8, seed=31415)
        self.assert_finite_tree(receipt)
        self.assertLess(receipt['after']['train'], receipt['before']['train'])
        self.assertLess(receipt['after']['valid'], receipt['before']['valid'])
        self.assertTrue(receipt['gate_passed'])
        self.assertGreaterEqual(receipt['relative_valid_improvement'], .01)
        self.assertEqual(receipt['gate_min_relative_improvement'], .01)
        self.assertEqual(receipt['curve'][-1]['step'], 200)
        self.assert_nested_equal(rng_before, core.base.legacy.capture_rng_state())
        self.assert_nested_equal(teacher_before, teacher.state_dict())
        changed = []
        for name, value in student.state_dict().items():
            if not torch.equal(value, before[name]):
                changed.append(name)
                self.assertTrue(name.startswith('ap_head.'), name)
        self.assertTrue(changed)
        self.assertTrue(all(p.grad is None for n, p in student.named_parameters()
                            if not n.startswith('ap_head.')))

    def test_prefit_reproducible_with_private_sampler_and_rejects_nonlearning_gate(self):
        student, _, _ = self.pair()
        head = copy.deepcopy(student.ap_head)
        generator = torch.Generator().manual_seed(99)
        inputs = torch.randn(12, 4, 32, generator=generator)
        train = dict(student=inputs[:8], teacher=.2*inputs[:8])
        valid = dict(student=inputs[8:], teacher=.2*inputs[8:])
        rng_before = copy.deepcopy(core.base.legacy.capture_rng_state())
        first = core.prefit_head(student.ap_head, train, valid, steps=12, batch=3, seed=8)
        # Global randomness must not influence the private minibatch sequence.
        torch.rand(111)
        second = core.prefit_head(head, train, valid, steps=12, batch=3, seed=8)
        self.assertEqual(first, second)
        self.assert_nested_equal(student.ap_head.state_dict(), head.state_dict())
        self.assertTrue(core.prefit_gate(1., .98))
        self.assertFalse(core.prefit_gate(1., 1.))
        self.assertFalse(core.prefit_gate(1., 1.1))
        self.assertFalse(core.prefit_gate(0., 0.))  # No reduction is measurable from perfect zero loss.
        for initial, final in ((-1., .1), (float('nan'), .1), (1., float('inf'))):
            with self.subTest(initial=initial, final=final), self.assertRaises((ValueError, FloatingPointError)):
                core.prefit_gate(initial, final)
        core.base.legacy.restore_rng_state(rng_before)

    def test_prefit_rejects_bad_steps_and_incompatible_feature_shapes(self):
        student, _, _ = self.pair()
        features = dict(student=torch.ones(2, 4, 32), teacher=torch.ones(2, 4, 32))
        for steps in (0, -1, True, 1.5):
            with self.subTest(steps=steps), self.assertRaises((ValueError, TypeError)):
                core.prefit_head(student.ap_head, features, features, steps=steps)
        bad = dict(student=features['student'], teacher=torch.ones(2, 3, 32))
        with self.assertRaises((ValueError, RuntimeError)):
            core.prefit_head(student.ap_head, bad, features, steps=1)

    def test_joint_baseline_is_bitwise_same_as_existing_fast_ema_fm_control(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        rng = copy.deepcopy(core.base.legacy.capture_rng_state())
        outputs = []
        for implementation in ('existing', 'diagnostic'):
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            opt = core.base.optimizer(student)
            core.base.legacy.restore_rng_state(rng)
            if implementation == 'existing':
                values = core.fast.update(student, teacher, opt, self.batches(), 'baseline', 200)
            else:
                values = core.joint_update(student, teacher, opt, self.batches(), 'baseline', 200)
            outputs.append(copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                optimizer=opt.state_dict(), rng=core.base.legacy.capture_rng_state())))
            self.assert_finite_tree(values)
            self.assertTrue(all(p.grad is None and p not in opt.state for p in student.ap_head.parameters()))
        self.assert_nested_equal(outputs[0], outputs[1])

    def test_random_and_prefit_arms_keep_official_update_and_draw_order(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        rng = copy.deepcopy(core.base.legacy.capture_rng_state())
        outputs = []
        for arm in ('random', 'prefit'):
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            opt = core.base.optimizer(student)
            core.base.legacy.restore_rng_state(rng)
            values = core.joint_update(student, teacher, opt, self.batches(), arm, 200)
            outputs.append(copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                optimizer=opt.state_dict(), rng=core.base.legacy.capture_rng_state())))
            self.assert_finite_tree(values)
            self.assertTrue(all(p.grad is not None and p in opt.state for p in student.ap_head.parameters()))
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assert_nested_equal(outputs[0], outputs[1])

    def test_exact_joint_resume_restores_optimizer_rng_sampler_and_warmup(self):
        for arm in ('baseline', 'random', 'prefit'):
            with self.subTest(arm=arm):
                core.base.seed_all(40)
                student, teacher, opt = self.pair()
                sampler = core.base.legacy.ShuffledMemmapSampler(7, 0)
                x = torch.randn(7, 4, 8, 8)
                y = torch.arange(7) % 3

                def advance(s, t, o, sam, step):
                    ids = sam.next_indices(4)
                    value = core.joint_update(s, t, o, [(x[ids[:2]], y[ids[:2]]),
                        (x[ids[2:]], y[ids[2:]])], arm, step)
                    return value, ids

                advance(student, teacher, opt, sampler, 199)
                saved = copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                    optimizer=opt.state_dict(), sampler=sampler.state_dict(),
                    rng=core.base.legacy.capture_rng_state()))
                expected_values, expected_ids = advance(student, teacher, opt, sampler, 200)
                expected = copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                    optimizer=opt.state_dict(), sampler=sampler.state_dict(),
                    rng=core.base.legacy.capture_rng_state()))
                resumed, resumed_teacher, resumed_opt = self.pair()
                resumed_sampler = core.base.legacy.ShuffledMemmapSampler(7, 123)
                resumed.load_state_dict(saved['model'])
                resumed_teacher.load_state_dict(saved['ema'])
                resumed_opt.load_state_dict(saved['optimizer'])
                resumed_sampler.load_state_dict(saved['sampler'])
                core.base.legacy.restore_rng_state(saved['rng'])
                actual_values, actual_ids = advance(resumed, resumed_teacher, resumed_opt, resumed_sampler, 200)
                self.assertEqual(expected_values, actual_values)
                np.testing.assert_array_equal(expected_ids, actual_ids)
                self.assert_nested_equal(expected, dict(model=resumed.state_dict(),
                    ema=resumed_teacher.state_dict(), optimizer=resumed_opt.state_dict(),
                    sampler=resumed_sampler.state_dict(), rng=core.base.legacy.capture_rng_state()))

    def test_scale_and_angle_metrics_separate_radial_from_directional_changes(self):
        target = torch.tensor([[[1., 0.], [0., 1.]]])
        scaled = metrics.feature_stats(2*target, target)
        self.assertAlmostEqual(scaled['cosine_mean'], 1.)
        self.assertAlmostEqual(scaled['angular_mse'], 0.)
        self.assertAlmostEqual(scaled['radial_mse'], scaled['mse'])
        rotated = metrics.feature_stats(torch.tensor([[[0., 1.], [-1., 0.]]]), target)
        self.assertAlmostEqual(rotated['cosine_mean'], 0.)
        self.assertAlmostEqual(rotated['radial_mse'], 0.)
        self.assertAlmostEqual(rotated['angular_mse'], rotated['mse'])
        for report in (scaled, rotated):
            self.assertLess(report['mse_decomposition_abs_error'], 1e-12)
            self.assert_finite_tree(report)
        drift = metrics.drift_metrics(2*target, target)
        self.assertAlmostEqual(drift['relative_l2'], 1.)
        self.assertAlmostEqual(drift['norm_ratio'], 2.)
        self.assertLess(drift['angle_degrees_mean'], 1e-5)  # acos magnifies float64 roundoff near one.

    def test_zero_norm_metrics_are_explicitly_undefined_not_nan(self):
        zeros = torch.zeros(2, 3, 4)
        features = metrics.feature_stats(zeros, zeros)
        drift = metrics.drift_metrics(zeros, zeros)
        self.assertIsNone(features['cosine_mean'])
        self.assertEqual(features['cosine_valid_fraction'], 0.)
        self.assertIsNone(features['token_norm_ratio'])
        self.assertIsNone(drift['relative_l2'])
        self.assertIsNone(drift['cosine_mean'])
        self.assertEqual(drift['rms_change'], 0.)
        self.assert_finite_tree(features)
        self.assert_finite_tree(drift)
        with self.assertRaises(FloatingPointError):
            metrics.feature_stats(zeros.fill_(float('nan')), torch.zeros_like(zeros))

    def test_real_tiny_workflow_prefit_three_arms_step_zero_resume_and_collect(self):
        # Only construction/size and the update budget are substituted. The
        # actual cache, prefit, gate, optimizer, probe, writer/resume and collector
        # execute; this does not stand in for pretrained/A100/400-step results.
        from experiments.sra_projector_diagnostics import run
        project = self.folder/'project'
        destination = project/'results/fixture'
        destination.mkdir(parents=True)
        generator = np.random.default_rng(9001)
        arrays = dict(latents=generator.normal(size=(280,4,8,8)).astype(np.float16),
                      labels=np.arange(280,dtype=np.int64)%365)
        split = dict(train=np.arange(256,dtype=np.int64))
        rows = dict(head_train=np.arange(8,dtype=np.int64),
                    head_valid=np.arange(264,272,dtype=np.int64),
                    monitor=np.arange(272,280,dtype=np.int64))
        cfg = dict(initial_checkpoint='fixture-unused.pt',steps=2,arms=list(core.ARMS),
                   purpose='tiny real-pipeline fixture',limits='not a GPU/FID result',sources={})

        def initialize(_checkpoint,device):
            core.base.seed_all(0)
            model = core.base.make_model(device,hidden=32,size=8,classes=365,heads=4,depth=12)
            teacher = copy.deepcopy(model).eval().requires_grad_(False)
            receipt = dict(initial_state_sha256=core.base.state_digest(model.state_dict()),fixture=True)
            core.base.seed_all(0)
            return model,teacher,receipt

        with patch.object(core,'STEPS',2), patch.object(core.fast,'initialize',side_effect=initialize), patch.object(run,'ROOT',project):
            prefit = core.prepare(project,destination,cfg,arrays,rows,device='cpu')
            self.assertTrue(prefit['gate_passed'])
            self.assertTrue(prefit['backbone_unchanged'] and prefit['teacher_unchanged'])
            self.assertEqual(core.prepare(project,destination,cfg,arrays,rows,device='cpu'),prefit)
            # Force interruption AFTER the real step0 checkpoint/observation.
            with patch.object(core,'joint_update',side_effect=RuntimeError('fixture preemption')):
                with self.assertRaisesRegex(RuntimeError,'fixture preemption'):
                    core.train(project,destination,cfg,'baseline',arrays,split,rows,device='cpu')
            initial = destination/'train/baseline/records/step_000000.json'
            original_step_zero = core.sha256(initial)
            for arm in core.ARMS:
                core.train(project,destination,cfg,arm,arrays,split,rows,device='cpu')
                folder = destination/'train'/arm
                self.assertIsNotNone(core.verified(folder,core.protocol(cfg,arm)))
                saved = torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
                self.assertEqual(saved['step'],2)
                self.assertIsNotNone(saved['previous'])
                self.assertEqual(saved['previous_step'],2)
            self.assertEqual(core.sha256(initial),original_step_zero)
            run.collect(destination,cfg,'COMPLETE')
            import json
            result = json.loads((destination/'SUMMARY.json').read_text())
            self.assertEqual(result['status'],'COMPLETE')
            self.assertEqual(set(result['arms']),set(core.ARMS))
            self.assertEqual(result['arms']['baseline']['initial']['overall']['velocity_mse'],
                             result['arms']['prefit']['initial']['overall']['velocity_mse'])
            self.assertIn('prefit_minus_random',result['deltas'])
            old = core.sha256(destination/'train/baseline/latest.pt')
            core.train(project,destination,cfg,'baseline',arrays,split,rows,device='cpu')
            self.assertEqual(core.sha256(destination/'train/baseline/latest.pt'),old)

    def probe_batches(self):
        generator = torch.Generator().manual_seed(123)
        return [dict(clean=torch.randn(2, 4, 8, 8, generator=generator),
                     labels=torch.tensor([0, 3]),
                     noise=torch.randn(2, 4, 8, 8, generator=generator),
                     sigma=torch.full((2,), sigma), delta=torch.tensor([.1, .15]),
                     bin=name)
                for sigma, name in ((.1, 'low'), (.8, 'high'))]

    def test_fixed_probe_preserves_every_mode_state_gradient_and_rng(self):
        student, teacher, _ = self.pair()
        student.train()
        student.blocks[1].eval()  # Mixed mode must be restored, not flattened.
        teacher.eval()
        teacher.blocks[4].train()
        modes = [(module, module.training) for model in (student, teacher) for module in model.modules()]
        before = copy.deepcopy(dict(student=student.state_dict(), teacher=teacher.state_dict(),
                                    rng=core.base.legacy.capture_rng_state()))
        batches = self.probe_batches()
        report, reference = metrics.evaluate_probe(student, teacher, batches)
        repeated, reference_again = metrics.evaluate_probe(student, teacher, batches, previous=reference)
        self.assert_finite_tree(report)
        self.assertEqual(set(report['by_bin']), {'low', 'high'})
        self.assertEqual(report['overall']['examples'], 4)
        self.assertEqual(report['overall']['alignment'], repeated['overall']['alignment'])
        self.assert_nested_equal(reference, reference_again)
        self.assert_nested_equal(before, dict(student=student.state_dict(), teacher=teacher.state_dict(),
                                             rng=core.base.legacy.capture_rng_state()))
        self.assertTrue(all(module.training == mode for module, mode in modes))
        self.assertTrue(all(p.grad is None for model in (student, teacher) for p in model.parameters()))
        self.assertTrue(all(not tensor.requires_grad and tensor.device.type == 'cpu'
                            for tensor in reference.values() if torch.is_tensor(tensor)))
        self.assertEqual(repeated['overall']['drift_from_previous']['teacher_raw']['relative_l2'], 0.)

    def test_probe_uses_same_noise_relative_teacher_offset_and_native_velocity_clock(self):
        student, teacher, _ = self.pair()
        batch = self.probe_batches()[1]
        with torch.no_grad():
            values = metrics.paired_features(student, teacher, **{name:batch[name]
                for name in ('clean', 'labels', 'noise', 'sigma', 'delta')})
            sigma, delta = batch['sigma'], batch['delta']
            shape = (-1, 1, 1, 1)
            ts = (sigma-delta).clamp(0, 1)
            with metrics.evaluation_modes(student, teacher):
                v, h2, _ = student((1-sigma.reshape(shape))*batch['clean']+
                    sigma.reshape(shape)*batch['noise'], 1-sigma, batch['labels'], ad=3)
                tv, h7, _ = teacher((1-ts.reshape(shape))*batch['clean']+
                    ts.reshape(shape)*batch['noise'], 1-ts, batch['labels'], ad=8)
            self.assertTrue(torch.equal(values['velocity'], v))
            self.assertTrue(torch.equal(values['teacher_velocity'], tv))
            self.assertTrue(torch.equal(values['student_raw'], h2))
            self.assertTrue(torch.equal(values['teacher_raw'], h7))
            self.assertTrue(torch.equal(values['projected'], student.ap_head(h2)))
            self.assertTrue(torch.equal(values['velocity_target'], batch['clean']-batch['noise']))
        self.assertGreater(float(ts.min()), .2, 'teacher must not be silently forced to low sigma')

    def test_probe_rejects_changed_inputs_or_bin_order_in_drift_comparison(self):
        student, teacher, _ = self.pair()
        batches = self.probe_batches()
        _, reference = metrics.evaluate_probe(student, teacher, batches)
        with self.assertRaises(ValueError):
            metrics.evaluate_probe(student, teacher, list(reversed(batches)), previous=reference)
        changed = copy.deepcopy(batches)
        changed[0]['noise'].add_(.01)
        with self.assertRaises(ValueError):
            metrics.evaluate_probe(student, teacher, changed, previous=reference)

    def test_fixed_batches_have_private_rng_fixed_noise_and_explicit_noise_bins(self):
        generator = torch.Generator().manual_seed(772)
        arrays = dict(latents=torch.randn(8, 4, 8, 8, generator=generator).numpy(),
                      labels=np.arange(8, dtype=np.int64) % 3)
        rows = np.arange(4, dtype=np.int64)
        rng = copy.deepcopy(core.base.legacy.capture_rng_state())
        first = core.fixed_batches(arrays, rows, 'cpu', seed=77, sigmas=(.1, .8), batch=2, classes=3)
        self.assert_nested_equal(rng, core.base.legacy.capture_rng_state())
        torch.rand(31)
        second = core.fixed_batches(arrays, rows, 'cpu', seed=77, sigmas=(.1, .8), batch=2, classes=3)
        self.assert_nested_equal(first, second)
        self.assertEqual(sum(len(value['clean']) for value in first), 8)
        observed = set()
        for value in first:
            self.assertEqual(value['clean'].shape, value['noise'].shape)
            self.assertTrue(torch.all(value['delta'] >= 0))
            self.assertTrue(torch.all(value['delta'] <= .2))
            self.assertTrue(torch.all(value['sigma'] == value['sigma'][0]))
            observed.add(round(float(value['sigma'][0]), 1))
            self.assertIn('bin', value)
        self.assertEqual(observed, {.1, .8})

    def split_fixture(self):
        # Same class-balanced original/hflip layout as the real SPC64 cache.
        offsets = np.arange(365, dtype=np.int64)*128
        arrays = dict(labels=np.repeat(np.arange(365, dtype=np.int64), 128),
                      source_rows=np.arange(365*128, dtype=np.int64))
        split = dict(probe_train=offsets.copy(), probe_valid=offsets+112,
                     train=np.concatenate([offset+np.arange(112) for offset in offsets]),
                     valid=np.concatenate([offset+np.arange(112, 128) for offset in offsets]))
        return arrays, split

    def test_prefit_train_valid_and_final_monitor_are_original_image_disjoint(self):
        arrays, split = self.split_fixture()
        chosen = core.diagnostic_rows(arrays, split, monitor_images=32)
        self.assertEqual(set(chosen), {'head_train', 'head_valid', 'monitor'})
        self.assertEqual(tuple(len(chosen[k]) for k in ('head_train', 'head_valid', 'monitor')), (365, 365, 32))
        groups = {key:set((arrays['source_rows'][ids]//2).tolist()) for key, ids in chosen.items()}
        for left, right in (('head_train', 'head_valid'), ('head_train', 'monitor'), ('head_valid', 'monitor')):
            self.assertFalse(groups[left] & groups[right])
        joint = set((arrays['source_rows'][split['train']]//2).tolist())
        self.assertFalse(joint & groups['head_valid'])
        self.assertFalse(joint & groups['monitor'])

    def test_split_guard_catches_flipped_duplicate_and_joint_monitor_leakage(self):
        arrays, split = self.split_fixture()
        changed = dict(arrays, source_rows=arrays['source_rows'].copy())
        # Row 114 is distinct in cache-index space, but points at the same
        # original as prefit-validation row 112 after source-row correction.
        changed['source_rows'][114] = 113
        with self.assertRaises(ValueError):
            core.diagnostic_rows(changed, split, monitor_images=32)
        joint_leak = dict(split, train=np.append(split['train'], 114))
        with self.assertRaises(ValueError):
            core.diagnostic_rows(arrays, joint_leak, monitor_images=32)
        no_monitor = dict(split, valid=split['probe_valid'].copy())
        with self.assertRaises(ValueError):
            core.diagnostic_rows(arrays, no_monitor, monitor_images=32)

    def test_three_arms_have_distinct_protocols_and_cannot_reuse_other_workflows(self):
        protocols = [core.protocol({'version':'diagnostic-v1'}, arm) for arm in core.ARMS]
        self.assertEqual(len({core.signature(value) for value in protocols}), 3)
        self.assertEqual([value['max_alignment'] for value in protocols], [0., .2, .2])
        self.assertEqual({value['steps'] for value in protocols}, {core.STEPS})
        changed = core.protocol({'version':'another-run'}, 'baseline')
        self.assertNotEqual(core.signature(protocols[0]), core.signature(changed))
        for arm in ('sra', 'previous-official', ''):
            with self.assertRaises(ValueError):
                core.protocol({}, arm)


if __name__ == '__main__':
    unittest.main()
