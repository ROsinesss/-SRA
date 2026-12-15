"""Real tiny pinned-SRA CPU checks; not a GPU, full-training, or FID claim."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.sra_fast_ema_pilot import core
from experiments.sra_official_pilot import core as original


ROOT = Path(__file__).resolve().parents[1]


class FastEMAPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        core.seed_all(19)
        self.temp = tempfile.TemporaryDirectory(prefix='sra_fast_ema_test_', dir=ROOT/'tmp')
        self.folder = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def pair(self):
        student = original.make_model('cpu', hidden=32, size=8, classes=3, heads=4, depth=12)
        teacher = copy.deepcopy(student).requires_grad_(False).eval()
        return student, teacher, core.optimizer(student)

    def batches(self):
        generator = torch.Generator().manual_seed(818)
        x = torch.randn(4, 4, 8, 8, generator=generator)
        y = torch.arange(4) % 3
        return [(x[:2], y[:2]), (x[2:], y[2:])]

    def assert_nested_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_nested_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_one_based_warmup_boundaries_and_invalid_inputs(self):
        expected = {1:0., 2:.2/199, 100:.2*99/199, 199:.2*198/199, 200:.2, 201:.2, 1000:.2}
        for step, value in expected.items():
            with self.subTest(step=step):
                self.assertAlmostEqual(core.alignment_weight('sra', step), value, places=15)
                self.assertEqual(core.alignment_weight('baseline', step), 0.)
        for arm, step in [('unknown', 1), ('sra', 0), ('sra', -1), ('sra', 1.5),
                          ('sra', True), ('baseline', 0)]:
            with self.subTest(arm=arm, step=step), self.assertRaises((ValueError, TypeError)):
                core.alignment_weight(arm, step)

    def test_zero_auxiliary_step_is_exactly_fm_only_for_both_arms(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        initial_rng = copy.deepcopy(core.legacy.capture_rng_state())
        outputs = []
        for arm in ('baseline', 'sra'):
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            opt = core.optimizer(student)
            core.legacy.restore_rng_state(initial_rng)
            values = core.update(student, teacher, opt, self.batches(), arm, 1)
            head = tuple(student.ap_head.parameters())
            self.assertFalse(values['head_has_grad'])
            self.assertEqual(values['alignment_weight'], 0.)
            self.assertEqual(values['objective'], values['fm'])
            self.assertTrue(all(p.grad is None and p not in opt.state for p in head))
            self.assert_nested_equal(initial['ap_head.linear1.weight'], student.ap_head.state_dict()['linear1.weight'])
            outputs.append(copy.deepcopy(dict(values=values, model=student.state_dict(),
                ema=teacher.state_dict(), optimizer=opt.state_dict(), rng=core.legacy.capture_rng_state())))
        self.assert_nested_equal(outputs[0], outputs[1])

    def test_nonzero_warmup_auxiliary_owns_head_gradient(self):
        student, teacher, opt = self.pair()
        head_before = copy.deepcopy(student.ap_head.state_dict())
        values = core.update(student, teacher, opt, self.batches(), 'sra', 2)
        self.assertEqual(values['step'], 2)
        self.assertAlmostEqual(values['alignment_weight'], .2/199, places=15)
        self.assertEqual(values['ema_decay'], .99)
        self.assertTrue(values['head_has_grad'])
        self.assertTrue(all(p.grad is not None and p in opt.state for p in student.ap_head.parameters()))
        self.assertTrue(any(not torch.equal(value, student.ap_head.state_dict()[name])
                            for name, value in head_before.items()))
        self.assertAlmostEqual(values['objective'], values['fm']+values['alignment_weight']*values['alignment'], places=13)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in teacher.parameters()))
        self.assertTrue(math.isfinite(values['preclip_grad_norm']))

    def test_paired_arms_keep_same_official_loss_draw_order(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        initial_rng = copy.deepcopy(core.legacy.capture_rng_state())
        outputs, rngs = [], []
        for arm in ('baseline', 'sra'):
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            core.legacy.restore_rng_state(initial_rng)
            outputs.append(core.update(student, teacher, core.optimizer(student), self.batches(), arm, 100))
            rngs.append(copy.deepcopy(core.legacy.capture_rng_state()))
        self.assertEqual(outputs[0]['fm'], outputs[1]['fm'])
        self.assertEqual(outputs[0]['alignment'], outputs[1]['alignment'])
        self.assert_nested_equal(rngs[0], rngs[1])

    def test_fast_ema_is_once_after_the_accumulated_optimizer_step(self):
        student, teacher, opt = self.pair()
        before = {name:p.detach().clone() for name, p in teacher.named_parameters()}
        values = core.update(student, teacher, opt, self.batches(), 'sra', 200)
        self.assertEqual(values['ema_decay'], .99)
        self.assertEqual(values['alignment_weight'], .2)
        actual_params = dict(student.named_parameters())
        for name, value in teacher.named_parameters():
            expected = before[name].clone().mul_(.99).add_(actual_params[name].detach(), alpha=1-.99)
            self.assertTrue(torch.equal(value, expected), name)
        name = 'final_layer.linear.bias'
        value = dict(teacher.named_parameters())[name]
        old_slow = before[name].clone().mul_(.9999).add_(actual_params[name].detach(), alpha=1-.9999)
        self.assertFalse(torch.equal(value, before[name]), 'no-op teacher must fail')
        self.assertFalse(torch.equal(value, old_slow), 'old slow EMA must fail')
        self.assertFalse(teacher.training)

    def test_raw_baseline_update_is_unchanged_from_original_fm_control(self):
        student, teacher, _ = self.pair()
        initial = copy.deepcopy(student.state_dict())
        initial_rng = copy.deepcopy(core.legacy.capture_rng_state())
        results = []
        for implementation in ('original', 'fast'):
            student.load_state_dict(initial)
            teacher.load_state_dict(initial)
            opt = core.optimizer(student)
            core.legacy.restore_rng_state(initial_rng)
            if implementation == 'original':
                values = original.update(student, teacher, opt, self.batches(), 'baseline')
            else:
                values = core.update(student, teacher, opt, self.batches(), 'baseline', 200)
            results.append(copy.deepcopy(dict(model=student.state_dict(), optimizer=opt.state_dict(),
                rng=core.legacy.capture_rng_state(), fm=values['fm'], alignment=values['alignment'],
                objective=values['objective'], grad_norm=values['preclip_grad_norm'])))
        self.assert_nested_equal(results[0], results[1])

    def test_exact_resume_crosses_warmup_boundary_using_saved_global_step(self):
        for arm in ('baseline', 'sra'):
            with self.subTest(arm=arm):
                core.seed_all(40)
                student, teacher, opt = self.pair()
                data = torch.randn(7, 4, 8, 8)
                labels = torch.arange(7) % 3
                sampler = core.legacy.ShuffledMemmapSampler(len(data), 0)

                def advance(s, t, o, sampler_, step):
                    rows = sampler_.next_indices(4)
                    return core.update(s, t, o, [(data[rows[:2]], labels[rows[:2]]),
                        (data[rows[2:]], labels[rows[2:]])], arm, step), rows

                first, _ = advance(student, teacher, opt, sampler, 199)
                self.assertEqual(first['step'], 199)
                path = self.folder/(arm+'_resume.pt')
                core.save_torch(path, dict(step=199, model=student.state_dict(), ema=teacher.state_dict(),
                    optimizer=opt.state_dict(), rng=core.legacy.capture_rng_state(), sampler=sampler.state_dict()))
                expected_value, expected_rows = advance(student, teacher, opt, sampler, 200)
                expected = copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                    optimizer=opt.state_dict(), rng=core.legacy.capture_rng_state(), sampler=sampler.state_dict()))
                resumed, resumed_teacher, resumed_opt = self.pair()
                resumed_sampler = core.legacy.ShuffledMemmapSampler(len(data), 999)
                saved = torch.load(path, map_location='cpu', weights_only=False)
                resumed.load_state_dict(saved['model'])
                resumed_teacher.load_state_dict(saved['ema'])
                resumed_opt.load_state_dict(saved['optimizer'])
                resumed_sampler.load_state_dict(saved['sampler'])
                core.legacy.restore_rng_state(saved['rng'])
                actual_value, actual_rows = advance(resumed, resumed_teacher, resumed_opt,
                    resumed_sampler, saved['step']+1)
                actual = dict(model=resumed.state_dict(), ema=resumed_teacher.state_dict(),
                    optimizer=resumed_opt.state_dict(), rng=core.legacy.capture_rng_state(), sampler=resumed_sampler.state_dict())
                np.testing.assert_array_equal(expected_rows, actual_rows)
                self.assertEqual(expected_value, actual_value)
                self.assertEqual(actual_value['step'], 200)
                self.assertEqual(actual_value['alignment_weight'], .2 if arm == 'sra' else 0.)
                self.assert_nested_equal(expected, actual)

    def test_initial_sync_checks_exact_full_state_and_expected_hash(self):
        student, teacher, _ = self.pair()
        student.register_buffer('sync_test_buffer', torch.tensor([3.]))
        teacher.register_buffer('sync_test_buffer', torch.tensor([3.]))
        digest = original.state_digest(student.state_dict())
        receipt = core.assert_initial_sync(student, teacher, expected_hash=digest)
        self.assertEqual(receipt['status'], 'EXACT_ALL_STATE')
        self.assertEqual(receipt['tensors'], len(student.state_dict()))
        self.assertEqual(receipt['student_state_sha256'], digest)
        self.assertEqual(receipt['teacher_state_sha256'], digest)
        key = 'y_embedder.embedding_table.weight'
        self.assertEqual(receipt['class_embedding_shape'], list(student.state_dict()[key].shape))
        self.assertEqual(receipt['class_embedding_sha256'], original.state_digest({key:student.state_dict()[key]}))
        with self.assertRaises(ValueError):
            core.assert_initial_sync(student, teacher, expected_hash='0'*64)
        # All state, not merely generator weights, must be covered.
        for name in ('y_embedder.embedding_table.weight', 'ap_head.linear1.weight',
                     'pos_embed', 'sync_test_buffer'):
            with self.subTest(name=name):
                teacher.load_state_dict(student.state_dict())
                with torch.no_grad():
                    teacher.state_dict()[name].reshape(-1)[0].add_(1.)
                with self.assertRaises(ValueError):
                    core.assert_initial_sync(student, teacher, expected_hash=digest)

    def test_initial_sync_rejects_missing_state_key(self):
        student, teacher, _ = self.pair()
        student.register_buffer('student_only_buffer', torch.tensor([1.]))
        with self.assertRaises(ValueError):
            core.assert_initial_sync(student, teacher)

    def test_original_sra_loss_settings_are_not_silently_changed(self):
        criterion = core.base.make_loss()
        self.assertEqual((criterion.block_out_s, criterion.block_out_t, criterion.t_max), (3, 8, .2))
        self.assertEqual(criterion.loss_type, 'sml1')
        student, teacher, opt = self.pair()
        group = opt.param_groups[0]
        self.assertEqual((group['lr'], group['betas'], group['eps'], group['weight_decay']),
                         (1e-4, (.9, .999), 1e-8, 0.))
        for arm, batches, step in [('wrong', self.batches(), 1), ('baseline', [], 1),
                                   ('sra', self.batches(), 0)]:
            with self.assertRaises((ValueError, TypeError)):
                core.update(student, teacher, opt, batches, arm, step)

    def test_run_configuration_cannot_mutate_existing_protocol(self):
        from experiments.sra_fast_ema_pilot import run
        folder = self.folder/'run'
        folder.mkdir()
        cfg = dict(version='fast_ema_test_fixture', steps=1000,
            alignment=dict(ema_decay=.99, warmup_steps=200, coefficient=.2))
        run.original.check_cfg(folder, cfg)
        run.original.check_cfg(folder, cfg)
        for changed in (dict(cfg, steps=999), dict(cfg, alignment=dict(cfg['alignment'], ema_decay=.9999)),
                        dict(cfg, alignment=dict(cfg['alignment'], warmup_steps=0))):
            with self.assertRaisesRegex(ValueError, 'changed'):
                run.original.check_cfg(folder, changed)
        unowned = self.folder/'unowned'
        unowned.mkdir()
        (unowned/'unrelated.txt').write_text('preserve', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Unowned nonempty'):
            run.original.check_cfg(unowned, cfg)

    def test_training_protocol_records_schedule_and_new_workflow(self):
        cfg = dict(version='fixture', seed=0, steps=1000,
            alignment=dict(ema_decay=.99, warmup_steps=200))
        for arm in ('baseline', 'sra'):
            protocol = core.training_protocol(cfg, arm)
            self.assertEqual(protocol['workflow'], core.signature(cfg))
            self.assertEqual(protocol['steps'], 1000)
            self.assertEqual(protocol['arm'], arm)
            self.assertEqual(protocol['ema_decay'], .99)
            self.assertEqual(protocol['warmup_updates'], 200)
            self.assertEqual(protocol['auxiliary_max'], .2 if arm == 'sra' else 0.)


if __name__ == '__main__':
    unittest.main()
