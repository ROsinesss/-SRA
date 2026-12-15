"""CPU real-path updates, restored Top64 moments, and continuation boundaries."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from experiments.sra_top64_cosine_5k import core


ROOT = Path(__file__).resolve().parents[1]


class Top64CosineCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='top64_cosine_core_', dir=ROOT/'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.rows = np.arange(530, dtype=np.int64)
        rng = np.random.default_rng(39)
        self.arrays = dict(latents=rng.standard_normal((530, 4, 4, 4), dtype=np.float32),
                           labels=np.arange(530, dtype=np.int64) % 3)
        self.source_cfg = dict(version='tiny_top64_fixture', steps=1000, seed=0,
            initial_checkpoint='fixture.pt', ablation_mode='top64',
            target=dict(ablation_mode='top64', top_k=64, epsilon=.05,
                        shallow_h=2, deep_h=10, student_h=2))

    def initialize(self, checkpoint=None, device='cpu', hidden=16):
        core.seed_all(48)
        model = core.base.make_model(device, hidden=hidden, size=4, classes=3, heads=2, depth=12)
        # Nontrivial residual-stream propagation, unlike zero adaLN initialization.
        with torch.no_grad():
            for block in model.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            model.final_layer.linear.weight.normal_(std=.02)
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        receipt = dict(initial_state_sha256=core.base.state_digest(model.state_dict()),
                       initial_teacher_sync=core.fast.assert_initial_sync(model, teacher))
        core.seed_all(0)
        return model, teacher, receipt

    def advance(self, model, teacher, opt, sampler, stats, step):
        ids = self.rows[sampler.next_indices(256)]
        batches = [(torch.from_numpy(self.arrays['latents'][r].copy()),
                    torch.from_numpy(self.arrays['labels'][r].copy()))
                   for r in (ids[o:o+8] for o in range(0, 256, 8))]
        return core.update(model, teacher, opt, batches, stats, step)

    def equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b), 'tensor mismatch')
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for name in a:
                self.equal(a[name], b[name])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.equal(x, y)
        else:
            self.assertEqual(a, b)

    def snapshot(self, model, teacher, opt, sampler, stats):
        return copy.deepcopy(dict(model=model.state_dict(), ema=teacher.state_dict(),
            optimizer=opt.state_dict(), sampler=sampler.state_dict(),
            statistics=stats.state_dict(), rng=core.legacy.capture_rng_state()))

    def make_source(self, declared_step=1000):
        """Two real updates; counter relabeling tests global boundaries cheaply.

        This synthetic fixture does NOT pretend to reproduce 1000 training
        updates. All segmented/unsegmented comparisons start at the SAME state.
        """
        model, teacher, receipt = self.initialize()
        opt = core.optimizer(model)
        sampler = core.legacy.ShuffledMemmapSampler(len(self.rows), 0)
        stats = core.make_statistics(self.source_cfg, 'cpu', dim=16)
        for step in (1, 2):
            self.advance(model, teacher, opt, sampler, stats, step)
        self.relabel(stats, declared_step)
        protocol = dict(core.ablation.training_protocol(self.source_cfg), steps=declared_step)
        folder = self.root/'source/train/sra'
        folder.mkdir(parents=True)
        sig = core.signature(protocol)
        core.atomic_json(folder/'metadata.json', dict(signature=sig, protocol=protocol, initialization=receipt))
        core.save_torch(folder/'latest.pt', dict(step=declared_step, signature=sig,
            initialization=receipt, **self.snapshot(model, teacher, opt, sampler, stats)))
        core.save_torch(folder/'checkpoint_final.pt', dict(step=declared_step, signature=sig,
            model=model.state_dict(), ema=teacher.state_dict()))
        core.save_torch(folder/'statistics.pt', dict(signature=sig, statistics=stats.state_dict()))
        self.reseal(folder, protocol, declared_step)
        return folder/'latest.pt', protocol, receipt, model, teacher, opt, sampler, stats

    def relabel(self, stats, step):
        state = stats.state_dict()
        state['updates'] = step
        state['refresh_step'] = max(1, step//50*50)
        state['diagnostics']['refresh_step'] = state['refresh_step']
        state['total_tokens'] = step*1024
        stats.load_state_dict(state)

    def reseal(self, folder, protocol, step):
        names = ['metadata.json', 'latest.pt', 'checkpoint_final.pt', 'statistics.pt']
        core.atomic_json(folder/'TRAIN_DONE.json', dict(signature=core.signature(protocol), step=step,
            files={name:core.sha256(folder/name) for name in names}))

    def cfg(self, source, protocol, receipt, target=1002):
        return dict(self.source_cfg, version='tiny_top64_continuation', steps=target,
            alignment_schedule=copy.deepcopy(core.ALIGNMENT_SCHEDULE),
            continuation=dict(start_step=protocol['steps'], target_step=target,
                sources={'sra':dict(relative=source.relative_to(self.root).as_posix(),
                    signature=core.signature(protocol), latest_sha256=core.sha256(source), initialization=receipt)}))

    def test_cosine_absolute_endpoints_and_monotone_values(self):
        self.assertEqual(core.alignment_weight(1), 0.)
        self.assertEqual(core.alignment_weight(200), .2)
        self.assertEqual(core.alignment_weight(1000), .2)
        self.assertEqual(core.alignment_weight(3000), .1)
        self.assertEqual(core.alignment_weight(5000), 0.)
        self.assertEqual(core.alignment_weight(5001), 0.)
        weights = [core.alignment_weight(k) for k in range(1000, 5001)]
        self.assertTrue(all(a >= b >= 0 for a, b in zip(weights, weights[1:])))
        self.assertGreater(core.alignment_weight(1001), .1999)
        for bad in (True, 0, -1, 2.3, '1000'):
            with self.assertRaises(ValueError):
                core.alignment_weight(bad)

    def test_before_cosine_matches_original_full_ambient_top64_update(self):
        # D=80>K=64 also detects an accidental student-Q/nullspace change.
        model, teacher = self.initialize(hidden=80)[:2]
        opt = core.optimizer(model)
        stats = core.make_statistics(self.source_cfg, 'cpu', dim=80)
        sampler = core.legacy.ShuffledMemmapSampler(len(self.rows), 0)
        initial = self.snapshot(model, teacher, opt, sampler, stats)
        original = core.ablation.update
        ids = self.rows[sampler.next_indices(256)]
        batches = [(torch.from_numpy(self.arrays['latents'][ids].copy()),
                    torch.from_numpy(self.arrays['labels'][ids].copy()))]
        original(model, teacher, opt, batches, stats, 1)
        expected = self.snapshot(model, teacher, opt, sampler, stats)
        model.load_state_dict(initial['model']); teacher.load_state_dict(initial['ema'])
        opt.load_state_dict(initial['optimizer']); stats.load_state_dict(initial['statistics'])
        core.legacy.restore_rng_state(initial['rng'])
        # Draw the same sampler permutation before the update, as above.
        sampler.load_state_dict(initial['sampler']); sampler.next_indices(256)
        core.update(model, teacher, opt, batches, stats, 1)
        self.equal(expected, self.snapshot(model, teacher, opt, sampler, stats))
        # Positive auxiliary weight must match as well; FM-only parity alone
        # would not detect a changed loss or accidental student-Q projection.
        before_two = self.snapshot(model, teacher, opt, sampler, stats)
        original(model, teacher, opt, batches, stats, 2)
        expected_two = self.snapshot(model, teacher, opt, sampler, stats)
        model.load_state_dict(before_two['model']); teacher.load_state_dict(before_two['ema'])
        opt.load_state_dict(before_two['optimizer']); stats.load_state_dict(before_two['statistics'])
        sampler.load_state_dict(before_two['sampler'])
        core.legacy.restore_rng_state(before_two['rng'])
        core.update(model, teacher, opt, batches, stats, 2)
        self.equal(expected_two, self.snapshot(model, teacher, opt, sampler, stats))
        self.assertIs(core.TeacherTargetClock, core.ablation.TeacherTargetClock)
        self.assertEqual(stats.VERSION, 2)
        self.assertEqual(stats.summary()['transform_rank'], 64)

    def test_real_global256_uninterrupted_equals_two_exact_continuation_boundaries(self):
        source, source_proto, receipt, model, teacher, opt, sampler, stats = self.make_source()
        source_bytes = {p:core.sha256(p) for p in source.parent.iterdir()}
        for step in range(1001, 1005):
            self.advance(model, teacher, opt, sampler, stats, step)
        expected = self.snapshot(model, teacher, opt, sampler, stats)
        cfg = self.cfg(source, source_proto, receipt)
        run = self.root/'stage_a'
        with mock.patch.object(core, 'initialize', side_effect=self.initialize):
            core.train(self.root, run, cfg, 'sra', self.arrays, self.rows, source, source_proto, device='cpu')
        first_proto = core.training_protocol(cfg)
        first = run/'train/sra'
        self.assertTrue(core.verified_training(first, first_proto))
        newcfg = self.cfg(first/'latest.pt', first_proto, receipt, target=1004)
        run_b = self.root/'stage_b'
        # Mimic evaluation/smoke RNG consumption between milestones. Restore
        # must discard it rather than change the second segment's training.
        core.seed_all(273); torch.randn(11); np.random.normal(size=11)
        with mock.patch.object(core, 'initialize', side_effect=self.initialize):
            core.train(self.root, run_b, newcfg, 'sra', self.arrays, self.rows,
                       first/'latest.pt', first_proto, device='cpu')
        last = run_b/'train/sra'
        actual = torch.load(last/'latest.pt', map_location='cpu', weights_only=False)
        self.equal(expected, {key:actual[key] for key in expected})
        self.equal(actual['statistics'], torch.load(last/'statistics.pt', weights_only=True)['statistics'])
        self.assertEqual(source_bytes, {p:core.sha256(p) for p in source.parent.iterdir()})
        row = json.loads((last/'records/step_001003.json').read_text())
        self.assertEqual(row['statistics_used']['updates'], 1002)
        self.assertEqual(row['statistics_after']['updates'], 1003)
        self.assertEqual(row['alignment_weight'], core.alignment_weight(1003))
        with mock.patch.object(core, 'initialize', side_effect=AssertionError('must skip')):
            core.train(self.root, run_b, newcfg, 'sra', self.arrays, self.rows,
                       first/'latest.pt', first_proto, device='cpu')

    def test_interrupted_local_latest_restores_statistics_optimizer_and_rng(self):
        source, proto, receipt, model, teacher, opt, sampler, stats = self.make_source()
        for step in range(1001, 1004):
            self.advance(model, teacher, opt, sampler, stats, step)
        expected = self.snapshot(model, teacher, opt, sampler, stats)
        cfg = self.cfg(source, proto, receipt, target=1003)
        run = self.root/'interrupted'
        real_update = core.update
        def interrupt(*args):
            if args[-1] == 1002:
                raise RuntimeError('intentional interruption after saved 1001')
            return real_update(*args)
        with mock.patch.object(core, 'initialize', side_effect=self.initialize), \
             mock.patch.object(core, 'update', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, 'intentional interruption'):
                core.train(self.root, run, cfg, 'sra', self.arrays, self.rows, source, proto, device='cpu')
        saved = torch.load(run/'train/sra/latest.pt', weights_only=False)
        self.assertEqual(saved['step'], 1001)
        self.assertEqual(saved['statistics']['updates'], 1001)
        with mock.patch.object(core, 'initialize', side_effect=self.initialize):
            core.train(self.root, run, cfg, 'sra', self.arrays, self.rows, source, proto, device='cpu')
        actual = torch.load(run/'train/sra/latest.pt', weights_only=False)
        self.equal(expected, {key:actual[key] for key in expected})

    def test_zero_endpoint_is_fm_only_and_leaves_existing_head_adam_untouched(self):
        _, _, _, model, teacher, opt, sampler, stats = self.make_source()
        self.relabel(stats, 4999)
        old_head = copy.deepcopy(model.ap_head.state_dict())
        old_opt = {name:copy.deepcopy(opt.state[p]) for name, p in model.ap_head.named_parameters()}
        row = self.advance(model, teacher, opt, sampler, stats, 5000)
        self.assertEqual(row['alignment_weight'], 0.)
        self.assertFalse(row['head_has_grad'])
        self.assertEqual(row['weighted_alignment'], 0.)
        self.equal(old_head, model.ap_head.state_dict())
        self.equal(old_opt, {name:opt.state[p] for name, p in model.ap_head.named_parameters()})
        self.assertEqual(stats.updates, 5000)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_source_final_optional_but_full_latest_and_statistics_are_mandatory(self):
        source, proto, receipt, model, teacher, opt, sampler, stats = self.make_source()
        cfg = self.cfg(source, proto, receipt)
        source.with_name('checkpoint_final.pt').unlink()
        step = core.load_for_continuation(self.root, cfg, 'sra', model, teacher, opt,
            sampler, source, proto, receipt, stats)
        self.assertEqual(step, 1000)
        original = torch.load(source, weights_only=False)
        for change in ('statistics_missing', 'statistics_counter', 'wrong_mode', 'missing_rng', 'bad_adam'):
            saved = copy.deepcopy(original)
            if change == 'statistics_missing':
                del saved['statistics']
            elif change == 'statistics_counter':
                saved['statistics']['updates'] = 999
            elif change == 'wrong_mode':
                saved['statistics']['config']['mode'] = 'residual_only'
            elif change == 'missing_rng':
                del saved['rng']['torch_cpu']
            else:
                saved['optimizer']['param_groups'][0]['lr'] = 1e-3
            core.save_torch(source, saved)
            # The large source final file is intentionally not needed. Reseal
            # only the changed latest receipt, preserving its historical hash.
            done = json.loads(source.with_name('TRAIN_DONE.json').read_text())
            done['files']['latest.pt'] = core.sha256(source)
            core.atomic_json(source.with_name('TRAIN_DONE.json'), done)
            changed_cfg = self.cfg(source, proto, receipt)
            with self.subTest(change=change), self.assertRaises((ValueError, KeyError)):
                core.load_for_continuation(self.root, changed_cfg, 'sra', model, teacher,
                    opt, sampler, source, proto, receipt, stats)

    def test_receipt_tampering_and_configuration_changes_fail_closed(self):
        source, proto, receipt, *_ = self.make_source()
        cfg = self.cfg(source, proto, receipt)
        for key, value in (('start_step', 999), ('target_step', 5001)):
            wrong = copy.deepcopy(cfg); wrong['continuation'][key] = value
            if key == 'target_step':
                wrong['steps'] = value
            with self.assertRaises(ValueError):
                core.training_protocol(wrong)
        wrong = copy.deepcopy(cfg); wrong['alignment_schedule']['end_step'] = 3000
        with self.assertRaises(ValueError):
            core.training_protocol(wrong)
        wrong = copy.deepcopy(cfg); wrong['ablation_mode'] = 'residual_only'
        wrong['target']['ablation_mode'] = 'residual_only'
        with self.assertRaises(ValueError):
            core.training_protocol(wrong)
        wrong = copy.deepcopy(cfg); wrong['target']['epsilon'] = .1
        with self.assertRaises(ValueError):
            core.training_protocol(wrong)
        with self.assertRaises(ValueError):
            core.training_protocol(cfg, 'baseline')
        with source.open('ab') as stream:
            stream.write(b'tamper')
        with self.assertRaises(ValueError):
            core.validate_source(self.root, cfg, 'sra', source, proto, receipt)


if __name__ == '__main__':
    unittest.main()
