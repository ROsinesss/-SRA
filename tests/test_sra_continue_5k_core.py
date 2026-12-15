"""Real 12-block CPU updates and full-state continuation, not FID claims."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from unittest import mock
import unittest

import numpy as np
import torch

from experiments.sra_continue_5k import core


ROOT = Path(__file__).resolve().parents[1]


class ContinuationCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sra_continue_core_', dir=ROOT/'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.rows = np.arange(530, dtype=np.int64)
        generator = np.random.default_rng(713)
        self.arrays = dict(latents=generator.standard_normal((530, 4, 4, 4), dtype=np.float32),
                           labels=np.arange(530, dtype=np.int64) % 3)
        self.source_cfg = dict(version='tiny_fixture', steps=1000, seed=0,
                               initial_checkpoint='fixture.pt')

    def initialize(self, checkpoint=None, device='cpu'):
        core.seed_all(38)
        model = core.base.make_model(device, hidden=16, size=4, classes=3, heads=2, depth=12)
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        receipt = dict(initial_state_sha256=core.base.state_digest(model.state_dict()),
                       initial_teacher_sync=core.fast.assert_initial_sync(model, teacher))
        core.seed_all(0)
        return model, teacher, receipt

    def advance(self, model, teacher, opt, sampler, arm, step):
        rows = self.rows[sampler.next_indices(256)]
        batches = [(torch.from_numpy(self.arrays['latents'][rows[offset:offset+8]].copy()),
                    torch.from_numpy(self.arrays['labels'][rows[offset:offset+8]].copy()))
                   for offset in range(0, 256, 8)]
        return core.fast.update(model, teacher, opt, batches, arm, step)

    def snapshot(self, model, teacher, opt, sampler):
        return copy.deepcopy(dict(model=model.state_dict(), ema=teacher.state_dict(),
            optimizer=opt.state_dict(), sampler=sampler.state_dict(), rng=core.legacy.capture_rng_state()))

    def equal(self, left, right):
        if torch.is_tensor(left):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for name in left:
                self.equal(left[name], right[name])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.equal(a, b)
        else:
            self.assertEqual(left, right)

    def make_source(self, arm, declared_step=2):
        """Two real updates; declared_step override only tests global-step gating."""
        model, teacher, initialization = self.initialize()
        opt = core.optimizer(model)
        sampler = core.legacy.ShuffledMemmapSampler(len(self.rows), 0)
        for step in (1, 2):
            self.advance(model, teacher, opt, sampler, arm, step)
        protocol = dict(core.fast.training_protocol(self.source_cfg, arm), steps=declared_step)
        folder = self.root/'source'/'train'/arm
        folder.mkdir(parents=True)
        sig = core.signature(protocol)
        core.atomic_json(folder/'metadata.json', dict(signature=sig, protocol=protocol,
            initialization=initialization))
        core.save_torch(folder/'latest.pt', dict(step=declared_step, signature=sig,
            initialization=initialization, **self.snapshot(model, teacher, opt, sampler)))
        core.save_torch(folder/'checkpoint_final.pt', dict(step=declared_step, signature=sig,
            model=model.state_dict(), ema=teacher.state_dict()))
        self.reseal(folder, protocol, declared_step)
        return folder/'latest.pt', protocol, initialization, model, teacher, opt, sampler

    def reseal(self, folder, protocol, step):
        files = ['metadata.json', 'latest.pt', 'checkpoint_final.pt']
        core.atomic_json(folder/'TRAIN_DONE.json', dict(signature=core.signature(protocol), step=step,
            files={name:core.sha256(folder/name) for name in files}))

    def configure(self, source, source_protocol, initialization, start=2, target=4):
        arm = source_protocol['arm']
        return dict(self.source_cfg, version='tiny_continuation_fixture', steps=target,
            continuation=dict(start_step=start, target_step=target,
                sources={arm:dict(relative=source.relative_to(self.root).as_posix(),
                    signature=core.signature(source_protocol), latest_sha256=core.sha256(source),
                    initialization=initialization)}))

    def test_real_global256_uninterrupted_equals_two_continuation_boundaries(self):
        for arm in ('baseline', 'sra'):
            with self.subTest(arm=arm):
                source, source_protocol, receipt, model, teacher, opt, sampler = self.make_source(arm)
                original_files = {p:core.sha256(p) for p in source.parent.iterdir()}
                for step in range(3, 7):
                    self.advance(model, teacher, opt, sampler, arm, step)
                expected = self.snapshot(model, teacher, opt, sampler)
                cfg = self.configure(source, source_protocol, receipt)
                run4 = self.root/'four'/arm
                with mock.patch.object(core, 'initialize', side_effect=self.initialize):
                    core.train(self.root, run4, cfg, arm, self.arrays, self.rows,
                               source, source_protocol, device='cpu')
                folder4 = run4/'train'/arm
                protocol4 = core.training_protocol(cfg, arm)
                self.assertIsNotNone(core.verified_training(folder4, protocol4))
                saved4 = torch.load(folder4/'latest.pt', map_location='cpu', weights_only=False)
                self.assertEqual(saved4['step'], 4)
                cfg6 = self.configure(folder4/'latest.pt', protocol4, receipt, start=4, target=6)
                run6 = self.root/'six'/arm
                with mock.patch.object(core, 'initialize', side_effect=self.initialize):
                    core.train(self.root, run6, cfg6, arm, self.arrays, self.rows,
                               folder4/'latest.pt', protocol4, device='cpu')
                folder6 = run6/'train'/arm
                actual = torch.load(folder6/'latest.pt', map_location='cpu', weights_only=False)
                self.assertEqual(actual['step'], 6)
                self.equal(expected, {name:actual[name] for name in expected})
                self.assertEqual(original_files, {p:core.sha256(p) for p in source.parent.iterdir()})
                before = {p:core.sha256(p) for p in folder6.rglob('*') if p.is_file()}
                # An already-completed stage does not initialize or update anything.
                with mock.patch.object(core, 'initialize', side_effect=AssertionError('must skip')):
                    core.train(self.root, run6, cfg6, arm, self.arrays, self.rows,
                               folder4/'latest.pt', protocol4, device='cpu')
                self.assertEqual(before, {p:core.sha256(p) for p in folder6.rglob('*') if p.is_file()})

    def test_global_1001_retains_full_alignment_and_existing_teacher(self):
        source, source_protocol, receipt, model, teacher, opt, sampler = self.make_source('sra', declared_step=1000)
        cfg = self.configure(source, source_protocol, receipt, start=1000, target=1001)
        expected_values = self.advance(model, teacher, opt, sampler, 'sra', 1001)
        expected = self.snapshot(model, teacher, opt, sampler)
        run = self.root/'global1001'
        with mock.patch.object(core, 'initialize', side_effect=self.initialize):
            core.train(self.root, run, cfg, 'sra', self.arrays, self.rows, source, source_protocol, device='cpu')
        actual = torch.load(run/'train/sra/latest.pt', map_location='cpu', weights_only=False)
        self.equal(expected, {name:actual[name] for name in expected})
        record = json.loads((run/'train/sra/records/step_001001.json').read_text())
        self.assertEqual(record['alignment_weight'], .2)
        self.assertEqual(record['ema_decay'], .99)
        self.assertEqual(record['fm'], expected_values['fm'])
        self.assertEqual(record['alignment'], expected_values['alignment'])

    def test_local_interruption_resumes_latest_without_replaying_saved_update(self):
        source, source_protocol, receipt, model, teacher, opt, sampler = self.make_source('sra')
        for step in range(3, 7):
            self.advance(model, teacher, opt, sampler, 'sra', step)
        expected = self.snapshot(model, teacher, opt, sampler)
        cfg = self.configure(source, source_protocol, receipt, target=6)
        run = self.root/'interrupted'
        calls = []
        def interrupt(*args):
            calls.append(args[-1])
            if args[-1] == 4:
                raise RuntimeError('deliberate interruption after saved step 3')
            return core.fast.update(*args)
        with mock.patch.object(core, 'initialize', side_effect=self.initialize), mock.patch.object(core, 'update', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, 'deliberate interruption'):
                core.train(self.root, run, cfg, 'sra', self.arrays, self.rows, source, source_protocol, device='cpu')
        self.assertEqual(calls, [3, 4])
        saved = torch.load(run/'train/sra/latest.pt', map_location='cpu', weights_only=False)
        self.assertEqual(saved['step'], 3)
        with mock.patch.object(core, 'initialize', side_effect=self.initialize):
            core.train(self.root, run, cfg, 'sra', self.arrays, self.rows, source, source_protocol, device='cpu')
        actual = torch.load(run/'train/sra/latest.pt', map_location='cpu', weights_only=False)
        self.equal(expected, {name:actual[name] for name in expected})

    def test_source_final_is_optional_but_complete_latest_is_mandatory(self):
        source, source_protocol, receipt, model, teacher, opt, sampler = self.make_source('sra')
        cfg = self.configure(source, source_protocol, receipt, target=3)
        self.advance(model, teacher, opt, sampler, 'sra', 3)
        expected = self.snapshot(model, teacher, opt, sampler)
        source.with_name('checkpoint_final.pt').unlink()
        run = self.root/'latest_only'
        with mock.patch.object(core, 'initialize', side_effect=self.initialize):
            core.train(self.root, run, cfg, 'sra', self.arrays, self.rows, source, source_protocol, device='cpu')
        actual = torch.load(run/'train/sra/latest.pt', map_location='cpu', weights_only=False)
        self.equal(expected, {name:actual[name] for name in expected})
        self.assertFalse(source.with_name('checkpoint_final.pt').exists())
        self.assertTrue((run/'train/sra/checkpoint_final.pt').is_file())
        self.assertIsNotNone(core.verified_training(run/'train/sra', core.training_protocol(cfg, 'sra')))
        source.unlink()
        with self.assertRaises((ValueError, OSError)):
            core.validate_source(self.root, cfg, 'sra', source, source_protocol, receipt)

    def test_rejects_changed_missing_or_weights_only_source_before_training(self):
        source, protocol, receipt, *_ = self.make_source('sra')
        pristine = source.read_bytes()
        cfg = self.configure(source, protocol, receipt)
        wrong_protocol = dict(protocol, arm='baseline')
        with self.assertRaises(ValueError):
            core.validate_source(self.root, cfg, 'sra', source, wrong_protocol, receipt)
        with self.assertRaises(ValueError):
            core.validate_source(self.root, cfg, 'sra', source, protocol, dict(receipt, tampered=True))
        for relative in ('../outside/latest.pt', 'source/../source/train/sra/latest.pt', '/outside/latest.pt', 'C:/outside/latest.pt', 'source\\latest.pt'):
            changed = copy.deepcopy(cfg)
            changed['continuation']['sources']['sra']['relative'] = relative
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                core.validate_source(self.root, changed, 'sra', source, protocol, receipt)
        source.write_bytes(pristine+b'changed')
        with self.assertRaises(ValueError):
            core.validate_source(self.root, cfg, 'sra', source, protocol, receipt)
        source.write_bytes(pristine)
        saved = torch.load(source, map_location='cpu', weights_only=False)
        for missing in ('optimizer', 'sampler', 'rng'):
            changed = dict(saved)
            del changed[missing]
            core.save_torch(source, changed)
            self.reseal(source.parent, protocol, 2)
            changed_cfg = self.configure(source, protocol, receipt)
            model, teacher, initialization = self.initialize()
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, 'full optimizer'):
                core.load_for_continuation(self.root, changed_cfg, 'sra', model, teacher,
                    core.optimizer(model), core.legacy.ShuffledMemmapSampler(len(self.rows), 0),
                    source, protocol, initialization)
        source.write_bytes(pristine)
        self.reseal(source.parent, protocol, 2)
        with self.assertRaises(ValueError):
            core.validate_source(self.root, cfg, 'sra', source.with_name('checkpoint_final.pt'), protocol, receipt)

    def test_rejects_bad_step_arm_optimizer_sampler_and_initialization(self):
        source, protocol, receipt, *_ = self.make_source('sra')
        saved = torch.load(source, map_location='cpu', weights_only=False)
        changes = []
        changed = copy.deepcopy(saved); changed['step'] = 1; changes.append(changed)
        changed = copy.deepcopy(saved); changed['initialization'] = {}; changes.append(changed)
        changed = copy.deepcopy(saved); changed['signature'] = '0'*64; changes.append(changed)
        changed = copy.deepcopy(saved); changed['optimizer']['param_groups'][0]['lr'] = 2e-4; changes.append(changed)
        changed = copy.deepcopy(saved); changed['optimizer']['state'] = {}; changes.append(changed)
        changed = copy.deepcopy(saved); changed['sampler']['perm'][0] = changed['sampler']['perm'][1]; changes.append(changed)
        changed = copy.deepcopy(saved); del changed['rng']['torch_cpu']; changes.append(changed)
        for changed in changes:
            core.save_torch(source, changed)
            self.reseal(source.parent, protocol, 2)
            cfg = self.configure(source, protocol, receipt)
            model, teacher, initialization = self.initialize()
            with self.subTest(changed=list(changed)), self.assertRaises(ValueError):
                core.load_for_continuation(self.root, cfg, 'sra', model, teacher,
                    core.optimizer(model), core.legacy.ShuffledMemmapSampler(len(self.rows), 0),
                    source, protocol, initialization)

    def test_protocol_is_global_and_sra_formula_hyperparameters_unchanged(self):
        source, protocol, receipt, *_ = self.make_source('sra')
        cfg = self.configure(source, protocol, receipt)
        actual = core.training_protocol(cfg, 'sra')
        self.assertEqual((actual['start_step'], actual['steps']), (2, 4))
        self.assertEqual((actual['ema_decay'], actual['auxiliary_max'], actual['warmup_updates']), (.99, .2, 200))
        self.assertEqual(actual['continuation_source']['latest_sha256'], core.sha256(source))
        self.assertIs(core.update, core.fast.update)
        self.assertIs(core.optimizer, core.fast.optimizer)
        criterion = core.base.make_loss()
        self.assertEqual((criterion.block_out_s, criterion.block_out_t, criterion.t_max, criterion.loss_type), (3, 8, .2, 'sml1'))
        for invalid in (True, 0, -1, 2.5):
            changed = copy.deepcopy(cfg)
            changed['continuation']['start_step'] = invalid
            with self.assertRaises(ValueError):
                core.training_protocol(changed, 'sra')
        changed = copy.deepcopy(cfg); changed['steps'] = 3
        with self.assertRaises(ValueError):
            core.training_protocol(changed, 'sra')
        changed = copy.deepcopy(cfg); changed['continuation']['target_step'] = 2
        with self.assertRaises(ValueError):
            core.training_protocol(changed, 'sra')


if __name__ == '__main__':
    unittest.main()
