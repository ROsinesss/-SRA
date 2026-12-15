"""CPU workflow tests. Synthetic metric fixtures are NOT generated-image scores.

These tests verify immutable comparison/configuration boundaries, raw/EMA
pairing, and serial scheduling. They do not run a GPU, training, or FID.
"""
from __future__ import annotations

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.sra_official_pilot import core as base
from experiments.sra_residual_ablation import run as ablation
from experiments.sra_top64_subspace import run


ROOT = Path(__file__).resolve().parents[1]


def metric(fid, sfid, score):
    return dict(fid=fid, sfid=sfid, inception_score=score, num_samples=10000,
                fixture='SYNTHETIC workflow values, not generated-image metrics')


def old_master_configuration():
    """Small metadata-only fixture for the immutable old ablation master."""
    return dict(
        version='synthetic_old_top64_master', seed=0, steps=1000,
        arms=['top64', 'residual_only'], method='residual_target_ablation',
        initial_checkpoint='pretrained/fixture.pt',
        optimizer=dict(lr=1e-4, clip=1., global_batch=256, micro_batch=8, accumulation=32),
        alignment=dict(student_ad=3, teacher_ad=11, student_zero_based_h=2,
                       teacher_zero_based_h=10, type='sml1', beta=.05,
                       coefficient=.2, ema_decay=.99,
                       teacher_sigma='clamp(sigma-.2*U,0,1)'),
        clock='canonical shared teacher/student noise clock fixture',
        precision='unchanged fp32 workflow fixture',
        cache=dict(path='fixture', split_seed=1729, train_rows=40880, valid_rows=5840),
        evaluation=dict(samples=10000, sample_seed=42, steps=250, cfg=1.5),
        evaluation_inputs={}, environment={}, sources={'old_fixture.py': 'old_digest'},
        primary='model (raw) vs model; ema vs ema secondary',
        scope='synthetic old workflow fixture, not a completed experiment',
        interpretation='metadata fixture only',
        target=dict(deep_h=10, shallow_h=2, student_h=2, epsilon=.05,
                    whitening='symmetric full-rank soft ZCA', top_k=None,
                    token_normalization=None, patch_weights=None, time_gating=None),
        target_variants={
            'top64': dict(top_k=64, whitening='symmetric Top64 soft ZCA; tail gain zero; epsilon0.05'),
            'residual_only': dict(top_k=None, whitening='none; identity after the same ridge residual')},
        comparison=dict(reference_relative='results/full_reference_fixture', files={},
                        initialization={}, metrics={
                            'baseline_model': metric(10., 20., 5.),
                            'sra_model': metric(11., 21., 4.),
                            'residual_model': metric(9., 19., 6.),
                            'baseline_ema': metric(8., 18., 7.),
                            'sra_ema': metric(9., 19., 6.),
                            'residual_ema': metric(7., 17., 8.)}),
        base_reference=dict(reference_relative='results/base_reference_fixture', files={}),
    )


def old_top64_receipt(master):
    metrics = copy.deepcopy(master['comparison']['metrics'])
    metrics.update(top64_model=metric(8.5, 18.5, 6.5),
                   top64_ema=metric(6.5, 16.5, 8.5))
    return dict(reference_relative='results/old_top64_master_fixture', files={},
                initialization={}, metrics=metrics,
                scope='SYNTHETIC immutable reference receipt for workflow tests')


def configuration():
    master = old_master_configuration()
    return run.compose_config(master, old_top64_receipt(master), {})


class Top64SubspaceWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT / 'tmp').mkdir(exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sra_subspace_workflow_', dir=ROOT / 'tmp')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_compose_changes_student_loss_not_teacher_or_training_substrate(self):
        master = old_master_configuration()
        receipt = old_top64_receipt(master)
        source = {'experiments/sra_top64_subspace/run.py': 'new_digest'}
        before = copy.deepcopy(master)
        receipt_before = copy.deepcopy(receipt)
        source_before = copy.deepcopy(source)
        expected = ablation.arm_config(master, 'top64')
        cfg = run.compose_config(master, receipt, source)

        self.assertEqual(master, before)
        self.assertEqual(receipt, receipt_before)
        self.assertEqual(source, source_before)
        for key in ('target', 'ablation_mode', 'seed', 'steps', 'arms',
                    'initial_checkpoint', 'optimizer', 'alignment', 'clock',
                    'precision', 'cache', 'evaluation', 'evaluation_inputs',
                    'environment', 'primary'):
            self.assertEqual(cfg[key], expected[key], key)
        self.assertEqual(cfg['target']['top_k'], 64)
        self.assertEqual(cfg['target']['epsilon'], .05)
        self.assertIsNone(cfg['target']['patch_weights'])
        self.assertIsNone(cfg['target']['token_normalization'])
        self.assertIsNone(cfg['target']['time_gating'])
        self.assertEqual(cfg['comparison'], receipt_before)
        self.assertEqual(len(cfg['comparison']['metrics']), 8)
        self.assertEqual(cfg['sources'], source_before)
        self.assertEqual(cfg['context_references'], dict(
            full768=before['comparison'], base=before['base_reference']))
        self.assertEqual(cfg['student_projection'], dict(
            type='orthogonal retained Top64 subspace in original768 coordinates',
            formula='SmoothL1(P(h) Q, T768)', loss='smooth_l1', beta=.05,
            reduction='mean over B*N*768', dimension=768, scale_multiplier=1.,
            nullspace_penalty=False,
            refresh='same previous completed transform as teacher target'))
        self.assertNotEqual(base.signature(cfg), base.signature(expected))

    def test_compose_returns_independent_nested_copies(self):
        master = old_master_configuration()
        receipt = old_top64_receipt(master)
        source = {'new.py': 'source_digest'}
        cfg = run.compose_config(master, receipt, source)
        sibling = run.compose_config(master, receipt, source)
        cfg['target']['epsilon'] = 3.
        cfg['optimizer']['lr'] = .123
        cfg['comparison']['metrics']['top64_model']['fid'] = -999.
        cfg['context_references']['full768']['metrics']['baseline_model']['fid'] = -888.
        cfg['sources']['new.py'] = 'changed'
        self.assertEqual(master['target']['epsilon'], .05)
        self.assertEqual(sibling['target']['epsilon'], .05)
        self.assertEqual(master['optimizer']['lr'], 1e-4)
        self.assertEqual(sibling['optimizer']['lr'], 1e-4)
        self.assertEqual(receipt['metrics']['top64_model']['fid'], 8.5)
        self.assertEqual(sibling['comparison']['metrics']['top64_model']['fid'], 8.5)
        self.assertEqual(master['comparison']['metrics']['baseline_model']['fid'], 10.)
        self.assertEqual(sibling['context_references']['full768']['metrics']['baseline_model']['fid'], 10.)
        self.assertEqual(source['new.py'], 'source_digest')
        self.assertEqual(sibling['sources']['new.py'], 'source_digest')

    def save_statistics(self, path, signature='synthetic_statistics'):
        """Four-channel deterministic covariance fixture, not SiT observations."""
        path.parent.mkdir(parents=True, exist_ok=True)
        ss = torch.eye(4, dtype=torch.float64)
        state = dict(ss=ss, sd=torch.zeros_like(ss),
                     dd=torch.diag(torch.tensor([1., 4., 9., 16.], dtype=torch.float64)),
                     A=torch.zeros_like(ss),
                     W=torch.diag(torch.tensor([1., .5, .25, .125], dtype=torch.float64)),
                     Q=ss.clone(), ready=True, updates=1000, refresh_step=1000,
                     total_tokens=65536000,
                     config=dict(dim=4, epsilon=.05, fixture=True))
        torch.save(dict(signature=signature, statistics=state), path)

    def summary_fixture(self, *, missing_metric=None, missing_statistics=False):
        cfg = configuration()
        work = self.folder / 'results' / 'new_subspace_fixture'
        work.mkdir(parents=True)
        self.save_statistics(self.folder / cfg['comparison']['reference_relative'] /
                             'top64/train/sra/statistics.pt')
        self.save_statistics(self.folder / cfg['context_references']['full768']['reference_relative'] /
                             'train/sra/statistics.pt')
        if not missing_statistics:
            sig = base.signature(run.core.training_protocol(cfg))
            path = work / 'train/sra/statistics.pt'
            self.save_statistics(path, sig)
            (path.parent / 'TRAIN_DONE.json').write_text(json.dumps(dict(
                signature=sig, step=1000, files={'statistics.pt': base.sha256(path)})), encoding='utf-8')
        values = dict(model=metric(8., 18., 7.), ema=metric(6., 16., 9.))
        receipts = {}
        for weights, value in values.items():
            if weights == missing_metric:
                continue
            folder = work / 'eval/sra' / weights
            attempt = folder / 'synthetic_attempt'
            attempt.mkdir(parents=True)
            path = attempt / 'adm_metrics.json'
            path.write_text(json.dumps(value), encoding='utf-8')
            (folder / 'DONE.json').write_text('{}', encoding='utf-8')
            receipts[str(folder)] = dict(metrics=str(path), weights=weights)

        def contract(root, folder, arm_cfg, slot, weights):
            self.assertEqual(Path(root), self.folder)
            self.assertEqual(Path(folder), work)
            self.assertEqual(arm_cfg, cfg)
            self.assertEqual(slot, 'sra')
            return None, None, None, dict(weights=weights)

        def verified(folder, expected):
            receipt = receipts[str(folder)]
            self.assertEqual(expected, dict(weights=receipt['weights']))
            return receipt

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(run, 'ROOT', self.folder))
        stack.enter_context(patch.object(run.ev, 'contract', side_effect=contract))
        stack.enter_context(patch.object(run.ev, '_verified_done', side_effect=verified))
        return work, cfg, values

    def test_complete_summary_preserves_eight_controls_and_pairs_new_raw_ema(self):
        work, cfg, values = self.summary_fixture()
        before = copy.deepcopy(cfg)
        summary = run.build_summary(work, cfg, 'COMPLETE')
        self.assertEqual(cfg, before)
        self.assertEqual(summary['status'], 'COMPLETE')
        self.assertIsNone(summary['error'])
        self.assertEqual(summary['workflow_signature'], base.signature(cfg))
        self.assertEqual(len(summary['metrics']), 10)
        self.assertEqual(set(summary['statistics']), {'subspace', 'top64', 'full768'})
        self.assertEqual(summary['projection']['rank'], 4)  # synthetic fixture dimension
        for key, value in before['comparison']['metrics'].items():
            self.assertEqual(summary['metrics'][key], value)
        for weights, value in values.items():
            self.assertEqual(summary['metrics']['subspace_' + weights], value)
            self.assertEqual(set(summary['deltas'][weights]), {
                'subspace_minus_top64', 'subspace_minus_baseline',
                'subspace_minus_residual', 'subspace_minus_sra'})
            for control in ('top64', 'baseline', 'residual', 'sra'):
                expected = {key: value[key] - before['comparison']['metrics'][control + '_' + weights][key]
                            for key in run.METRICS}
                self.assertEqual(summary['deltas'][weights]['subspace_minus_' + control], expected)
        # Returned metrics must not alias the immutable historical receipt.
        summary['metrics']['top64_model']['fid'] = -123.
        self.assertEqual(cfg['comparison']['metrics']['top64_model']['fid'], 8.5)
        json.dumps(summary, allow_nan=False)

    def test_missing_evaluation_cannot_be_complete_or_invent_an_ema_delta(self):
        work, cfg, _ = self.summary_fixture(missing_metric='ema')
        with self.assertRaisesRegex(ValueError, 'Missing subspace raw/EMA'):
            run.build_summary(work, cfg, 'COMPLETE')
        partial = run.build_summary(work, cfg, 'INCOMPLETE', error='SYNTHETIC interrupted boundary')
        self.assertEqual(len(partial['metrics']), 9)
        self.assertNotIn('subspace_ema', partial['metrics'])
        self.assertIn('model', partial['deltas'])
        self.assertNotIn('ema', partial['deltas'])
        self.assertEqual(partial['error'], 'SYNTHETIC interrupted boundary')

    def test_missing_statistics_cannot_be_complete(self):
        work, cfg, _ = self.summary_fixture(missing_statistics=True)
        with self.assertRaisesRegex(ValueError, 'final projector statistics'):
            run.build_summary(work, cfg, 'COMPLETE')

    def test_statistics_changed_after_training_receipt_is_rejected(self):
        work, cfg, _ = self.summary_fixture()
        with (work / 'train/sra/statistics.pt').open('ab') as stream:
            stream.write(b'changed fixture after completion')
        with self.assertRaisesRegex(ValueError, 'Stale/changed subspace statistics'):
            run.build_summary(work, cfg, 'COMPLETE')

    def test_summary_rejects_projector_outside_saved_teacher_support(self):
        work, cfg, _ = self.summary_fixture()
        path = work / 'train/sra/statistics.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        saved['statistics']['Q'][0, 0] = 0.
        torch.save(saved, path)
        done_path = path.parent / 'TRAIN_DONE.json'
        done = json.loads(done_path.read_text())
        done['files']['statistics.pt'] = base.sha256(path)
        done_path.write_text(json.dumps(done), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'retained teacher subspace projector'):
            run.build_summary(work, cfg, 'COMPLETE')

    def test_execution_serializes_smoke_one_training_worker_and_raw_ema_evaluation(self):
        cfg = configuration()
        work = self.folder / 'results' / 'new_subspace_fixture'
        work.mkdir(parents=True)
        old = self.folder / cfg['comparison']['reference_relative']
        old.mkdir(parents=True)
        marker = old / 'READ_ONLY.fixture'
        marker.write_bytes(b'old reference fixture must remain unchanged')
        marker_before = marker.read_bytes()
        events = []

        def preflight(root, evaluation):
            self.assertEqual(Path(root), self.folder)
            self.assertEqual(evaluation, cfg['evaluation'])
            events.append(('preflight',))

        def smoke(folder, arm_cfg, arrays, rows):
            self.assertEqual(Path(folder), work)
            self.assertEqual(arm_cfg, cfg)
            self.assertEqual(arrays, {})
            np.testing.assert_array_equal(rows, np.arange(8))
            events.append(('smoke',))

        def worker(command):
            self.assertEqual(command[command.index('--stage') + 1], 'train-worker')
            self.assertEqual(command[command.index('--run-key') + 1], work.name)
            self.assertEqual(command[command.index('--reference-key') + 1], old.name)
            self.assertNotIn('--mode', command)  # exactly one new arm, never old arms
            self.assertEqual(Path(command[1]), run.HERE / 'run.py')
            events.append(('train_worker',))

        def verified(folder, protocol):
            self.assertEqual(Path(folder), work / 'train/sra')
            self.assertEqual(protocol, run.core.training_protocol(cfg))
            events.append(('verified_training',))
            return True

        def evaluate(root, folder, arm_cfg, slot, weights):
            self.assertEqual(Path(root), self.folder)
            self.assertEqual(Path(folder), work)
            self.assertEqual(arm_cfg, cfg)
            self.assertEqual(slot, 'sra')
            events.append(('eval', weights))

        with ExitStack() as stack:
            stack.enter_context(patch.object(run, 'ROOT', self.folder))
            stack.enter_context(patch.dict(run.os.environ, {}, clear=False))
            stack.enter_context(patch.object(run.ev, 'preflight', side_effect=preflight))
            stack.enter_context(patch.object(run.base, 'seed_all'))
            stack.enter_context(patch.object(run, 'smoke', side_effect=smoke))
            stack.enter_context(patch.object(run.original, 'call', side_effect=worker))
            stack.enter_context(patch.object(run.base, 'verified_training', side_effect=verified))
            stack.enter_context(patch.object(run.ev, 'evaluate', side_effect=evaluate))
            run.execute(work, cfg, {}, np.arange(8), 'all')
        self.assertEqual(events, [('preflight',), ('smoke',), ('train_worker',),
                                  ('verified_training',), ('eval', 'model'), ('eval', 'ema')])
        self.assertEqual(marker.read_bytes(), marker_before)
        self.assertEqual(list(old.iterdir()), [marker])

    def test_incomplete_training_stops_evaluation(self):
        with patch.object(run.base, 'verified_training', return_value=False), \
             patch.object(run.ev, 'evaluate') as evaluate:
            with self.assertRaisesRegex(ValueError, 'training is incomplete'):
                run.execute(self.folder, configuration(), {}, np.arange(1), 'eval')
            evaluate.assert_not_called()

    def test_unknown_stage_is_rejected_before_any_work(self):
        with patch.object(run.ev, 'preflight') as preflight:
            with self.assertRaises(ValueError):
                run.execute(self.folder, configuration(), {}, np.arange(1), 'unexpected')
            preflight.assert_not_called()

    def test_collect_copies_only_evidence_and_keeps_all_original_files(self):
        cfg = configuration()
        work = self.folder / 'results' / 'new_subspace_fixture'
        weights = work / 'train/sra'
        weights.mkdir(parents=True)
        (work / 'CONFIG.json').write_text('{"fixture":true}', encoding='utf-8')
        (weights / 'statistics.pt').write_bytes(b'synthetic statistics archive boundary')
        (weights / 'checkpoint_final.pt').write_bytes(b'retained, not downloaded large weights')
        (weights / 'latest.pt').write_bytes(b'retained resume checkpoint')
        samples = work / 'eval/sra/model/samples.npz'
        samples.parent.mkdir(parents=True)
        samples.write_bytes(b'retained server sample fixture')
        tracked = [weights / 'checkpoint_final.pt', weights / 'latest.pt', samples]
        expected_archive = {'run/CONFIG.json', 'run/SUMMARY.json', 'run/train/sra/statistics.pt'}
        for tag, receipt in dict(top64=cfg['comparison'], **cfg['context_references']).items():
            path = self.folder / receipt['reference_relative'] / 'CONFIG.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(fixture=True, immutable=tag)), encoding='utf-8')
            receipt['files'] = {path.relative_to(self.folder).as_posix(): base.sha256(path)}
            tracked.append(path)
            expected_archive.add('reference/' + tag + '/CONFIG.json')
        source = self.folder / 'experiments/new_source_fixture.py'
        source.parent.mkdir(parents=True)
        source.write_text('# synthetic archive fixture only\n', encoding='utf-8')
        cfg['sources'] = {source.relative_to(self.folder).as_posix(): base.sha256(source)}
        tracked.append(source)
        expected_archive.add('source/experiments/new_source_fixture.py')
        before = {str(path): path.read_bytes() for path in tracked}
        summary = dict(status='COMPLETE', fixture='SYNTHETIC collection boundary, no GPU/FID executed')
        with patch.object(run, 'ROOT', self.folder), \
             patch.object(run, 'build_summary', return_value=summary) as build:
            run.collect(work, cfg, 'COMPLETE')
            build.assert_called_once_with(work, cfg, 'COMPLETE', None)
        latest_path = self.folder / 'results' / (run.PREFIX + '_LATEST.json')
        latest = json.loads(latest_path.read_text())
        archive = Path(latest['archive'])
        self.assertEqual(latest['status'], 'COMPLETE')
        self.assertEqual(Path(latest['run']), work)
        self.assertTrue(archive.is_file())
        with tarfile.open(archive, 'r:gz') as packed:
            names = packed.getnames()
            self.assertEqual(set(names), expected_archive)
            self.assertEqual(len(names), len(set(names)))
            archived_summary = json.load(packed.extractfile('run/SUMMARY.json'))
            self.assertEqual(archived_summary, summary)
        for path in tracked:
            self.assertEqual(path.read_bytes(), before[str(path)])


if __name__ == '__main__':
    unittest.main()
