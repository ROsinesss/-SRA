"""CPU orchestration/summary tests; synthetic metric fixtures are NOT FID runs.

Actual tiny-model learning and strict historical-reference tests live in the
two companion test modules. These tests exercise the production workflow's
configuration, collection and serial scheduling without invoking a GPU.
"""
from __future__ import annotations

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.sra_official_pilot import core as base
from experiments.sra_residual_ablation import run


ROOT = Path(__file__).resolve().parents[1]


def metric(fid, sfid, score):
    return dict(fid=fid, sfid=sfid, inception_score=score, num_samples=10000,
                fixture='SYNTHETIC boundary values, not generated-image metrics')


def configuration():
    return dict(
        version='synthetic_test_master', seed=0, steps=1000,
        arms=['top64', 'residual_only'], method='residual_target_ablation',
        initial_checkpoint='pretrained/fixture.pt',
        optimizer=dict(lr=1e-4, clip=1., global_batch=256, micro_batch=8, accumulation=32),
        alignment=dict(student_ad=3, teacher_ad=11, student_zero_based_h=2,
                       teacher_zero_based_h=10, type='sml1', beta=.05,
                       coefficient=.2, ema_decay=.99, teacher_sigma='clamp(sigma-.2*U,0,1)'),
        clock='same canonical teacher/student clock fixture', precision='fp32 fixture',
        cache=dict(path='fixture', split_seed=1729, train_rows=40880, valid_rows=5840),
        evaluation=dict(samples=10000, sample_seed=42, steps=250, cfg=1.5),
        evaluation_inputs={}, environment={}, sources={},
        primary='model (raw) vs model; ema vs ema secondary',
        scope='synthetic workflow test, not a completed training run',
        interpretation='target-only ablation, no causal or significance claim',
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


class ResidualAblationWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT / 'tmp').mkdir(exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sra_ablation_workflow_', dir=ROOT / 'tmp')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_arm_configs_preserve_substrate_and_do_not_mutate_master(self):
        cfg = configuration()
        before = copy.deepcopy(cfg)
        arms = [run.arm_config(cfg, mode) for mode in ('top64', 'residual_only')]
        self.assertEqual(cfg, before)
        for mode, arm in zip(('top64', 'residual_only'), arms):
            self.assertEqual(arm['ablation_mode'], mode)
            self.assertEqual(arm['target']['ablation_mode'], mode)
            self.assertEqual(arm['arms'], ['sra'])
            for key in ('seed', 'steps', 'initial_checkpoint', 'optimizer', 'alignment',
                        'clock', 'precision', 'cache', 'evaluation', 'evaluation_inputs',
                        'environment', 'sources', 'comparison'):
                self.assertEqual(arm[key], before[key], key)
            self.assertEqual(arm['target']['epsilon'], .05)
            self.assertIsNone(arm['target']['token_normalization'])
            self.assertIsNone(arm['target']['patch_weights'])
            self.assertIsNone(arm['target']['time_gating'])
        self.assertEqual(arms[0]['target']['top_k'], 64)
        self.assertIsNone(arms[1]['target']['top_k'])
        self.assertNotEqual(base.signature(arms[0]), base.signature(arms[1]))
        arms[0]['optimizer']['lr'] = .123
        self.assertEqual(cfg['optimizer']['lr'], 1e-4)
        self.assertEqual(arms[1]['optimizer']['lr'], 1e-4)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            run.arm_config(configuration(), 'full_overwrite')

    def save_statistics(self, path, signature='synthetic_signature', *, bad=None):
        ss = torch.eye(4, dtype=torch.float64)
        dd = torch.diag(torch.tensor([1., 4., 9., 16.], dtype=torch.float64))
        if bad == 'nonfinite':
            dd[0, 0] = float('nan')
        if bad == 'negative':
            dd[0, 0] = -1.
        if bad == 'zero':
            dd.zero_()
        state = dict(ss=ss, sd=torch.zeros_like(ss), dd=dd,
                     A=torch.zeros_like(ss), W=torch.diag(torch.tensor([1., .5, 0., 0.], dtype=torch.float64)),
                     updates=1000, refresh_step=1000, total_tokens=65536000,
                     config=dict(dim=4, epsilon=.05, fixture=True))
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(signature=signature, statistics=state), path)
        return state

    def test_statistics_summary_matches_independent_covariance_computation(self):
        path = self.folder / 'statistics.pt'
        state = self.save_statistics(path)
        result = run.statistics_summary(path)
        ss, sd, dd, A, W = (state[k].numpy() for k in ('ss', 'sd', 'dd', 'A', 'W'))
        rr = dd - sd.T @ A - A.T @ sd + A.T @ ss @ A
        eigenvalues = np.linalg.eigvalsh(W.T @ rr @ W)
        eigenvalues = np.maximum(eigenvalues, 0)
        p = eigenvalues[eigenvalues > 0] / eigenvalues.sum()
        expected_erank = np.exp(-(p * np.log(p)).sum())
        self.assertEqual(result['signature'], 'synthetic_signature')
        self.assertEqual(result['updates'], 1000)
        self.assertAlmostEqual(result['residual_cov_trace'], float(np.trace(rr)), places=13)
        self.assertAlmostEqual(result['transformed_cov_trace'], float(eigenvalues.sum()), places=13)
        self.assertAlmostEqual(result['transformed_cov_effective_rank'], expected_erank, places=13)
        self.assertEqual(result['transformed_numerical_rank'], 2)
        self.assertAlmostEqual(result['transformed_per_channel_rms'], np.sqrt(.5), places=13)
        self.assertAlmostEqual(result['residual_trace_ratio'], 1., places=13)
        self.assertAlmostEqual(result['residual_top64_variance_fraction'], 1., places=13)
        json.dumps(result, allow_nan=False)

    def test_statistics_summary_rejects_nonfinite_and_negative_covariance(self):
        for kind in ('nonfinite', 'negative'):
            with self.subTest(kind=kind):
                path = self.folder / (kind + '.pt')
                self.save_statistics(path, bad=kind)
                with self.assertRaises(ValueError):
                    run.statistics_summary(path)

    def test_statistics_summary_rejects_zero_covariance_before_nan_ratios(self):
        for kind in ('deep', 'residual'):
            with self.subTest(kind=kind):
                path = self.folder / ('zero_' + kind + '.pt')
                state = self.save_statistics(path, bad='zero' if kind == 'deep' else None)
                if kind == 'residual':
                    # A perfectly predicted deep state has nonzero deep trace
                    # but zero residual trace; both denominators need guards.
                    state['dd'] = state['ss'].clone()
                    state['sd'] = state['ss'].clone()
                    state['A'] = state['ss'].clone()
                    torch.save(dict(signature='synthetic_signature', statistics=state), path)
                with self.assertRaisesRegex(ValueError, 'Degenerate'):
                    run.statistics_summary(path)

    def summary_fixture(self, *, missing_metric=None, missing_statistics=None):
        cfg = configuration()
        master = self.folder / 'results' / 'new_master_fixture'
        master.mkdir(parents=True)
        self.save_statistics(self.folder / cfg['comparison']['reference_relative'] /
                             'train/sra/statistics.pt')
        new_metrics = {
            ('top64', 'model'): metric(8.5, 18.5, 6.5),
            ('top64', 'ema'): metric(6.5, 16.5, 8.5),
            ('residual_only', 'model'): metric(10.5, 20.5, 4.5),
            ('residual_only', 'ema'): metric(8.5, 18.5, 6.5),
        }
        receipts = {}
        for mode in ('top64', 'residual_only'):
            child = master / mode
            arm = run.arm_config(cfg, mode)
            sig = base.signature(run.core.training_protocol(arm))
            if mode != missing_statistics:
                path = child / 'train/sra/statistics.pt'
                self.save_statistics(path, sig)
                done = dict(signature=sig, step=1000, files={'statistics.pt': base.sha256(path)})
                (path.parent / 'TRAIN_DONE.json').write_text(json.dumps(done), encoding='utf-8')
            for weights in ('model', 'ema'):
                if (mode, weights) == missing_metric:
                    continue
                folder = child / 'eval/sra' / weights
                attempt = folder / 'synthetic_attempt'
                attempt.mkdir(parents=True)
                path = attempt / 'adm_metrics.json'
                path.write_text(json.dumps(new_metrics[(mode, weights)]), encoding='utf-8')
                (folder / 'DONE.json').write_text('{}', encoding='utf-8')
                receipts[str(folder)] = dict(metrics=str(path), mode=mode, weights=weights)

        def contract(root, child, arm, slot, weights):
            self.assertEqual(Path(root), self.folder)
            self.assertEqual(slot, 'sra')
            self.assertEqual(child.name, arm['ablation_mode'])
            return (None, None, None, dict(mode=child.name, weights=weights))

        def verified(folder, expected):
            receipt = receipts[str(folder)]
            self.assertEqual(expected, dict(mode=receipt['mode'], weights=receipt['weights']))
            return receipt

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(run, 'ROOT', self.folder))
        stack.enter_context(patch.object(run.ev, 'contract', side_effect=contract))
        stack.enter_context(patch.object(run.ev, '_verified_done', side_effect=verified))
        return master, cfg, new_metrics

    def test_complete_summary_pairs_ten_metrics_and_all_deltas_by_weight_type(self):
        master, cfg, expected_new = self.summary_fixture()
        result = run.build_summary(master, cfg, 'COMPLETE')
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertIsNone(result['error'])
        self.assertEqual(len(result['metrics']), 10)
        self.assertEqual(set(result['statistics']), {'full768', 'top64', 'residual_only'})
        self.assertEqual(result['workflow_signature'], base.signature(cfg))
        for key, value in cfg['comparison']['metrics'].items():
            self.assertEqual(result['metrics'][key], value)
        for (mode, weights), value in expected_new.items():
            self.assertEqual(result['metrics'][mode + '_' + weights], value)
            for control in ('baseline', 'sra', 'residual'):
                expected = {k: value[k] - cfg['comparison']['metrics'][control + '_' + weights][k]
                            for k in run.METRICS}
                self.assertEqual(result['deltas'][weights][mode + '_minus_' + control], expected)
        for weights in ('model', 'ema'):
            expected = {k: expected_new[('top64', weights)][k] - expected_new[('residual_only', weights)][k]
                        for k in run.METRICS}
            self.assertEqual(result['deltas'][weights]['top64_minus_residual_only'], expected)
        json.dumps(result, allow_nan=False)

    def test_missing_evaluation_cannot_be_complete_and_partial_has_no_invented_value(self):
        master, cfg, _ = self.summary_fixture(missing_metric=('residual_only', 'ema'))
        with self.assertRaisesRegex(ValueError, 'Missing raw/EMA'):
            run.build_summary(master, cfg, 'COMPLETE')
        partial = run.build_summary(master, cfg, 'INCOMPLETE')
        self.assertEqual(len(partial['metrics']), 9)
        self.assertNotIn('residual_only_ema', partial['metrics'])
        self.assertNotIn('top64_minus_residual_only', partial['deltas']['ema'])
        self.assertIn('top64_minus_residual_only', partial['deltas']['model'])

    def test_missing_statistics_cannot_be_complete(self):
        master, cfg, _ = self.summary_fixture(missing_statistics='top64')
        with self.assertRaisesRegex(ValueError, 'final target statistics'):
            run.build_summary(master, cfg, 'COMPLETE')

    def test_changed_statistics_receipt_is_rejected(self):
        master, cfg, _ = self.summary_fixture()
        path = master / 'top64/train/sra/statistics.pt'
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'Target statistics changed'):
            run.build_summary(master, cfg, 'COMPLETE')

    def test_execution_finishes_top64_before_starting_residual_only(self):
        cfg = configuration()
        master = self.folder / 'master'
        master.mkdir()
        events = []

        def worker(command):
            self.assertEqual(command[command.index('--stage') + 1], 'train-worker')
            mode = command[command.index('--mode') + 1]
            events.append(('train_worker', mode))

        def verified(folder, protocol):
            mode = Path(folder).parent.parent.name
            self.assertEqual(protocol['ablation_mode'], mode)
            events.append(('verified_training', mode))
            return True

        def evaluate(root, child, arm, slot, weights):
            self.assertEqual(slot, 'sra')
            self.assertEqual(child.name, arm['ablation_mode'])
            events.append(('eval', child.name, weights))

        with ExitStack() as stack:
            stack.enter_context(patch.object(run.ev, 'preflight', side_effect=lambda *_: events.append(('preflight',))))
            stack.enter_context(patch.object(run.original, 'check_cfg'))
            stack.enter_context(patch.object(run.base, 'seed_all'))
            stack.enter_context(patch.object(run, 'smoke', side_effect=lambda child, arm, *_: events.append(('smoke', arm['ablation_mode']))))
            stack.enter_context(patch.object(run.original, 'call', side_effect=worker))
            stack.enter_context(patch.object(run.base, 'verified_training', side_effect=verified))
            stack.enter_context(patch.object(run.ev, 'evaluate', side_effect=evaluate))
            run.execute(master, cfg, {}, np.arange(8), 'all')
        self.assertEqual(events, [('preflight',),
            ('smoke', 'top64'), ('train_worker', 'top64'), ('verified_training', 'top64'),
            ('eval', 'top64', 'model'), ('eval', 'top64', 'ema'),
            ('smoke', 'residual_only'), ('train_worker', 'residual_only'), ('verified_training', 'residual_only'),
            ('eval', 'residual_only', 'model'), ('eval', 'residual_only', 'ema')])

    def test_unknown_stage_is_rejected_before_running_any_work(self):
        with patch.object(run.ev, 'preflight') as preflight:
            with self.assertRaises(ValueError):
                run.execute(self.folder, configuration(), {}, np.arange(1), 'surprise')
            preflight.assert_not_called()


if __name__ == '__main__':
    unittest.main()
