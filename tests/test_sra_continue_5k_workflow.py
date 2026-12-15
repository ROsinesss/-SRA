"""CPU workflow contracts; synthetic fixtures are NOT generated-image scores.

The training implementation has separate real-model numerical/resume tests.
This module checks immutable configuration boundaries, milestone ordering,
raw/EMA pairing and evidence selection without invoking CUDA or FID.
"""
from __future__ import annotations

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import re
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.sra_official_pilot import core as base
from experiments.sra_fast_ema_pilot import core as fast
from experiments.sra_continue_5k import run


ROOT = Path(__file__).resolve().parents[1]


def metric(fid, sfid, score):
    return dict(fid=fid, sfid=sfid, inception_score=score, num_samples=10000,
                fixture='SYNTHETIC workflow values, not generated-image metrics')


def old_configuration():
    return dict(
        version='synthetic_old_fast_ema_fixture', seed=0, steps=1000,
        arms=['baseline', 'sra'], initial_checkpoint='pretrained/fixture.pt',
        initial_sha256='a' * 64, official_commit=fast.COMMIT,
        optimizer=dict(name='AdamW', lr=1e-4, clip=1., betas=[.9, .999], eps=1e-8,
                       weight_decay=0., foreach=False, global_batch=256,
                       micro_batch=8, accumulation=32),
        alignment=dict(student_ad=3, teacher_ad=8, student_zero_based_h=2,
                       teacher_zero_based_h=7, type='sml1', beta=.05,
                       coefficient=.2, ema_decay=.99,
                       teacher_sigma='clamp(sigma-.2*U,0,1)',
                       warmup=dict(updates=200, first_update_weight=0.,
                                   update_200_weight=.2), gating=None),
        clock='unchanged canonical official SRALoss fixture',
        precision='unchanged FP32 TF32-off deterministic math-SDPA fixture',
        cache=dict(path='data/fixture_cache', split_seed=1729,
                   train_rows=40880, valid_rows=5840, train_row_sha256='b' * 64),
        evaluation=dict(samples=10000, sample_seed=42, batch=8, vae_batch=1,
                        vae_dtype='fp16', steps=250, cfg=1.5,
                        cfg_channels=3, label_mode='cycle'),
        evaluation_inputs={'fixture': 'unchanged offline assets'},
        environment={'fixture': 'unchanged server environment'},
        sources={'old_source_fixture.py': 'c' * 64},
        primary='model (raw) versus model; EMA versus EMA secondary',
        scope='synthetic metadata fixture only',
        interpretation='not a real completed experiment')


def old_receipt(old):
    return dict(
        reference_relative='results/old_fast_ema_fixture', files={},
        initialization=dict(status='SYNTHETIC initialization identity',
                            initial_state_sha256='d' * 64),
        metrics=dict(baseline_model=metric(10., 20., 5.),
                     sra_model=metric(11., 21., 4.),
                     baseline_ema=metric(8., 18., 7.),
                     sra_ema=metric(9., 19., 6.)),
        resume_sources={arm: dict(
            relative='results/old_fast_ema_fixture/train/' + arm + '/latest.pt',
            sha256=('e' if arm == 'baseline' else 'f') * 64,
            signature=base.signature(fast.training_protocol(old, arm)),
            step=1000, bytes=123)
            for arm in old['arms']})


def configuration():
    old = old_configuration()
    return run.compose_config(old, old_receipt(old), {})


def prior_receipt(master):
    cfg = run.stage_config(master, 3000)
    return {arm: dict(
        relative='results/new_continue_fixture/step_3000/train/' + arm + '/latest.pt',
        latest_sha256=('1' if arm == 'baseline' else '2') * 64,
        signature=base.signature(run.core.training_protocol(cfg, arm)),
        initialization=copy.deepcopy(master['comparison']['initialization']))
        for arm in master['arms']}


class Continue5KWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / 'tmp').mkdir(exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sra_continue_workflow_', dir=ROOT / 'tmp')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_compose_extends_only_horizon_and_workflow_metadata(self):
        old = old_configuration()
        receipt = old_receipt(old)
        source = {'new_source_fixture.py': '3' * 64}
        before, receipt_before, source_before = copy.deepcopy((old, receipt, source))
        cfg = run.compose_config(old, receipt, source)
        self.assertEqual(old, before)
        self.assertEqual(receipt, receipt_before)
        self.assertEqual(source, source_before)
        for key in ('seed', 'arms', 'initial_checkpoint', 'initial_sha256',
                    'official_commit', 'optimizer', 'alignment', 'clock',
                    'precision', 'cache', 'evaluation', 'evaluation_inputs',
                    'environment', 'primary'):
            self.assertEqual(cfg[key], before[key], key)
        self.assertEqual(cfg['steps'], 5000)
        self.assertEqual(cfg['milestones'], [3000, 5000])
        self.assertEqual(cfg['reference_protocol'], before)
        self.assertEqual(cfg['comparison'], receipt_before)
        self.assertEqual(cfg['sources'], source_before)
        self.assertNotEqual(base.signature(cfg), base.signature(old))

    def test_compose_and_stage_have_no_nested_aliases(self):
        old = old_configuration()
        receipt = old_receipt(old)
        source = {'new_fixture.py': '3' * 64}
        master = run.compose_config(old, receipt, source)
        sibling = copy.deepcopy(master)
        child = run.stage_config(master, 3000)
        child['alignment']['ema_decay'] = .1
        child['optimizer']['lr'] = 99.
        child['continuation']['sources']['sra']['initialization']['status'] = 'changed'
        child['reference_protocol']['cache']['path'] = 'changed'
        child['sources']['new_fixture.py'] = 'changed'
        self.assertEqual(master, sibling)
        master['comparison']['metrics']['sra_model']['fid'] = -999.
        master['reference_protocol']['optimizer']['lr'] = -999.
        master['sources']['new_fixture.py'] = 'changed'
        self.assertEqual(old['optimizer']['lr'], 1e-4)
        self.assertEqual(receipt['metrics']['sra_model']['fid'], 11.)
        self.assertEqual(source['new_fixture.py'], '3' * 64)

    def test_3000_uses_exact_original_arm_specific_full_resume_sources(self):
        master = configuration()
        child = run.stage_config(master, 3000)
        self.assertEqual(child['steps'], 3000)
        self.assertEqual(child['milestone'], 3000)
        self.assertEqual(child['master_workflow'], base.signature(master))
        self.assertEqual(child['continuation']['start_step'], 1000)
        self.assertEqual(child['continuation']['target_step'], 3000)
        for arm in master['arms']:
            old = master['comparison']['resume_sources'][arm]
            source = child['continuation']['sources'][arm]
            self.assertEqual(source, dict(relative=old['relative'],
                latest_sha256=old['sha256'], signature=old['signature'],
                initialization=master['comparison']['initialization']))
            self.assertEqual(run.source_protocol(master, child, arm),
                             fast.training_protocol(master['reference_protocol'], arm))
            protocol = run.core.training_protocol(child, arm)
            self.assertEqual(protocol['start_step'], 1000)
            self.assertEqual(protocol['steps'], 3000)
            self.assertEqual(protocol['ema_decay'], .99)
            self.assertEqual(protocol['warmup_updates'], 200)

    def test_5000_uses_completed_3000_state_not_1000_or_reinitialized_state(self):
        master = configuration()
        first = run.stage_config(master, 3000)
        receipt = prior_receipt(master)
        before = copy.deepcopy((master, first, receipt))
        child = run.stage_config(master, 5000, first, receipt)
        self.assertEqual((master, first, receipt), before)
        self.assertEqual(child['steps'], 5000)
        self.assertEqual(child['continuation']['start_step'], 3000)
        self.assertEqual(child['continuation']['sources'], receipt)
        for arm in master['arms']:
            self.assertEqual(run.source_protocol(master, child, arm, first),
                             run.core.training_protocol(first, arm))
            self.assertIn('step_3000', child['continuation']['sources'][arm]['relative'])
            self.assertEqual(run.core.training_protocol(child, arm)['steps'], 5000)
        child['continuation']['sources']['sra']['latest_sha256'] = '9' * 64
        self.assertEqual(receipt['sra']['latest_sha256'], '2' * 64)

    def test_stage_config_rejects_unapproved_or_unmatched_continuations(self):
        master = configuration()
        first = run.stage_config(master, 3000)
        receipt = prior_receipt(master)
        for target in (1000, 2000, 4000, 6000):
            with self.subTest(target=target), self.assertRaises(ValueError):
                run.stage_config(master, target)
        with self.assertRaisesRegex(ValueError, 'directly'):
            run.stage_config(master, 3000, first, receipt)
        with self.assertRaisesRegex(ValueError, 'matching completed3000'):
            run.stage_config(master, 5000)
        for mutation in ('missing_arm', 'wrong_signature', 'wrong_initialization', 'wrong_protocol'):
            wrong_first, wrong_receipt = copy.deepcopy((first, receipt))
            if mutation == 'missing_arm':
                wrong_receipt.pop('sra')
            elif mutation == 'wrong_signature':
                wrong_receipt['sra']['signature'] = '9' * 64
            elif mutation == 'wrong_initialization':
                wrong_receipt['sra']['initialization']['status'] = 'wrong'
            else:
                wrong_first['alignment']['ema_decay'] = .9999
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                run.stage_config(master, 5000, wrong_first, wrong_receipt)

    def test_resolved_5000_requires_all_prior_training_and_evaluations_by_default(self):
        master = configuration()
        first = run.stage_config(master, 3000)
        receipt = prior_receipt(master)
        work = self.folder / 'results/new_continue_fixture'
        with patch.object(run, 'prior_sources', return_value=(first, receipt)) as gate:
            child, prior = run.resolved_stage(work, master, 5000)
        gate.assert_called_once_with(work, master, True)
        self.assertEqual(prior, first)
        self.assertEqual(child['continuation']['sources'], receipt)
        with patch.object(run, 'prior_sources', side_effect=ValueError('prior3000 incomplete')):
            with self.assertRaisesRegex(ValueError, 'prior3000 incomplete'):
                run.resolved_stage(work, master, 5000)
        with patch.object(run, 'prior_sources') as gate:
            child, prior = run.resolved_stage(work, master, 3000)
        gate.assert_not_called()
        self.assertEqual(child, first)
        self.assertIsNone(prior)

    def test_prior_sources_calls_gate_before_opening_any_checkpoint_receipts(self):
        work = self.folder / 'results/nonexistent_3000'
        with patch.object(run, 'verified_stage', side_effect=ValueError('ordered prior gate')) as gate:
            with self.assertRaisesRegex(ValueError, 'ordered prior gate'):
                run.prior_sources(work, configuration())
        self.assertEqual(gate.call_args.args[2], 3000)
        self.assertTrue(gate.call_args.args[3])
        self.assertFalse(work.exists())

    def test_prior_sources_passes_verified_3000_hashes_signatures_and_initialization(self):
        master = configuration()
        first = run.stage_config(master, 3000)
        work = self.folder / 'results/new_continue_fixture'
        expected = {}
        for arm in master['arms']:
            folder = run.child_dir(work, 3000) / 'train' / arm
            folder.mkdir(parents=True)
            digest = ('1' if arm == 'baseline' else '2') * 64
            sig = base.signature(run.core.training_protocol(first, arm))
            (folder / 'TRAIN_DONE.json').write_text(json.dumps(dict(
                step=3000, files={'latest.pt': digest})), encoding='utf-8')
            (folder / 'metadata.json').write_text(json.dumps(dict(
                signature=sig, initialization=master['comparison']['initialization'])), encoding='utf-8')
            expected[arm] = dict(relative=(folder / 'latest.pt').relative_to(self.folder).as_posix(),
                latest_sha256=digest, signature=sig,
                initialization=master['comparison']['initialization'])
        with patch.object(run, 'ROOT', self.folder), \
             patch.object(run, 'verified_stage', return_value=True) as gate:
            actual_first, actual = run.prior_sources(work, master)
        gate.assert_called_once_with(work, first, 3000, True)
        self.assertEqual(actual_first, first)
        self.assertEqual(actual, expected)

    def test_verified_stage_checks_both_training_and_each_raw_ema_contract(self):
        cfg = run.stage_config(configuration(), 3000)
        work = self.folder / 'results/new_continue_fixture'
        child = run.child_dir(work, 3000)
        child.mkdir(parents=True)
        (child / 'PROTOCOL.json').write_text(json.dumps(cfg), encoding='utf-8')
        events = []

        def training(folder, protocol):
            arm = Path(folder).name
            self.assertEqual(protocol, run.core.training_protocol(cfg, arm))
            events.append(('training', arm))
            return {'step': 3000}

        def contract(root, folder, checked_cfg, arm, weights):
            self.assertEqual(Path(root), self.folder)
            self.assertEqual(folder, child)
            self.assertEqual(checked_cfg, cfg)
            events.append(('contract', arm, weights))
            return None, None, None, (arm, weights)

        def verified(folder, expected):
            self.assertEqual(folder, child / 'eval' / expected[0] / expected[1])
            events.append(('eval', *expected))
            return {'fixture': True}

        with patch.object(run, 'ROOT', self.folder), \
             patch.object(run.base, 'verified_training', side_effect=training), \
             patch.object(run.ev, 'contract', side_effect=contract), \
             patch.object(run.ev, '_verified_done', side_effect=verified):
            self.assertTrue(run.verified_stage(work, cfg, 3000))
        expected = []
        for arm in cfg['arms']:
            expected.append(('training', arm))
            for weights in ('model', 'ema'):
                expected.extend([('contract', arm, weights), ('eval', arm, weights)])
        self.assertEqual(events, expected)
        with patch.object(run.base, 'verified_training', return_value={'step': 3000}), \
             patch.object(run.ev, 'contract', return_value=(None, None, None, {})), \
             patch.object(run.ev, '_verified_done', return_value=None):
            with self.assertRaisesRegex(ValueError, 'Milestone evaluation incomplete'):
                run.verified_stage(work, cfg, 3000)
        with patch.object(run.base, 'verified_training', return_value={'step': 1000}), \
             patch.object(run.ev, 'contract') as contract:
            with self.assertRaisesRegex(ValueError, 'Milestone training incomplete'):
                run.verified_stage(work, cfg, 3000)
            contract.assert_not_called()

    def summary_fixture(self, milestones=(3000, 5000), missing=None):
        """Create only clearly labelled metric JSON; no fake GPU artifacts."""
        master = configuration()
        work = self.folder / 'results/new_continue_fixture'
        work.mkdir(parents=True)
        first = run.stage_config(master, 3000)
        second = run.stage_config(master, 5000, first, prior_receipt(master))
        stage_cfg = {3000: first, 5000: second}
        data = {
            3000: dict(baseline_model=metric(7., 17., 8.), sra_model=metric(6., 16., 9.),
                       baseline_ema=metric(5., 15., 10.), sra_ema=metric(4., 14., 11.)),
            5000: dict(baseline_model=metric(3., 13., 12.), sra_model=metric(2., 12., 13.),
                       baseline_ema=metric(1., 11., 14.), sra_ema=metric(.5, 10., 15.))}
        receipts = {}
        for target in milestones:
            child = run.child_dir(work, target)
            child.mkdir()
            (child / 'PROTOCOL.json').write_text(json.dumps(stage_cfg[target]), encoding='utf-8')
            for arm in master['arms']:
                for weights in ('model', 'ema'):
                    if (target, arm, weights) == missing:
                        continue
                    folder = child / 'eval' / arm / weights
                    folder.mkdir(parents=True)
                    path = folder / 'synthetic_metrics.json'
                    path.write_text(json.dumps(data[target][arm + '_' + weights]), encoding='utf-8')
                    (folder / 'DONE.json').write_text('{"synthetic":true}', encoding='utf-8')
                    receipts[str(folder)] = dict(metrics=str(path), arm=arm, weights=weights, target=target)

        def resolved(folder, cfg, target, require_evaluation=True):
            self.assertEqual(Path(folder), work)
            self.assertEqual(cfg, master)
            return stage_cfg[target], first if target == 5000 else None

        def contract(root, child, cfg, arm, weights):
            self.assertEqual(Path(root), self.folder)
            target = cfg['milestone']
            self.assertEqual(child, run.child_dir(work, target))
            self.assertEqual(cfg, stage_cfg[target])
            return None, None, None, dict(arm=arm, weights=weights, target=target)

        def verified(folder, expected):
            receipt = receipts[str(folder)]
            self.assertEqual(expected, {key: receipt[key] for key in ('arm', 'weights', 'target')})
            return receipt

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(run, 'ROOT', self.folder))
        stack.enter_context(patch.object(run, 'resolved_stage', side_effect=resolved))
        stack.enter_context(patch.object(run.ev, 'contract', side_effect=contract))
        stack.enter_context(patch.object(run.ev, '_verified_done', side_effect=verified))
        return work, master, data

    def test_complete_summary_pairs_same_time_same_weight_and_preserves_1000(self):
        work, cfg, data = self.summary_fixture()
        before = copy.deepcopy(cfg)
        summary = run.build_summary(work, cfg, 'COMPLETE')
        self.assertEqual(cfg, before)
        self.assertEqual(summary['completed_milestones'], [3000, 5000])
        self.assertEqual(set(summary['metrics']), {'1000', '3000', '5000'})
        self.assertEqual(summary['metrics']['1000'], before['comparison']['metrics'])
        self.assertEqual(summary['workflow_signature'], base.signature(cfg))
        for target in ('1000', '3000', '5000'):
            values = summary['metrics'][target]
            self.assertEqual(len(values), 4)
            if target != '1000':
                self.assertEqual(values, data[int(target)])
            for weights in ('model', 'ema'):
                expected = {key: values['sra_' + weights][key] - values['baseline_' + weights][key]
                            for key in run.METRICS}
                self.assertEqual(summary['deltas'][target][weights], expected)
        summary['metrics']['1000']['sra_model']['fid'] = -999.
        self.assertEqual(cfg['comparison']['metrics']['sra_model']['fid'], 11.)
        json.dumps(summary, allow_nan=False)

    def test_partial_summary_never_invents_missing_weight_or_complete_status(self):
        work, cfg, _ = self.summary_fixture(missing=(5000, 'sra', 'ema'))
        with self.assertRaisesRegex(ValueError, 'missing3000/5000'):
            run.build_summary(work, cfg, 'COMPLETE')
        partial = run.build_summary(work, cfg, 'INCOMPLETE', 'SYNTHETIC interrupted boundary')
        self.assertEqual(partial['completed_milestones'], [3000])
        self.assertNotIn('ema', partial['deltas']['5000'])
        self.assertNotIn('sra_ema', partial['metrics']['5000'])
        self.assertIn('model', partial['deltas']['5000'])
        self.assertEqual(partial['error'], 'SYNTHETIC interrupted boundary')

    def test_3000_summary_is_not_a_complete_5000_experiment(self):
        work, cfg, _ = self.summary_fixture(milestones=(3000,))
        result = run.build_summary(work, cfg, 'MILESTONE_3000_COMPLETE')
        self.assertEqual(result['completed_milestones'], [3000])
        self.assertNotIn('5000', result['metrics'])
        with self.assertRaisesRegex(ValueError, 'missing3000/5000'):
            run.build_summary(work, cfg, 'COMPLETE')

    def test_summary_refuses_stale_evaluation_and_changed_milestone_protocol(self):
        work, cfg, _ = self.summary_fixture()
        with patch.object(run.ev, '_verified_done', side_effect=ValueError('stale eval contract')):
            with self.assertRaisesRegex(ValueError, 'stale eval contract'):
                run.build_summary(work, cfg, 'COMPLETE')
        path = run.child_dir(work, 3000) / 'PROTOCOL.json'
        changed = json.loads(path.read_text())
        changed['alignment']['ema_decay'] = .9999
        path.write_text(json.dumps(changed), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Stale milestone summary protocol'):
            run.build_summary(work, cfg, 'COMPLETE')

    def test_execution_serializes_two_workers_then_four_paired_evaluations(self):
        master = configuration()
        work = self.folder / 'results/new_continue_fixture'
        work.mkdir(parents=True)
        original_folder = self.folder / master['comparison']['reference_relative']
        original_folder.mkdir(parents=True)
        marker = original_folder / 'READ_ONLY.fixture'
        marker.write_bytes(b'old 1000-step results stay immutable')
        events = []
        first = run.stage_config(master, 3000)

        def worker(command):
            self.assertEqual(Path(command[1]), run.HERE / 'run.py')
            opts = {command[i]: command[i + 1] for i in range(2, len(command), 2)}
            self.assertEqual(opts['--stage'], 'train-worker')
            self.assertEqual(opts['--run-key'], work.name)
            self.assertEqual(opts['--reference-key'], original_folder.name)
            self.assertEqual(opts['--milestone'], '3000')
            events.append(('train', opts['--arm']))

        def verify(folder, child_cfg, target, require_evaluation=True):
            self.assertEqual(folder, work)
            self.assertEqual(child_cfg, first)
            self.assertEqual(target, 3000)
            self.assertFalse(require_evaluation)
            events.append(('verify_training',))

        def evaluate(root, child, child_cfg, arm, weights):
            self.assertEqual(Path(root), self.folder)
            self.assertEqual(child, run.child_dir(work, 3000))
            self.assertEqual(child_cfg, first)
            events.append(('eval', arm, weights))

        with ExitStack() as stack:
            stack.enter_context(patch.object(run, 'ROOT', self.folder))
            stack.enter_context(patch.dict(run.os.environ, {}, clear=False))
            stack.enter_context(patch.object(run.ev, 'preflight', side_effect=lambda *a: events.append(('preflight',))))
            stack.enter_context(patch.object(run, 'smoke', side_effect=lambda *a: events.append(('smoke',))))
            stack.enter_context(patch.object(run.original, 'call', side_effect=worker))
            stack.enter_context(patch.object(run, 'verified_stage', side_effect=verify))
            stack.enter_context(patch.object(run.ev, 'evaluate', side_effect=evaluate))
            result = run.execute(work, master, {}, np.arange(8), 'all', 3000)
        self.assertEqual(result, first)
        self.assertEqual(events, [('preflight',), ('smoke',), ('train', 'baseline'),
            ('train', 'sra'), ('verify_training',), ('eval', 'baseline', 'model'),
            ('eval', 'sra', 'model'), ('eval', 'baseline', 'ema'), ('eval', 'sra', 'ema')])
        self.assertEqual(marker.read_bytes(), b'old 1000-step results stay immutable')
        self.assertEqual(list(original_folder.iterdir()), [marker])

    def test_incomplete_training_stops_evaluation_and_prior_failure_stops_5000(self):
        master = configuration()
        work = self.folder / 'results/new_continue_fixture'
        work.mkdir(parents=True)
        with patch.object(run, 'verified_stage', side_effect=ValueError('incomplete training')), \
             patch.object(run.ev, 'evaluate') as evaluate:
            with self.assertRaisesRegex(ValueError, 'incomplete training'):
                run.execute(work, master, {}, np.arange(1), 'eval', 3000)
            evaluate.assert_not_called()
        with patch.object(run, 'prior_sources', side_effect=ValueError('3000 has no complete evaluations')), \
             patch.object(run.ev, 'preflight') as preflight, \
             patch.object(run.original, 'call') as worker:
            with self.assertRaisesRegex(ValueError, '3000 has no complete evaluations'):
                run.execute(work, master, {}, np.arange(1), 'all', 5000)
            preflight.assert_not_called()
            worker.assert_not_called()
        with patch.object(run.ev, 'preflight') as preflight:
            with self.assertRaisesRegex(ValueError, 'Unknown stage'):
                run.execute(work, master, {}, np.arange(1), 'unexpected', 3000)
            preflight.assert_not_called()

    def test_collect_keeps_all_weights_samples_and_reference_sources_outside_archive(self):
        master = configuration()
        work = self.folder / 'results/new_continue_fixture'
        work.mkdir(parents=True)
        (work / 'PROTOCOL.json').write_text('{"fixture":"synthetic"}', encoding='utf-8')
        tracked = []
        for target in run.MILESTONES:
            weights = run.child_dir(work, target) / 'train/sra'
            weights.mkdir(parents=True)
            for name in ('checkpoint_final.pt', 'latest.pt'):
                path = weights / name
                path.write_bytes(b'SYNTHETIC retained large-file boundary')
                tracked.append(path)
            samples = run.child_dir(work, target) / 'eval/sra/model/samples.npz'
            samples.parent.mkdir(parents=True)
            samples.write_bytes(b'SYNTHETIC retained sample boundary')
            tracked.append(samples)
        reference = self.folder / master['comparison']['reference_relative']
        reference.mkdir(parents=True)
        path = reference / 'PROTOCOL.json'
        path.write_text('{"fixture":"immutable original control"}', encoding='utf-8')
        master['comparison']['files'] = {path.relative_to(self.folder).as_posix(): base.sha256(path)}
        tracked.append(path)
        for source in master['comparison']['resume_sources'].values():
            path = self.folder / source['relative']
            path.parent.mkdir(parents=True)
            path.write_bytes(b'SYNTHETIC old latest state, never collected or changed')
            tracked.append(path)
        source = self.folder / 'experiments/new_source_fixture.py'
        source.parent.mkdir(parents=True)
        source.write_text('# synthetic collection boundary\n', encoding='utf-8')
        master['sources'] = {source.relative_to(self.folder).as_posix(): base.sha256(source)}
        tracked.append(source)
        before = {str(path): path.read_bytes() for path in tracked}
        summary = dict(status='COMPLETE', fixture='SYNTHETIC collection only; no GPU/FID')
        with patch.object(run, 'ROOT', self.folder), \
             patch.object(run, 'build_summary', return_value=summary):
            run.collect(work, master, 'COMPLETE')
        latest = json.loads((self.folder / 'results' / (run.PREFIX + '_LATEST.json')).read_text())
        self.assertEqual(latest['status'], 'COMPLETE')
        self.assertEqual(Path(latest['run']), work)
        with tarfile.open(latest['archive'], 'r:gz') as archive:
            self.assertEqual(set(archive.getnames()), {
                'run/PROTOCOL.json', 'run/SUMMARY.json', 'reference/PROTOCOL.json',
                'source/experiments/new_source_fixture.py'})
            self.assertEqual(json.load(archive.extractfile('run/SUMMARY.json')), summary)
        for path in tracked:
            self.assertEqual(path.read_bytes(), before[str(path)])

    def test_slurm_submission_static_contract_serializes_two_single_gpu_jobs(self):
        """Static shell inspection only: this Windows host cannot run Bash."""
        submit_path = ROOT / 'scripts/places365_official_sit/submit_sra_continue_5k.sh'
        slurm_path = ROOT / 'scripts/places365_official_sit/slurm_sra_continue_5k.sh'
        raw_submit, raw_slurm = submit_path.read_bytes(), slurm_path.read_bytes()
        for payload in (raw_submit, raw_slurm):
            self.assertTrue(payload.startswith(b'#!/bin/bash\n'))
            self.assertNotIn(b'\r', payload)
            self.assertNotIn(b'local -n', payload)
            self.assertIn(b'set -euo pipefail', payload)
        submit, slurm = raw_submit.decode(), raw_slurm.decode()
        self.assertIn('MILESTONE=3000,STAGE=all', submit)
        self.assertIn('MILESTONE=5000,STAGE=all', submit)
        self.assertIn('--dependency="afterok:${first}"', submit)
        self.assertLess(submit.index('first="$(sbatch'), submit.index('second="$(sbatch'))
        self.assertEqual(len(re.findall(r'(?:first|second)="\$\(sbatch', submit)), 2)
        self.assertIn('first="${first%%;*}"', submit)  # allow parsable jobID;cluster suffix
        self.assertIn('second="${second%%;*}"', submit)
        self.assertIn('if ! second=', submit)
        self.assertIn('Do NOT blindly resubmit both', submit)
        self.assertIn('for arm in baseline sra', submit)
        self.assertIn('train/${arm}/latest.pt', submit)
        self.assertIn('if [ ! -s "${file}" ]', submit)
        self.assertIn('if [ "${RUN_KEY}" = "${REFERENCE_KEY}" ]', submit)
        self.assertIn('#SBATCH --gres=gpu:a100-sxm4-40gb:1', slurm)
        self.assertIn('#SBATCH --time=24:00:00', slurm)
        self.assertIn('MILESTONE must be3000 or5000', slurm)
        self.assertIn('--milestone "${MILESTONE}"', slurm)
        self.assertIn('HF_HUB_OFFLINE=1', slurm)
        self.assertNotIn('conda activate', slurm)
        self.assertNotIn('pip install', slurm)


if __name__ == '__main__':
    unittest.main()
