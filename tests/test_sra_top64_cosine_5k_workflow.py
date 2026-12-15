"""CPU workflow/collection contracts; fixture metrics are NOT image scores."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.sra_official_pilot import core as base
from experiments.sra_residual_ablation import core as oldcore
from experiments.sra_top64_cosine_5k import run

ROOT = Path(__file__).resolve().parents[1]


def metric(value):
    return dict(fid=value, sfid=value+10, inception_score=30-value,
                num_samples=10000, fixture='SYNTHETIC workflow only; not image metrics')


def fixture_receipt():
    old = dict(version='synthetic_original_top64', steps=1000, arms=['sra'], seed=0,
        initial_checkpoint='pretrained/fixture.pt', ablation_mode='top64',
        target=dict(ablation_mode='top64', top_k=64, epsilon=.05),
        optimizer=dict(lr=1e-4, clip=1., global_batch=256, micro_batch=8),
        evaluation=dict(samples=10000, sample_seed=42, batch=8, steps=250, cfg=1.5),
        evaluation_inputs={'synthetic': True}, cache={'synthetic': True},
        primary='model raw primary; EMA paired secondary',
        alignment={'student': 'h2', 'teacher_deep': 'h10', 'teacher_shallow': 'h2'})
    init = dict(status='SYNTHETIC init identity', initial_state_sha256='a'*64)
    top = dict(reference_relative='results/old_top64_fixture', initialization=init,
        metrics={'top64_model': metric(11.), 'top64_ema': metric(10.)}, files={},
        resume_sources={'sra': dict(relative='results/old_top64_fixture/top64/train/sra/latest.pt',
            sha256='b'*64, signature=base.signature(oldcore.training_protocol(old)), step=1000)})
    controls = dict(reference_relative='results/old_continue_fixture', files={}, metrics={})
    for step, start in (('1000', 12.), ('3000', 9.), ('5000', 6.)):
        controls['metrics'][step] = {name: metric(start-i) for i, name in enumerate(
            ('baseline_model', 'baseline_ema', 'sra_model', 'sra_ema'))}
    return dict(top64_config=old, top64=top, baseline=controls, files={})


def configuration():
    return run.compose_config(fixture_receipt(), {})


def prior_receipt(master):
    first = run.stage_config(master, 3000)
    return {'sra': dict(relative='results/new_fixture/step_3000/train/sra/latest.pt',
        latest_sha256='c'*64, signature=base.signature(run.core.training_protocol(first, 'sra')),
        initialization=copy.deepcopy(master['comparison']['top64']['initialization']))}


class Top64CosineWorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='top64_cosine_workflow_', dir=ROOT/'tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_composition_preserves_recipe_and_does_not_mutate_inputs(self):
        receipt = fixture_receipt()
        before = copy.deepcopy(receipt)
        cfg = run.compose_config(receipt, {'fixture.py': 'd'*64})
        self.assertEqual(receipt, before)
        for name in ('seed', 'initial_checkpoint', 'target', 'optimizer', 'alignment',
                     'evaluation', 'evaluation_inputs', 'cache', 'primary', 'ablation_mode'):
            self.assertEqual(cfg[name], receipt['top64_config'][name])
        self.assertEqual(cfg['arms'], ['sra'])
        self.assertEqual(cfg['alignment_schedule'], run.core.ALIGNMENT_SCHEDULE)
        self.assertIn('cannot isolate', cfg['interpretation'])
        cfg['target']['epsilon'] = 99
        cfg['comparison']['top64']['initialization']['status'] = 'changed'
        self.assertEqual(receipt, before)

    def test_3000_uses_exact_original_top64_source(self):
        cfg = configuration()
        child = run.stage_config(cfg, 3000)
        old = cfg['comparison']['top64']['resume_sources']['sra']
        self.assertEqual(child['continuation']['sources']['sra']['relative'], old['relative'])
        self.assertEqual(child['continuation']['sources']['sra']['latest_sha256'], old['sha256'])
        self.assertEqual(child['continuation']['start_step'], 1000)
        self.assertEqual(run.source_protocol(cfg, child), oldcore.training_protocol(cfg['reference_protocol']))
        self.assertEqual(child['alignment_schedule'], run.core.ALIGNMENT_SCHEDULE)

    def test_5000_preserves_global_schedule_and_uses_3000_complete_state(self):
        master = configuration()
        first = run.stage_config(master, 3000)
        receipt = prior_receipt(master)
        second = run.stage_config(master, 5000, first, receipt)
        self.assertEqual(second['continuation']['start_step'], 3000)
        self.assertEqual(second['continuation']['sources'], receipt)
        self.assertEqual(second['alignment_schedule'], first['alignment_schedule'])
        self.assertEqual(run.source_protocol(master, second, 'sra', first),
                         run.core.training_protocol(first, 'sra'))
        second['continuation']['sources']['sra']['latest_sha256'] = 'f'*64
        self.assertEqual(receipt['sra']['latest_sha256'], 'c'*64)

    def test_rejects_wrong_stages_sources_and_old_baseline_training(self):
        master = configuration()
        first = run.stage_config(master, 3000)
        for target in (1000, 2000, 4000, 6000):
            with self.assertRaises(ValueError):
                run.stage_config(master, target)
        with self.assertRaisesRegex(ValueError, 'directly'):
            run.stage_config(master, 3000, first, prior_receipt(master))
        with self.assertRaisesRegex(ValueError, 'matching completed3000'):
            run.stage_config(master, 5000)
        for field in ('signature', 'initialization'):
            wrong = prior_receipt(master)
            wrong['sra'][field] = 'wrong'
            with self.assertRaises(ValueError):
                run.stage_config(master, 5000, first, wrong)
        with self.assertRaisesRegex(ValueError, 'Only Top64'):
            run.source_protocol(master, first, 'baseline')

    def test_5000_gate_requires_3000_evaluations(self):
        work = self.root/'results/new_fixture'
        master = configuration()
        with patch.object(run, 'prior_sources', side_effect=ValueError('ordered gate')) as gate:
            with self.assertRaisesRegex(ValueError, 'ordered gate'):
                run.resolved_stage(work, master, 5000)
        gate.assert_called_once_with(work, master, True)
        self.assertFalse(work.exists())

    def test_prior_source_receipt_only_after_verified_stage(self):
        work = self.root/'results/new_fixture'
        cfg = configuration()
        first = run.stage_config(cfg, 3000)
        folder = run.child_dir(work, 3000)/'train/sra'
        folder.mkdir(parents=True)
        (folder/'TRAIN_DONE.json').write_text(json.dumps({'files': {'latest.pt': 'c'*64}}))
        (folder/'metadata.json').write_text(json.dumps(dict(
            signature=base.signature(run.core.training_protocol(first)),
            initialization=cfg['comparison']['top64']['initialization'])))
        with patch.object(run, 'ROOT', self.root), patch.object(run, 'verified_stage', return_value=True) as gate:
            result, receipt = run.prior_sources(work, cfg)
        gate.assert_called_once_with(work, first, 3000, True)
        self.assertEqual(result, first)
        self.assertEqual(receipt, prior_receipt(cfg))

    def test_serial_one_worker_then_two_evaluations(self):
        master = configuration()
        work = self.root/'results/new_fixture'
        work.mkdir(parents=True)
        events = []
        def worker(command):
            self.assertEqual(Path(command[1]), run.HERE/'run.py')
            self.assertNotIn('--arm', command)
            self.assertNotIn('baseline', command)
            events.append('train_top64')
        with ExitStack() as stack:
            stack.enter_context(patch.object(run, 'ROOT', self.root))
            stack.enter_context(patch.object(run.ev, 'preflight', side_effect=lambda *a: events.append('preflight')))
            stack.enter_context(patch.object(run, 'smoke', side_effect=lambda *a: events.append('smoke')))
            stack.enter_context(patch.object(run.original, 'call', side_effect=worker))
            stack.enter_context(patch.object(run, 'verified_stage', side_effect=lambda *a, **k: events.append('verified')))
            stack.enter_context(patch.object(run.ev, 'evaluate', side_effect=lambda r, c, cf, a, w: events.append('eval_'+w)))
            run.execute(work, master, {}, np.arange(8), 'all', 3000)
        self.assertEqual(events, ['preflight', 'smoke', 'train_top64', 'verified', 'eval_model', 'eval_ema'])

    def test_incomplete_training_or_prior_stage_stops_evaluation(self):
        work = self.root/'results/new_fixture'
        work.mkdir(parents=True)
        with patch.object(run, 'verified_stage', side_effect=ValueError('incomplete training')), \
             patch.object(run.ev, 'evaluate') as evaluate:
            with self.assertRaisesRegex(ValueError, 'incomplete training'):
                run.execute(work, configuration(), {}, np.arange(1), 'eval', 3000)
            evaluate.assert_not_called()
        with patch.object(run, 'prior_sources', side_effect=ValueError('missing prior')), \
             patch.object(run.ev, 'preflight') as gate:
            with self.assertRaisesRegex(ValueError, 'missing prior'):
                run.execute(work, configuration(), {}, np.arange(1), 'all', 5000)
            gate.assert_not_called()

    def summary_fixture(self, missing=None):
        work = self.root/'results/new_fixture'
        work.mkdir(parents=True)
        cfg = configuration()
        first = run.stage_config(cfg, 3000)
        second = run.stage_config(cfg, 5000, first, prior_receipt(cfg))
        configs = {3000: first, 5000: second}
        receipts = {}
        for target in run.MILESTONES:
            child = run.child_dir(work, target)
            child.mkdir()
            (child/'PROTOCOL.json').write_text(json.dumps(configs[target]))
            train = child/'train/sra'
            train.mkdir(parents=True)
            (train/'statistics.pt').write_bytes(b'SYNTHETIC statistics collection boundary')
            (train/'TRAIN_DONE.json').write_text('{}')
            for weights in ('model', 'ema'):
                if (target, weights) == missing:
                    continue
                folder = child/'eval/sra'/weights
                folder.mkdir(parents=True)
                path = folder/'synthetic_metrics.json'
                path.write_text(json.dumps(metric(target/1000+(0 if weights == 'model' else .5))))
                (folder/'DONE.json').write_text('{}')
                receipts[str(folder)] = dict(metrics=str(path))
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(run, 'ROOT', self.root))
        stack.enter_context(patch.object(run, 'resolved_stage', side_effect=lambda r, c, t, **k: (configs[t], first)))
        stack.enter_context(patch.object(run, 'verified_stage', return_value=True))
        stack.enter_context(patch.object(run.ev, 'contract', return_value=(None, {})))
        stack.enter_context(patch.object(run.ev, '_verified_done', side_effect=lambda f, e: receipts[str(f)]))
        stack.enter_context(patch.object(run.previous, 'statistics_summary', side_effect=lambda p: dict(
            signature=base.signature(run.core.training_protocol(configs[int(p.parents[2].name.split('_')[1])])))))
        return work, cfg

    def test_summary_pairs_same_progress_and_keeps_old_context_distinct(self):
        work, cfg = self.summary_fixture()
        result = run.build_summary(work, cfg, 'COMPLETE')
        self.assertEqual(result['completed_milestones'], [3000, 5000])
        for step in ('1000', '3000', '5000'):
            for weights in ('model', 'ema'):
                values = result['metrics'][step]
                for control in ('baseline', 'sra'):
                    expected = {name: values['top64_'+weights][name]-values[control+'_'+weights][name]
                                for name in run.METRICS}
                    self.assertEqual(result['deltas'][step][weights]['top64_minus_'+control], expected)
        self.assertEqual(result['metrics']['3000']['baseline_model'], cfg['comparison']['baseline']['metrics']['3000']['baseline_model'])
        self.assertEqual(set(result['statistics']), {'3000', '5000'})
        json.dumps(result, allow_nan=False)

    def test_partial_summary_cannot_claim_complete_or_invent_missing_ema(self):
        work, cfg = self.summary_fixture(missing=(5000, 'ema'))
        with self.assertRaisesRegex(ValueError, 'missing3000/5000'):
            run.build_summary(work, cfg, 'COMPLETE')
        result = run.build_summary(work, cfg, 'INCOMPLETE')
        self.assertEqual(result['completed_milestones'], [3000])
        self.assertNotIn('top64_ema', result['metrics']['5000'])
        self.assertNotIn('ema', result['deltas']['5000'])

    def test_stale_protocol_and_eval_receipts_are_rejected(self):
        work, cfg = self.summary_fixture()
        with patch.object(run.ev, '_verified_done', side_effect=ValueError('stale evaluation')):
            with self.assertRaisesRegex(ValueError, 'stale evaluation'):
                run.build_summary(work, cfg, 'COMPLETE')
        path = run.child_dir(work, 3000)/'PROTOCOL.json'
        changed = json.loads(path.read_text())
        changed['alignment_schedule']['start_step'] = 3000
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, 'Stale milestone'):
            run.build_summary(work, cfg, 'COMPLETE')

    def test_collection_keeps_large_files_on_server_not_in_archive(self):
        work = self.root/'results/new_fixture'
        work.mkdir(parents=True)
        (work/'PROTOCOL.json').write_text('{"synthetic":true}')
        cfg = configuration()
        retained = []
        for milestone in run.MILESTONES:
            folder = run.child_dir(work, milestone)/'train/sra'
            folder.mkdir(parents=True)
            for name in ('checkpoint_final.pt', 'latest.pt', 'statistics.pt'):
                path = folder/name
                path.write_bytes(b'SYNTHETIC retained boundary')
                retained.append(path)
        reference = self.root/'results/old_fixture/receipt.json'
        reference.parent.mkdir(parents=True)
        reference.write_text('{"synthetic_reference":true}')
        cfg['comparison']['files'] = {reference.relative_to(self.root).as_posix(): base.sha256(reference)}
        source = self.root/'experiments/synthetic_source.py'
        source.parent.mkdir()
        source.write_text('# synthetic source fixture\n')
        cfg['sources'] = {source.relative_to(self.root).as_posix(): base.sha256(source)}
        before = {str(path): path.read_bytes() for path in retained+[reference, source]}
        with patch.object(run, 'ROOT', self.root), \
             patch.object(run, 'build_summary', return_value={'status': 'COMPLETE', 'synthetic': True}):
            run.collect(work, cfg, 'COMPLETE')
        latest = json.loads((self.root/'results'/(run.PREFIX+'_LATEST.json')).read_text())
        with tarfile.open(latest['archive']) as archive:
            names = archive.getnames()
            self.assertEqual(sum(name.endswith('statistics.pt') for name in names), 2)
            self.assertIn('reference/results/old_fixture/receipt.json', names)
            self.assertFalse(any(name.endswith('latest.pt') or name.endswith('checkpoint_final.pt') for name in names))
        for path in retained+[reference, source]:
            self.assertEqual(path.read_bytes(), before[str(path)])

    def test_shell_static_contract_has_two_dependent_single_gpu_jobs(self):
        payloads = [ROOT/'scripts/places365_official_sit'/name for name in
                    ('submit_sra_top64_cosine_5k.sh', 'slurm_sra_top64_cosine_5k.sh')]
        submit, slurm = [path.read_text() for path in payloads]
        for path in payloads:
            data = path.read_bytes()
            self.assertTrue(data.startswith(b'#!/bin/bash\n'))
            self.assertNotIn(b'\r', data)
            self.assertNotIn(b'local -n', data)
            self.assertIn(b'set -euo pipefail', data)
        self.assertIn('--dependency="afterok:${first}"', submit)
        self.assertIn('MILESTONE=3000,STAGE=all', submit)
        self.assertIn('MILESTONE=5000,STAGE=all', submit)
        self.assertIn('top64/train/sra/latest.pt', submit)
        self.assertIn('Do NOT blindly resubmit both', submit)
        self.assertIn('first="${first%%;*}"', submit)
        self.assertIn('#SBATCH --gres=gpu:a100-sxm4-40gb:1', slurm)
        self.assertIn('#SBATCH --time=24:00:00', slurm)
        self.assertNotIn('conda activate', slurm)
        self.assertNotIn('pip install', slurm)


if __name__ == '__main__':
    unittest.main()
