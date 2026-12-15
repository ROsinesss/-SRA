"""CPU orchestration/receipt tests; fixture metrics are not generated-image scores."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.sra_warm50k_1k import run

ROOT = Path(__file__).resolve().parents[1]


def fixture_receipt():
    return dict(source_relative='results/old50k_fixture/checkpoints/0050000.pt',
        source_sha256='a'*64, metadata_relative='results/old50k_fixture/run_metadata.json',
        metadata_sha256='b'*64, initialization='SYNTHETIC workflow identity only',
        cache=dict(path='data/full_fixture', rows=3606920),
        fork='common new RNG/sampler; NOT exact old trajectory')


def config():
    return run.compose_config(fixture_receipt(), {'fixture_inputs':True}, {},
                              {'fixture_environment':True})


def metric(value):
    return dict(fid=value, sfid=value+20, inception_score=40-value, num_samples=10000,
                fixture='SYNTHETIC WORKFLOW ONLY; not measured image metrics')


class Warm50KWorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='warm50k_workflow_', dir=ROOT/'tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.work = self.root/'results/new_fixture'
        self.work.mkdir(parents=True)

    def test_three_shared_forks_keep_original_sra_target_distinct(self):
        receipt = fixture_receipt()
        before = copy.deepcopy(receipt)
        cfg = run.compose_config(receipt, {}, {}, {})
        self.assertEqual(receipt, before)
        self.assertEqual(cfg['conditions'], ['baseline','sra','top64'])
        self.assertEqual((cfg['origin_step'],cfg['steps'],cfg['end_step']), (50000,1000,51000))
        self.assertEqual(cfg['initial_checkpoint'], receipt['source_relative'])
        self.assertEqual(cfg['alignment']['original_teacher_h'], 7)
        self.assertEqual(cfg['target']['deep_h'], 10)
        self.assertEqual(cfg['target']['shallow_h'], 2)
        self.assertEqual(cfg['alignment']['ema_decay'], .99)
        self.assertEqual(cfg['alignment']['warmup_updates'], 200)
        self.assertEqual(cfg['optimizer']['lr'], 2e-5)
        self.assertEqual(cfg['optimizer']['global_batch'], 256)
        self.assertNotIn('cosine', cfg['alignment']['schedule'])
        self.assertIn('no cosine', cfg['interpretation'])
        cfg['source_receipt']['cache']['rows'] = 7
        self.assertEqual(receipt, before)

    def test_child_configs_are_independent_but_share_common_source(self):
        master = config()
        copies = [run.condition_config(master, c) for c in run.CONDITIONS]
        for cfg, condition in zip(copies, run.CONDITIONS):
            self.assertEqual(cfg['condition'], condition)
            self.assertEqual(cfg['master_workflow'], run.base.signature(master))
            self.assertEqual(cfg['source_receipt'], master['source_receipt'])
            self.assertEqual(cfg['arms'], ['sra'])
        copies[0]['target']['top_k'] = 1
        self.assertEqual(master['target']['top_k'],64)
        self.assertEqual(copies[1]['target']['top_k'],64)
        with self.assertRaises(ValueError):
            run.condition_config(master, '../old')

    def test_train_phase_mapping_smokes_then_three_serial_workers_no_eval(self):
        events = []
        cfg = config()
        def worker(command):
            self.assertEqual(Path(command[1]),run.HERE/'run.py')
            self.assertIn('train-worker',command)
            events.append('train_'+command[-1])
        with ExitStack() as stack:
            stack.enter_context(patch.object(run.ev,'preflight',side_effect=lambda *a,**k: events.append('decode' if k.get('decode') else 'preflight')))
            stack.enter_context(patch.object(run,'mapping_gate',side_effect=lambda *a: events.append('mapping')))
            stack.enter_context(patch.object(run,'smoke',side_effect=lambda child,c,arrays,rows,condition: events.append('smoke_'+condition) or {'initialization':{'same':True}}))
            stack.enter_context(patch.object(run.original,'call',side_effect=worker))
            stack.enter_context(patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('verified')))
            evaluation = stack.enter_context(patch.object(run.ev,'evaluate'))
            run.execute(self.work,cfg,{},np.arange(8),'train')
        self.assertEqual(events,['preflight','mapping','smoke_baseline','smoke_sra','smoke_top64',
                                 'decode','train_baseline','train_sra','train_top64','verified'])
        evaluation.assert_not_called()

    def test_eval_phase_verifies_all_then_six_raw_ema_pairs(self):
        events = []
        cfg = config()
        with patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('verified')), \
             patch.object(run.ev,'evaluate',side_effect=lambda root,child,c,a,w: events.append((child.name,w,a))), \
             patch.object(run,'smoke') as smoke,patch.object(run.original,'call') as worker:
            run.execute(self.work,cfg,{},np.arange(8),'eval')
        self.assertEqual(events,['verified']+[(c,w,'sra') for w in ('model','ema') for c in run.CONDITIONS])
        smoke.assert_not_called()
        worker.assert_not_called()

    def test_bad_mapping_or_different_smoke_initializations_stops_training(self):
        with patch.object(run.ev,'preflight'),patch.object(run,'mapping_gate',side_effect=ValueError('bad mapping')), \
             patch.object(run.original,'call') as worker:
            with self.assertRaisesRegex(ValueError,'bad mapping'):
                run.execute(self.work,config(),{},np.arange(8),'train')
            worker.assert_not_called()
        with patch.object(run.ev,'preflight'),patch.object(run,'mapping_gate'), \
             patch.object(run,'smoke',side_effect=lambda child,*a: {'initialization':{'not_same':child.name}}), \
             patch.object(run.original,'call') as worker:
            with self.assertRaisesRegex(ValueError,'different source states'):
                run.execute(self.work,config(),{},np.arange(8),'train')
            worker.assert_not_called()

    def test_incomplete_training_stops_all_evaluations(self):
        with patch.object(run,'verify_all_training',side_effect=ValueError('incomplete source branch')), \
             patch.object(run.ev,'evaluate') as evaluation:
            with self.assertRaisesRegex(ValueError,'incomplete source branch'):
                run.execute(self.work,config(),{},np.arange(8),'eval')
            evaluation.assert_not_called()

    def test_mapping_gate_pass_is_source_signature_bound(self):
        cfg = config()
        value = dict(status='PASS',signature=run.base.signature(cfg),fixture=True)
        with patch.object(run.source50k,'gpu_mapping_gate',return_value=value) as gate:
            self.assertEqual(run.mapping_gate(self.work,cfg,{},[]),value)
            self.assertEqual(run.mapping_gate(self.work,cfg,{},[]),value)
            gate.assert_called_once()
        changed = copy.deepcopy(cfg)
        changed['source_receipt']['source_sha256'] = 'c'*64
        with self.assertRaisesRegex(ValueError,'Stale50K'):
            run.mapping_gate(self.work,changed,{},[])

    def test_verified_training_requires_condition_protocol_globalstep_and_identical_inits(self):
        cfg = config()
        for condition in run.CONDITIONS:
            child = run.child_dir(self.work,condition)
            folder = child/'train/sra'
            folder.mkdir(parents=True)
            (child/'PROTOCOL.json').write_text(json.dumps(run.condition_config(cfg,condition)))
            (folder/'metadata.json').write_text(json.dumps(dict(initialization={'same':True})))
        with patch.object(run.core,'verified_training',return_value={'step':1000,'global_step':51000}):
            self.assertEqual(run.verify_all_training(self.work,cfg),{'same':True})
            wrong = self.work/'top64/train/sra/metadata.json'
            wrong.write_text(json.dumps(dict(initialization={'same':False})))
            with self.assertRaisesRegex(ValueError,'identical initialization'):
                run.verify_all_training(self.work,cfg)
        with patch.object(run.core,'verified_training',return_value={'step':1000,'global_step':1000}):
            with self.assertRaisesRegex(ValueError,'Incomplete50K'):
                run.verified_training(self.work,cfg,'baseline')

    def summary_fixture(self,missing=None):
        cfg = config()
        receipts = {}
        for i,condition in enumerate(run.CONDITIONS):
            child = run.child_dir(self.work,condition)
            folder = child/'train/sra'
            folder.mkdir(parents=True)
            (child/'PROTOCOL.json').write_text(json.dumps(run.condition_config(cfg,condition)))
            (folder/'metadata.json').write_text('{}')
            (folder/'TRAIN_DONE.json').write_text('{}')
            if condition == 'top64':
                (folder/'statistics.pt').write_bytes(b'SYNTHETIC saved statistics boundary only')
            for weights in ('model','ema'):
                if (condition,weights)==missing:
                    continue
                evaluation = child/'eval/sra'/weights
                evaluation.mkdir(parents=True)
                path = evaluation/'metrics_fixture.json'
                path.write_text(json.dumps(metric(10+i-(weights=='ema'))))
                (evaluation/'DONE.json').write_text('{}')
                receipts[str(evaluation)]={'metrics':str(path)}
        stack=ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(run,'ROOT',self.root))
        stack.enter_context(patch.object(run,'verified_training',return_value={'same_init':True}))
        stack.enter_context(patch.object(run,'verify_all_training',return_value={'same_init':True}))
        stack.enter_context(patch.object(run.ev,'contract',return_value=(None,{})))
        stack.enter_context(patch.object(run.ev,'_verified_done',side_effect=lambda folder,expected:receipts[str(folder)]))
        stack.enter_context(patch.object(run.old_ablation,'statistics_summary',return_value=dict(
            signature=run.base.signature(run.core.training_protocol(run.condition_config(cfg,'top64'),'top64')))))
        return cfg

    def test_summary_reports_all_same_round_metrics_and_three_paired_deltas(self):
        cfg=self.summary_fixture()
        result=run.build_summary(self.work,cfg,'COMPLETE')
        self.assertEqual(len(result['metrics']),6)
        self.assertEqual(result['end_step'],51000)
        self.assertEqual(set(result['statistics']),{'top64'})
        for weights in ('model','ema'):
            self.assertEqual(set(result['deltas'][weights]),{'sra_minus_baseline','top64_minus_baseline','top64_minus_sra'})
            for condition in ('sra','top64'):
                expected={k:result['metrics'][condition+'_'+weights][k]-result['metrics']['baseline_'+weights][k]
                          for k in run.METRICS}
                self.assertEqual(result['deltas'][weights][condition+'_minus_baseline'],expected)
        json.dumps(result,allow_nan=False)

    def test_incomplete_eval_cannot_claim_complete_or_invent_missing_ema(self):
        cfg=self.summary_fixture(missing=('top64','ema'))
        result=run.build_summary(self.work,cfg,'INCOMPLETE')
        self.assertNotIn('top64_ema',result['metrics'])
        self.assertNotIn('top64_minus_baseline',result['deltas']['ema'])
        with self.assertRaisesRegex(ValueError,'fewer than six'):
            run.build_summary(self.work,cfg,'COMPLETE')

    def test_training_complete_is_not_final_complete_and_needs_top64_statistics(self):
        cfg=self.summary_fixture()
        stats=self.work/'top64/train/sra/statistics.pt'
        stats.unlink()
        with self.assertRaisesRegex(ValueError,'Top64 statistics'):
            run.build_summary(self.work,cfg,'TRAINING_COMPLETE')

    def test_changed_child_or_eval_receipt_is_rejected(self):
        cfg=self.summary_fixture()
        with patch.object(run.ev,'_verified_done',side_effect=ValueError('stale eval')):
            with self.assertRaisesRegex(ValueError,'stale eval'):
                run.build_summary(self.work,cfg,'COMPLETE')
        child=self.work/'sra/PROTOCOL.json'
        value=json.loads(child.read_text())
        value['alignment']['ema_decay']=.9999
        child.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'Stale condition'):
            run.build_summary(self.work,cfg,'INCOMPLETE')

    def test_collect_retains_all_big_files_and_includes_small_stats_metadata_sources(self):
        cfg=config()
        retained=[]
        for condition in run.CONDITIONS:
            folder=self.work/condition/'train/sra'
            folder.mkdir(parents=True)
            for name in ('latest.pt','checkpoint_final.pt'):
                p=folder/name;p.write_bytes(b'SYNTHETIC retained big file boundary');retained.append(p)
        stats=self.work/'top64/train/sra/statistics.pt'
        stats.write_bytes(b'SYNTHETIC small statistics')
        (self.work/'PROTOCOL.json').write_text('{"synthetic":true}')
        metadata=self.root/cfg['source_receipt']['metadata_relative']
        metadata.parent.mkdir(parents=True)
        metadata.write_text('{"source_fixture":true}')
        cfg['source_receipt']['metadata_sha256']=run.base.sha256(metadata)
        source=self.root/'experiments/synthetic_source.py'
        source.parent.mkdir()
        source.write_text('# fixture source, never executed\n')
        cfg['sources']={source.relative_to(self.root).as_posix():run.base.sha256(source)}
        before={str(p):p.read_bytes() for p in retained+[stats,metadata,source]}
        with patch.object(run,'ROOT',self.root),patch.object(run,'build_summary',return_value={'status':'COMPLETE','fixture':True}):
            run.collect(self.work,cfg,'COMPLETE')
        latest=json.loads((self.root/'results'/(run.PREFIX+'_LATEST.json')).read_text())
        with tarfile.open(latest['archive']) as archive:
            names=archive.getnames()
            self.assertIn('source_metadata/run_metadata.json',names)
            self.assertIn('run/top64/train/sra/statistics.pt',names)
            self.assertFalse(any(n.endswith('latest.pt') or n.endswith('checkpoint_final.pt') or n.endswith('.npz') for n in names))
        for p in retained+[stats,metadata,source]:
            self.assertEqual(p.read_bytes(),before[str(p)])

    def test_portable_slurm_two_phases_single_gpu_and_no_install_or_checksum_step(self):
        names=('submit_sra_warm50k_1k.sh','slurm_sra_warm50k_1k.sh')
        submit,slurm=[(ROOT/'scripts/places365_official_sit'/n).read_text() for n in names]
        for name in names:
            data=(ROOT/'scripts/places365_official_sit'/name).read_bytes()
            self.assertTrue(data.startswith(b'#!/bin/bash\n'))
            self.assertNotIn(b'\r',data)
            self.assertNotIn(b'local -n',data)
            self.assertIn(b'set -euo pipefail',data)
            self.assertNotIn(b'conda activate',data)
            self.assertNotIn(b'pip install',data)
            self.assertNotIn(b'sha256sum',data)
        self.assertIn('--dependency="afterok:${first}"',submit)
        self.assertIn('PHASE=train',submit)
        self.assertIn('PHASE=eval',submit)
        self.assertIn('0050000.pt',submit)
        self.assertIn('full Places365 train cache missing',submit)
        self.assertIn('Do NOT resubmit both',submit)
        self.assertIn('#SBATCH --gres=gpu:a100-sxm4-40gb:1',slurm)
        self.assertIn('#SBATCH --time=24:00:00',slurm)
        self.assertIn('--phase "${PHASE}"',slurm)


if __name__=='__main__':
    unittest.main()
