"""Offline scratch workflow contracts; synthetic score fixtures are NOT FID."""
from contextlib import ExitStack
import copy
import importlib.util
import json
from pathlib import Path
import re
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.cifar10_sra_scratch20k import run,protocol as p,training
from experiments.sra_residual_sl1_headlr_1k import run as previous

ROOT = Path(__file__).resolve().parents[1]


def config():
    return run.make_config(dict(dataset='CIFAR10',train_images=50000,fixture=True),
        dict(reference={'fixture':True},graph={'fixture':True}),{})


def metric(value):
    return dict(fid=value,sfid=value+20,inception_score=40-value,
        num_samples=10000,fixture='synthetic only; NOT measured generation metrics')


class ScratchWorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='cifar_scratch_workflow_',dir=ROOT/'tmp')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.work = self.root/'results'/p.KEY
        self.work.mkdir(parents=True)

    def test_fixed_scratch_config_is_not_old_cifar_or_mature_finetuning(self):
        cfg = config()
        self.assertEqual(cfg['origin_step'],0)
        self.assertEqual(cfg['steps'],20000)
        self.assertEqual(cfg['seed'],0)
        self.assertEqual(cfg['conditions'],['baseline','sra','residual_top64'])
        self.assertEqual(cfg['milestones'],[5000,10000,20000])
        self.assertEqual(cfg['model'],dict(hidden=384,size=32,classes=10,heads=6,depth=12))
        self.assertEqual(cfg['training'],p.TRAIN)
        self.assertEqual((cfg['training']['lr'],cfg['training']['head_lr']),(1e-4,1e-4))
        self.assertEqual(cfg['training']['betas'],[.9,.999])
        self.assertEqual((cfg['training']['cold_steps'],cfg['training']['ramp_steps']),(1000,1000))
        self.assertFalse(cfg['training']['horizontal_flip'])
        self.assertEqual(cfg['training']['teacher_ema_decay'],.99)
        self.assertEqual(cfg['training']['eval_ema_decay'],.99)
        self.assertNotIn('initial_checkpoint',cfg)
        self.assertNotIn('reference_bundles',cfg)
        self.assertIn('no pretrained',cfg['initialization'])
        self.assertIn('target AND criterion',cfg['comparison'])
        for condition in p.CONDITIONS:
            protocol = training.training_protocol(cfg,condition)
            self.assertEqual(protocol['origin_step'],0)
            self.assertEqual(protocol['loss_type'],'sml1' if condition=='residual_top64' else 'cos')

    def test_configuration_owns_deep_copies(self):
        receipt = {'train':{'hash':'a'}}
        assets = {'reference':{'hash':'b'}}
        source = {'a.py':'c'}
        cfg = run.make_config(receipt,assets,source)
        receipt['train']['hash']='changed';assets['reference']['hash']='changed';source['a.py']='changed'
        self.assertEqual(cfg['data']['train']['hash'],'a')
        self.assertEqual(cfg['evaluation_inputs']['reference']['hash'],'b')
        self.assertEqual(cfg['sources']['a.py'],'c')
        cfg['training']['residual']['ridge']=9
        self.assertEqual(p.TRAIN['residual']['ridge'],.01)

    def test_configuration_entrypoint_uses_only_current_data_assets_sources(self):
        receipt = {'fixture':'pixels-only'}
        assets = {'fixture':'cifar-not-places'}
        with patch.object(run.data,'inspect',return_value=(None,None,receipt)), \
                patch.object(run.ev,'inputs',return_value=({},None,assets)), \
                patch.object(run,'sources',return_value={'fixture.py':'a'*64}):
            cfg = run.configure()
        self.assertEqual(cfg,run.make_config(receipt,assets,{'fixture.py':'a'*64}))

    def test_new_run_key_and_signed_config_protect_old_results(self):
        run.validate_key(p.KEY);run.validate_key(p.KEY+'_retry')
        for bad in (previous.KEY,p.KEY+'x',p.KEY+'_',p.KEY+'/bad','../'+p.KEY,'x'*97):
            with self.subTest(key=bad),self.assertRaises(ValueError):run.validate_key(bad)
        cfg = config()
        run.check_config(self.work,cfg)
        run.check_config(self.work,copy.deepcopy(cfg))
        for key in ('training','sources','data','evaluation_inputs'):
            changed = copy.deepcopy(cfg);changed[key]={'changed':True}
            with self.subTest(key=key),self.assertRaises(ValueError):run.check_config(self.work,changed)
        self.assertEqual(json.loads((self.work/'PROTOCOL.json').read_bytes()),cfg)

    def test_exact_twelve_evaluation_cases_include_no_early_raw(self):
        plan = p.evaluation_cases()
        self.assertEqual(len(plan),12)
        self.assertEqual(len(set(plan)),12)
        for step in p.MILESTONES:
            expected = [(step,c,w) for c in p.CONDITIONS for w in (('ema',) if step<20000 else ('model','ema'))]
            self.assertEqual(p.evaluation_cases(step),expected)
        self.assertEqual(p.evaluation_cases(1000),[])

    def test_train_stage_has_only_three_workers_and_verifies_matching_snapshots(self):
        events = []
        def worker(command):
            self.assertEqual(command[2:4],['--phase','train-worker'])
            self.assertEqual(command[-4:],['--step',10000,'--condition',command[-1]])
            events.append(('worker',command[-1]))
        with ExitStack() as stack:
            stack.enter_context(patch.object(run.ev,'preflight',side_effect=lambda *a:events.append('preflight')))
            stack.enter_context(patch.object(run,'smoke',side_effect=lambda *a:events.append('smoke')))
            stack.enter_context(patch.object(run,'require_smoke',side_effect=lambda *a:events.append('require_smoke')))
            stack.enter_context(patch.object(run,'call',side_effect=worker))
            stack.enter_context(patch.object(run.training,'verify_checkpoint',side_effect=lambda r,c,condition,s:events.append(('verify',condition,s))))
            evaluate = stack.enter_context(patch.object(run.ev,'evaluate'))
            run.execute(self.work,config(),10000,'train',np.empty(0),np.empty(0))
        self.assertEqual(events,['preflight','smoke','require_smoke',
            ('worker','baseline'),('worker','sra'),('worker','residual_top64'),
            ('verify','baseline',10000),('verify','sra',10000),('verify','residual_top64',10000)])
        evaluate.assert_not_called()

    def test_eval_stage_requires_all_three_same_progress_snapshots_before_sampling(self):
        for step in p.MILESTONES:
            events = []
            with patch.object(run,'require_smoke',side_effect=lambda *a:events.append('smoke')), \
                    patch.object(run.training,'verify_checkpoint',side_effect=lambda r,c,condition,s:events.append(('verify',condition,s))), \
                    patch.object(run.ev,'evaluate',side_effect=lambda root,r,c,condition,s,w:events.append(('eval',condition,s,w))), \
                    patch.object(run,'call') as worker:
                run.execute(self.work,config(),step,'eval',None,None)
            expected = ['smoke']+[('verify',c,step) for c in p.CONDITIONS]
            expected += [('eval',c,s,w) for s,c,w in p.evaluation_cases(step)]
            self.assertEqual(events,expected)
            worker.assert_not_called()
        with patch.object(run,'require_smoke'), \
                patch.object(run.training,'verify_checkpoint',side_effect=ValueError('missing model')), \
                patch.object(run.ev,'evaluate') as evaluate:
            with self.assertRaisesRegex(ValueError,'missing model'):
                run.execute(self.work,config(),5000,'eval',None,None)
            evaluate.assert_not_called()

    def test_invalid_stage_or_milestone_fails_before_work(self):
        for step,phase in ((1000,'train'),(20000,'collect'),(5000,'unknown')):
            with self.subTest(step=step,phase=phase),self.assertRaises(ValueError):
                run.execute(self.work,config(),step,phase,None,None)

    def test_gpu_smoke_must_produce_current_signed_receipts_and_cached_receipts_revalidate(self):
        cfg = config();calls=[]
        def child(command):
            condition = command[-1];calls.append(condition)
            p.atomic_json(self.work/'smoke'/(condition+'.json'),dict(status='PASS',condition=condition,workflow=p.signature(cfg)))
        with patch.object(run,'call',side_effect=child),patch.object(run.ev,'smoke_metrics') as metric_smoke:
            run.smoke(self.work,cfg,None,None)
            self.assertEqual(calls,list(p.CONDITIONS))
            run.require_smoke(self.work,cfg)
            run.smoke(self.work,cfg,None,None)
            self.assertEqual(calls,list(p.CONDITIONS))
            self.assertEqual(metric_smoke.call_count,2)
        p.atomic_json(self.work/'smoke/sra.json',dict(status='PASS',condition='sra',workflow='wrong'))
        with patch.object(run,'call') as child,patch.object(run.ev,'smoke_metrics'):
            with self.assertRaisesRegex(ValueError,'Stale'):run.smoke(self.work,cfg,None,None)
            child.assert_not_called()
        p.atomic_json(self.work/'smoke/COMPLETE.json',dict(status='PASS',workflow='wrong'))
        with self.assertRaisesRegex(ValueError,'changed'):run.require_smoke(self.work,cfg)

    def signed_smoke_fixture(self,cfg):
        def child(command):
            condition = command[-1]
            p.atomic_json(self.work/'smoke'/(condition+'.json'),
                dict(status='PASS',condition=condition,workflow=p.signature(cfg),fixture=True))
        with patch.object(run,'call',side_effect=child),patch.object(run.ev,'smoke_metrics'):
            run.smoke(self.work,cfg,None,None)
        run.require_smoke(self.work,cfg)

    def test_same_workflow_baseline_smoke_cannot_substitute_for_sra(self):
        cfg = config();self.signed_smoke_fixture(cfg)
        baseline = json.loads((self.work/'smoke/baseline.json').read_bytes())
        p.atomic_json(self.work/'smoke/sra.json',baseline)
        # Even if a copied receipt has the same workflow and its new bytes are
        # rebound in COMPLETE, the per-condition identity must still reject it.
        complete = json.loads((self.work/'smoke/COMPLETE.json').read_bytes())
        complete['receipts']['sra'] = p.sha256(self.work/'smoke/sra.json')
        p.atomic_json(self.work/'smoke/COMPLETE.json',complete)
        with patch.object(run,'call') as child,patch.object(run.ev,'smoke_metrics'):
            with self.assertRaisesRegex(ValueError,'Stale'):run.smoke(self.work,cfg,None,None)
            child.assert_not_called()
        with self.assertRaisesRegex(ValueError,'per-condition'):run.require_smoke(self.work,cfg)

    def test_completed_smoke_detects_child_content_change_even_when_identity_matches(self):
        cfg = config();self.signed_smoke_fixture(cfg)
        path = self.work/'smoke/residual_top64.json'
        child = json.loads(path.read_bytes())
        child['probe_result_changed_after_complete'] = True
        p.atomic_json(path,child)
        self.assertEqual(child['condition'],'residual_top64')
        self.assertEqual(child['workflow'],p.signature(cfg))
        with self.assertRaisesRegex(ValueError,'per-condition'):run.require_smoke(self.work,cfg)

    def summary_fixture(self,missing=None,all_trained=True):
        cfg = config();done_values={}
        for step in p.MILESTONES:
            for condition in p.CONDITIONS:
                train = self.work/condition/'train';train.mkdir(parents=True,exist_ok=True)
                if all_trained:
                    p.atomic_json(train/f'checkpoint_{step:07d}.json',{'synthetic':True})
            for _,condition,weights in p.evaluation_cases(step):
                if (step,condition,weights)==missing:continue
                done_path = run.ev.done_path(self.work,condition,step,weights)
                done_path.parent.mkdir(parents=True,exist_ok=True)
                p.atomic_json(done_path,{'synthetic':True})
                value = metric(20-step/10000-p.CONDITIONS.index(condition))
                metric_path = done_path.parent/'synthetic_metrics.json'
                p.atomic_json(metric_path,value)
                done_values[(condition,step,weights)] = dict(metrics=str(metric_path))
        stack = ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(run.training,'verify_checkpoint',return_value=({},Path('fixture.pt'))))
        stack.enter_context(patch.object(run.ev,'verified',side_effect=lambda root,r,c,condition,step,w:done_values[(condition,step,w)]))
        return cfg

    def test_summary_reports_all_actual_metrics_and_same_progress_baseline_deltas(self):
        cfg = self.summary_fixture()
        value = run.summary(self.work,cfg)
        self.assertEqual(value['status'],'COMPLETE')
        self.assertEqual(len(value['metrics']),12)
        self.assertEqual(len(value['trained']),9)
        self.assertEqual(len(value['completed_evaluations']),12)
        self.assertEqual(len(value['deltas']),8)
        for step in p.MILESTONES:
            for weights in (('ema',) if step<20000 else ('model','ema')):
                baseline = value['metrics'][f'{step}/baseline/{weights}']
                for condition in ('sra','residual_top64'):
                    actual = value['metrics'][f'{step}/{condition}/{weights}']
                    self.assertEqual(value['deltas'][f'{step}/{condition}_minus_baseline/{weights}'],
                        {k:actual[k]-baseline[k] for k in ('fid','sfid','inception_score')})
        failed = run.summary(self.work,cfg,error='intentional fixture error')
        self.assertEqual(failed['status'],'FAILED_RETAINED')

    def test_missing_one_eval_cannot_complete_and_no_fake_metrics_are_invented(self):
        cfg = self.summary_fixture(missing=(20000,'sra','ema'))
        value = run.summary(self.work,cfg)
        self.assertEqual(value['status'],'TRAINING_COMPLETE')
        self.assertEqual(len(value['metrics']),11)
        self.assertNotIn('20000/sra/ema',value['metrics'])
        self.assertNotIn('20000/sra_minus_baseline/ema',value['deltas'])

    def test_missing_same_progress_baseline_means_no_auxiliary_delta(self):
        cfg = self.summary_fixture(missing=(5000,'baseline','ema'))
        value = run.summary(self.work,cfg)
        self.assertNotIn('5000/baseline/ema',value['metrics'])
        self.assertFalse(any(k.startswith('5000/') for k in value['deltas']))
        self.assertIn('10000/sra_minus_baseline/ema',value['deltas'])

    def test_existing_unverified_eval_fails_instead_of_trusting_its_summary(self):
        cfg = self.summary_fixture()
        with patch.object(run.ev,'verified',return_value=None):
            with self.assertRaisesRegex(ValueError,'validation'):run.summary(self.work,cfg)

    def test_collection_keeps_all_large_files_and_packs_only_json_and_bound_sources(self):
        cfg = self.summary_fixture()
        source = self.root/'fixture.py';source.write_bytes(b'# harmless synthetic fixture\n')
        cfg['sources'] = {'fixture.py':p.sha256(source)}
        weight = self.work/'baseline/train/checkpoint_0020000.pt';weight.write_bytes(b'keep me')
        latest = self.work/'baseline/train/latest.pt';latest.write_bytes(b'full optimizer state placeholder')
        sample = self.work/'baseline/eval/step_0020000/model/samples.npz';sample.write_bytes(b'keep samples')
        matrix = self.work/'residual_top64/train/statistics.pt';matrix.write_bytes(b'keep matrices')
        with patch.object(run,'ROOT',self.root):
            value = run.collect(self.work,cfg)
        self.assertEqual(value['status'],'COMPLETE')
        latest_json = json.loads((self.root/'results'/(p.PREFIX+'_LATEST.json')).read_bytes())
        with tarfile.open(latest_json['archive']) as archive:
            names = archive.getnames()
            self.assertIn('source/fixture.py',names)
            self.assertIn('run/SUMMARY.json',names)
            self.assertFalse(any(n.endswith(('.pt','.npz','.npy')) for n in names))
        for path in (weight,latest,sample,matrix):self.assertTrue(path.is_file())

    def test_source_manifest_names_actual_new_tests_and_old_dependencies_are_immutable(self):
        path = ROOT/'scripts/build_cifar10_sra_scratch20k_upload.py'
        spec = importlib.util.spec_from_file_location('cifar_scratch_builder_fixture',path)
        builder = importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        expected = set(builder.FILES)|{'experiments/cifar10_sra_scratch20k/PROJECT_SOURCES.json'}
        self.assertEqual(set(run.NEW_FILES),expected)
        self.assertEqual(len(run.NEW_FILES),17)
        self.assertIn('tests/test_cifar10_sra_scratch20k_workflow.py',expected)
        self.assertIn('tests/test_cifar10_sra_scratch20k_core.py',expected)
        self.assertFalse(expected & set(previous.sources()))
        copied = self.root/'experiment';copied.mkdir()
        existing = self.root/'old.py';existing.write_bytes(b'old source')
        p.atomic_json(copied/'PROJECT_SOURCES.json',dict(project_sources={'old.py':p.sha256(existing)}))
        for name in run.NEW_FILES:
            selected = self.root/name;selected.parent.mkdir(parents=True,exist_ok=True)
            selected.write_bytes(b'new synthetic source')
        with patch.object(run,'ROOT',self.root),patch.object(run,'HERE',copied):
            bound = run.sources()
            self.assertEqual(len(bound),18)
            existing.write_bytes(b'changed old source')
            with self.assertRaisesRegex(ValueError,'Immutable'):run.sources()

    def test_portable_offline_slurm_has_one_gpu_and_six_ordered_dependent_stages(self):
        folder = ROOT/'scripts/cifar10_sra_scratch20k'
        submit = (folder/'submit_cifar10_sra_scratch20k.sh').read_bytes()
        slurm = (folder/'slurm_cifar10_sra_scratch20k.sh').read_bytes()
        for content in (submit,slurm):
            self.assertTrue(content.startswith(b'#!/bin/bash\n'))
            self.assertNotIn(b'\r',content)
            self.assertNotIn(b'local -n',content)
            self.assertNotIn(b'source activate',content)
            self.assertNotIn(b'pip install',content)
            self.assertNotIn(b'curl ',content)
            self.assertNotIn(b'wget ',content)
            self.assertNotIn(b'rm -',content)
        text = submit.decode()
        self.assertIn('afterok:',text)
        self.assertIn('sbatch',text)
        stages = re.findall(r'(?<![A-Za-z])(train|eval):(5000|10000|20000)(?![0-9])',text)
        self.assertEqual(stages,[('train','5000'),('eval','5000'),('train','10000'),
            ('eval','10000'),('train','20000'),('eval','20000')])
        self.assertIn('--phase',text)
        self.assertIn('precheck',text)
        self.assertIn(b'--gres=gpu:a100-sxm4-40gb:1',slurm)
        self.assertIn(b'--time=24:00:00',slurm)
        self.assertIn(b'bin/python',slurm)
        self.assertIn(b'experiments/cifar10_sra_scratch20k/run.py',slurm)


if __name__=='__main__':
    unittest.main()
