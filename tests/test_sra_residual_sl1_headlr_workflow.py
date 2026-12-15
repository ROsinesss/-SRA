"""Single missing-cell workflow; synthetic metric fixtures are not measured FID."""
from contextlib import ExitStack
import copy
import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.sra_residual_sl1_headlr_1k import run, reference
from experiments.sra_backbone_lr_1k import run as high
from experiments.sra_warm50k_1k import run as warm

ROOT = Path(__file__).resolve().parents[1]


def metric(value):
    return dict(fid=value,sfid=value+20,inception_score=40-value,num_samples=10000,
                fixture='SYNTHETIC ONLY, not measured FID')


def receipt():
    return dict(source_relative='results/fixture/checkpoints/0050000.pt',source_sha256='a'*64,
        metadata_relative='results/fixture/metadata.json',metadata_sha256='b'*64,
        cache=dict(path='data/full_fixture',rows=3606920))


def old_config():
    cfg=warm.compose_config(receipt(),{'fixture':True},{},{})
    cfg['alignment'].update(type='cos',cosine_dim=1,eval_ema_decay=.99,
        teacher_decays={'combo':.99},coefficients={'combo':.2})
    cfg['head_learning_rates']=dict(combo=1e-4)
    return cfg


def controls():
    return dict(version=1,bundles={},metrics={c+'_'+w:metric(10+i)
        for i,c in enumerate(reference.CONTROLS) for w in ('model','ema')})


def config():
    return run.compose_config(receipt(),{'fixture':True},{},{'fixture':True},controls(),old_config())


class ResidualSL1HeadLRWorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        temp=tempfile.TemporaryDirectory(prefix='residual_sl1_head_workflow_',dir=ROOT/'tmp')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.work=self.root/'results'/run.KEY
        self.work.mkdir(parents=True)

    def test_protocol_is_one_new_residual_cell_and_correct_criterion(self):
        cfg=config()
        self.assertEqual(cfg['conditions'],['residual_top64'])
        self.assertEqual((cfg['origin_step'],cfg['steps'],cfg['end_step']),(50000,1000,51000))
        self.assertEqual(cfg['optimizer']['lr'],2e-5)
        self.assertEqual(cfg['head_learning_rates'],dict(residual_top64=1e-4))
        self.assertEqual(cfg['alignment']['loss_types'],dict(residual_top64='sml1'))
        self.assertEqual(cfg['alignment']['smooth_l1_beta'],.05)
        self.assertIsNone(cfg['alignment']['cosine_dim'])
        self.assertEqual(cfg['alignment']['coefficients'],dict(residual_top64=.2))
        self.assertEqual(cfg['alignment']['teacher_decays'],dict(residual_top64=.99))
        self.assertEqual(cfg['alignment']['eval_ema_decay'],.99)
        self.assertEqual(cfg['residual_target'],run.core.TARGET_CONFIG)
        self.assertEqual(run.core.training_protocol(cfg,'residual_top64')['loss_type'],'sml1')
        self.assertEqual(reference.CONTROLS,('baseline','combo','residual_top64_sml1','high_residual_top64'))
        self.assertIn('target pipeline AND criterion',cfg['interpretation'])

    def test_compose_requires_every_actual_reference_not_a_fake_baseline(self):
        for c in reference.CONTROLS:
            for w in ('model','ema'):
                cs=controls();cs['metrics'].pop(c+'_'+w)
                with self.subTest(c=c,w=w),self.assertRaisesRegex(ValueError,'Missing required verified control'):
                    run.compose_config(receipt(),{'fixture':True},{},{},cs,old_config())

    def test_common_comparison_changes_only_declared_high_lr_reference(self):
        current=config()
        for value in (2e-5,1e-4):
            old=copy.deepcopy(current);old['optimizer']['lr']=value
            before=copy.deepcopy((current,old))
            reference.assert_common(current,old)
            self.assertEqual((current,old),before)
        for field in ('cache','source_receipt','evaluation'):
            changed=copy.deepcopy(current);changed[field]={'changed':True}
            with self.assertRaises(ValueError):reference.assert_common(changed,current)
        for key,value in (('lr',5e-5),('clip',2),('global_batch',128),('weight_decay',.1)):
            changed=copy.deepcopy(current);changed['optimizer'][key]=value
            with self.assertRaises(ValueError):reference.assert_common(changed,current)
        old=copy.deepcopy(current);old['optimizer']['lr']=5e-5
        with self.assertRaises(ValueError):reference.assert_common(current,old)

    def test_new_namespace_protects_old_runs_and_child_config_is_deep_copy(self):
        run.validate_run_key(run.KEY);run.validate_run_key(run.KEY+'_retry')
        for bad in (high.KEY,run.KEY+'x',run.KEY+'_',run.KEY+'/bad','../'+run.KEY,'x'*97):
            with self.assertRaises(ValueError):run.validate_run_key(bad)
        cfg=config();child=run.condition_config(cfg,'residual_top64')
        child['alignment']['coefficients']['residual_top64']=9
        self.assertEqual(cfg['alignment']['coefficients']['residual_top64'],.2)
        for condition in ('baseline','sra','top64'):
            with self.assertRaises(ValueError):run.condition_config(cfg,condition)

    def test_source_closure_seals_actual_new_tests_and_has_no_old_path_overlap(self):
        path=ROOT/'scripts/build_sra_residual_sl1_headlr_1k_upload.py'
        spec=importlib.util.spec_from_file_location('sl1_head_upload_fixture',path)
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        expected=set(builder.FILES)|{'experiments/sra_residual_sl1_headlr_1k/PROJECT_SOURCES.json',
                                    'experiments/sra_residual_sl1_headlr_1k/REFERENCE_EXPECTED.json'}
        self.assertEqual(set(run.NEW_FILES),expected)
        self.assertEqual(len(run.NEW_FILES),12)
        self.assertIn('tests/test_sra_residual_sl1_headlr_core.py',expected)
        self.assertIn('tests/test_sra_residual_sl1_headlr_workflow.py',expected)
        self.assertFalse(expected & set(high.sources()))

    def test_gate_then_one_smoke_decode_then_only_one_training_worker(self):
        events=[];cfg=config()
        with ExitStack() as stack:
            stack.enter_context(patch.object(run.ev,'preflight',side_effect=lambda *a,**k:events.append('decode' if k.get('decode') else 'preflight')))
            stack.enter_context(patch.object(run,'mapping_gate',side_effect=lambda *a:events.append('mapping')))
            stack.enter_context(patch.object(run,'smoke',side_effect=lambda *a:events.append(('smoke',a[-1])) or {'initialization':cfg['source_receipt']}))
            stack.enter_context(patch.object(run.original,'call',side_effect=lambda cmd:events.append(('worker',cmd[-1]))))
            stack.enter_context(patch.object(run,'require_gate',side_effect=lambda *a:events.append('gate')))
            stack.enter_context(patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('verified')))
            evaluate=stack.enter_context(patch.object(run.ev,'evaluate'))
            run.execute(self.work,cfg,{},np.arange(8),'train')
        self.assertEqual(events,['preflight','mapping',('smoke','residual_top64'),'decode',
            ('worker','residual_top64'),'gate','verified'])
        evaluate.assert_not_called()

    def test_precheck_does_not_train_or_sample(self):
        with patch.object(run.ev,'preflight') as pf,patch.object(run,'require_gate') as gate, \
                patch.object(run.original,'call') as worker,patch.object(run.ev,'evaluate') as evaluate:
            run.execute(self.work,config(),{},[],'precheck')
        pf.assert_called_once();gate.assert_not_called();worker.assert_not_called();evaluate.assert_not_called()

    def test_eval_exactly_two_serial_pairs_no_new_baseline_or_sra(self):
        events=[]
        with patch.object(run,'require_gate',side_effect=lambda *a:events.append('gate')), \
                patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('training')), \
                patch.object(run.ev,'evaluate',side_effect=lambda root,child,c,a,w:events.append((child.name,w))):
            run.execute(self.work,config(),{},[],'eval')
        self.assertEqual(events,['gate','training',('residual_top64','model'),('residual_top64','ema')])
        for phase in ('eval','collect'):
            with self.assertRaisesRegex(ValueError,'Missing'):run.execute(self.work,config(),{},[],phase)

    def test_mapping_gate_is_signed_and_revalidated_not_copied(self):
        value={'status':'PASS','fixture':'mock receipt only'}
        with patch.object(run.gate,'gpu_mapping_gate',return_value=value) as calculate, \
                patch.object(run.gate,'validate_gate_receipt',side_effect=lambda v,c:v) as validate:
            self.assertEqual(run.mapping_gate(self.work,config(),{},[]),value)
            self.assertEqual(run.mapping_gate(self.work,config(),{},[]),value)
            self.assertEqual(validate.call_count,3);calculate.assert_called_once()
        with patch.object(run.gate,'validate_gate_receipt',side_effect=ValueError('stale')):
            with self.assertRaisesRegex(ValueError,'stale'):run.require_gate(self.work,config())

    def summary_fixture(self,missing=None):
        cfg=config();paths={};child=self.work/'residual_top64'
        folder=child/'train/sra';folder.mkdir(parents=True)
        run.base.atomic_json(child/'PROTOCOL.json',run.condition_config(cfg,'residual_top64'))
        run.base.atomic_json(folder/'TRAIN_DONE.json',{'fixture':True})
        (folder/'checkpoint_final.pt').write_bytes(b'preservedweight')
        for w in ('model','ema'):
            if w==missing:continue
            evaluation=child/'eval/sra'/w;evaluation.mkdir(parents=True)
            m=evaluation/'metric_fixture.json';run.base.atomic_json(m,metric(9-(w=='ema')))
            run.base.atomic_json(evaluation/'DONE.json',{'fixture':True})
            paths[str(evaluation)]=dict(metrics=str(m))
        stack=ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(run,'ROOT',self.root))
        stack.enter_context(patch.object(run,'require_gate'))
        stack.enter_context(patch.object(run,'verify_all_training'))
        stack.enter_context(patch.object(run,'verified_training',return_value=cfg['source_receipt']))
        stack.enter_context(patch.object(run.ev,'contract',return_value=(None,{})))
        stack.enter_context(patch.object(run.ev,'_verified_done',side_effect=lambda p,e:paths[str(p)]))
        return cfg

    def test_summary_compares_actual_low_baseline_sra_and_two_sl1_controls(self):
        cfg=self.summary_fixture();summary=run.build_summary(self.work,cfg,'COMPLETE')
        self.assertEqual(len(summary['metrics']),2)
        for w in ('model','ema'):
            self.assertEqual(set(summary['deltas'][w]),{'residual_top64_minus_'+c for c in reference.CONTROLS})
            for c in reference.CONTROLS:
                for k in run.METRICS:
                    self.assertEqual(summary['deltas'][w]['residual_top64_minus_'+c][k],
                        summary['metrics']['residual_top64_'+w][k]-cfg['reference']['metrics'][c+'_'+w][k])
        json.dumps(summary,allow_nan=False)

    def test_partial_eval_cannot_invent_ema_or_complete(self):
        cfg=self.summary_fixture(missing='ema')
        summary=run.build_summary(self.work,cfg,'TRAINING_COMPLETE')
        self.assertEqual(set(summary['metrics']),{'residual_top64_model'})
        self.assertEqual(summary['deltas']['ema'],{})
        with self.assertRaisesRegex(ValueError,'Two verified'):run.build_summary(self.work,cfg,'COMPLETE')

    def test_missing_control_cannot_be_silently_replaced_with_high_baseline(self):
        cfg=self.summary_fixture();cfg['reference']['metrics'].pop('baseline_model')
        run.base.atomic_json(self.work/'residual_top64/PROTOCOL.json',run.condition_config(cfg,'residual_top64'))
        with self.assertRaisesRegex(ValueError,'Missing verified control'):
            run.build_summary(self.work,cfg,'COMPLETE')

    def test_collect_keeps_weights_and_emits_only_small_evidence(self):
        cfg=self.summary_fixture();folder=self.root/reference.RUN;folder.mkdir()
        ref=folder/'reference_fixture.json';run.base.atomic_json(ref,{'not_score':True})
        cfg['reference']['bundles']={'backbone_lr':dict(run_relative=reference.RUN,
            files={'reference_fixture.json':run.base.sha256(ref)})}
        run.base.atomic_json(self.work/'residual_top64/PROTOCOL.json',run.condition_config(cfg,'residual_top64'))
        run.collect(self.work,cfg,'COMPLETE')
        latest=json.loads((self.root/'results'/(run.PREFIX+'_LATEST.json')).read_bytes())
        self.assertEqual(latest['status'],'COMPLETE')
        with tarfile.open(latest['archive']) as tar:
            self.assertIn('reference/backbone_lr/reference_fixture.json',tar.getnames())
            self.assertFalse(any(n.endswith('.pt') for n in tar.getnames()))
        self.assertTrue((self.work/'residual_top64/train/sra/checkpoint_final.pt').exists())

    def reference_fixture(self):
        folder=self.root/reference.RUN;folder.mkdir()
        prior=controls();prior['metrics'].pop('high_residual_top64_model');prior['metrics'].pop('high_residual_top64_ema')
        old=old_config()
        cfg=high.compose_config(receipt(),{'fixture':True},{},{},prior,old)
        metrics={condition+'_'+w:metric(13+i-(w=='ema'))
            for i,condition in enumerate(high.CONDITIONS) for w in ('model','ema')}
        run.base.atomic_json(folder/'PROTOCOL.json',cfg)
        run.base.atomic_json(folder/'SUMMARY.json',dict(status='COMPLETE',error=None,
            workflow_signature=run.base.signature(cfg),metrics=metrics))
        run.base.atomic_json(folder/'MAPPING_GATE.json',{'fixture':'mock gate'})
        paths={}
        for condition in high.CONDITIONS:
            for weights in ('model','ema'):
                p=folder/condition/'eval/sra'/weights/'metric_fixture.json';p.parent.mkdir(parents=True)
                run.base.atomic_json(p,metrics[condition+'_'+weights]);paths[(condition,weights)]=p
        for i in range(349):
            p=folder/'fixture'/f'{i:03d}.json';p.parent.mkdir(exist_ok=True)
            run.base.atomic_json(p,{'fixture':i})
        files={p.relative_to(folder).as_posix():run.base.sha256(p) for p in folder.rglob('*.json')}
        self.assertEqual(len(files),358)
        here=self.root/'expected';here.mkdir()
        run.base.atomic_json(here/'REFERENCE_EXPECTED.json',dict(version=1,run_relative=reference.RUN,
            files=files,prior_bundles=prior['bundles']))
        stack=ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(reference,'HERE',here))
        stack.enter_context(patch.object(reference.previous.reference,'load',return_value=(prior,old)))
        stack.enter_context(patch.object(reference.gate,'validate_gate_receipt'))
        stack.enter_context(patch.object(reference.previous,'verified_training',return_value=receipt()))
        stack.enter_context(patch.object(reference.ev,'contract',return_value=(None,{})))
        stack.enter_context(patch.object(reference.ev,'_verified_done',side_effect=lambda p,e:
            dict(metrics=str(paths[(p.parent.parent.parent.name,p.name)]))))
        return folder,here,cfg,metrics

    def test_reference_validates_actual_high_three_pairs_and_is_read_only(self):
        folder,_,_,metrics=self.reference_fixture()
        before={p:p.read_bytes() for p in folder.rglob('*') if p.is_file()}
        refs,old=reference.load(self.root,receipt(),{'fixture':True})
        for condition in high.CONDITIONS:
            for w in ('model','ema'):
                self.assertEqual(refs['metrics']['high_'+condition+'_'+w],metrics[condition+'_'+w])
        self.assertEqual(old['optimizer']['lr'],2e-5)
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        run.base.atomic_json(folder/'SUMMARY.json',{'changed':True})
        with self.assertRaisesRegex(ValueError,'Missing/changed'):reference.load(self.root,receipt(),{'fixture':True})

    def test_reference_rejects_shortened_bindings_and_unsafe_paths(self):
        _,here,_,_=self.reference_fixture()
        expected=json.loads((here/'REFERENCE_EXPECTED.json').read_bytes())
        expected['files'].pop(next(iter(expected['files'])))
        run.base.atomic_json(here/'REFERENCE_EXPECTED.json',expected)
        with self.assertRaisesRegex(ValueError,'358'):reference.load(self.root,receipt(),{'fixture':True})
        expected['files']['../outside.json']='0'*64
        run.base.atomic_json(here/'REFERENCE_EXPECTED.json',expected)
        with self.assertRaisesRegex(ValueError,'Unsafe'):reference.load(self.root,receipt(),{'fixture':True})

    def test_reference_rejects_different_source_assets_loss_or_metrics(self):
        folder,here,cfg,metrics=self.reference_fixture()
        for r,a in ((dict(receipt(),source_sha256='d'*64),{'fixture':True}),(receipt(),{'changed':True})):
            with self.assertRaises(ValueError):reference.load(self.root,r,a)
        wrong=copy.deepcopy(cfg);wrong['alignment']['loss_types']['residual_top64']='cos'
        run.base.atomic_json(folder/'PROTOCOL.json',wrong)
        run.base.atomic_json(folder/'SUMMARY.json',dict(status='COMPLETE',error=None,
            workflow_signature=run.base.signature(wrong),metrics=metrics))
        expected=json.loads((here/'REFERENCE_EXPECTED.json').read_bytes())
        for name in ('PROTOCOL.json','SUMMARY.json'):expected['files'][name]=run.base.sha256(folder/name)
        run.base.atomic_json(here/'REFERENCE_EXPECTED.json',expected)
        with self.assertRaisesRegex(ValueError,'recipe differs'):reference.load(self.root,receipt(),{'fixture':True})

    def test_reference_rejects_incomplete_eval_even_with_valid_all_json_hashes(self):
        self.reference_fixture()
        with patch.object(reference.ev,'_verified_done',return_value=None):
            with self.assertRaisesRegex(ValueError,'evaluation incomplete'):
                reference.load(self.root,receipt(),{'fixture':True})

    def test_offline_portable_slurm_with_dependent_two_eval_recovery(self):
        folder=ROOT/'scripts/places365_official_sit'
        submit=(folder/'submit_sra_residual_sl1_headlr_1k.sh').read_bytes()
        slurm=(folder/'slurm_sra_residual_sl1_headlr_1k.sh').read_bytes()
        for content in (submit,slurm):
            self.assertTrue(content.startswith(b'#!/bin/bash\n'))
            for forbidden in (b'\r',b'local -n',b'conda activate',b'pip install',b'sha256sum',b'rm -'):
                self.assertNotIn(forbidden,content)
        self.assertIn(b'--dependency="afterok:${first}"',submit)
        self.assertIn(b'Do NOT resubmit both',submit)
        self.assertIn(b'--gres=gpu:a100-sxm4-40gb:1',slurm)
        self.assertIn(b'backboneLR2e-5/headLR1e-4',slurm)
        self.assertIn(b'experiments/sra_residual_sl1_headlr_1k/run.py',slurm)


if __name__=='__main__':unittest.main()
