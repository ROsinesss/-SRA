"""Three high-backbone-LR forks/six evaluations; synthetic scores are not FID."""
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

from experiments.sra_backbone_lr_1k import run, reference
from experiments.sra_cosine_targets_1k import run as previous
from experiments.sra_warm50k_1k import run as warm_run

ROOT = Path(__file__).resolve().parents[1]


def metric(v):
    return dict(fid=v,sfid=v+20,inception_score=40-v,num_samples=10000,
                fixture='SYNTHETIC ONLY, not measured FID')


def receipt():
    return dict(source_relative='results/fixture/checkpoints/0050000.pt',source_sha256='a'*64,
        metadata_relative='results/fixture/metadata.json',metadata_sha256='b'*64,
        cache=dict(path='data/full_fixture',rows=3606920))


def config():
    r=receipt();assets={'fixture':True}
    old=warm_run.compose_config(r,assets,{}, {})
    old['alignment'].update(type='cos',cosine_dim=1,warmup_updates=200,eval_ema_decay=.99,
        teacher_decays={'combo':.99},coefficients={'combo':.2})
    old['head_learning_rates']=dict(combo=1e-4)
    controls=dict(bundles={},metrics={c+'_'+w:metric(10+i) for i,c in enumerate(reference.CONTROLS)
                                     for w in ('model','ema')})
    return run.compose_config(r,assets,{}, {'environment_fixture':True},controls,old)


class BackboneLRWorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        temp=tempfile.TemporaryDirectory(prefix='backbone_lr_workflow_',dir=ROOT/'tmp')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve();self.work=self.root/'results'/run.KEY
        self.work.mkdir(parents=True)

    def test_protocol_has_three_high_lr_forks_from_same_mature_source(self):
        c=config()
        self.assertEqual(c['conditions'],['baseline','sra','residual_top64'])
        self.assertEqual((c['origin_step'],c['steps'],c['end_step']),(50000,1000,51000))
        self.assertEqual(c['head_learning_rates'],dict(baseline=1e-4,sra=1e-4,residual_top64=1e-4))
        self.assertEqual(c['alignment']['coefficients'],dict(baseline=0.,sra=.2,residual_top64=.2))
        self.assertEqual(c['alignment']['teacher_decays'],dict(baseline=.99,sra=.99,residual_top64=.99))
        self.assertEqual(c['alignment']['eval_ema_decay'],.99)
        self.assertEqual(c['alignment']['warmup_updates'],200)
        self.assertEqual(c['alignment']['cosine_dim'],1)
        self.assertEqual(c['alignment']['type'],'per_condition')
        self.assertEqual(c['alignment']['loss_types'],dict(baseline='cos',sra='cos',residual_top64='sml1'))
        self.assertEqual(c['alignment']['smooth_l1_beta'],.05)
        self.assertEqual(c['optimizer']['lr'],1e-4)
        self.assertEqual(c['optimizer']['global_batch'],256)
        self.assertEqual(c['residual_target'],run.core.TARGET_CONFIG)
        self.assertEqual(reference.LOW_LR_MAP['residual_top64'],'residual_top64_sml1')
        for condition in run.CONDITIONS:
            protocol=run.core.training_protocol(c,condition)
            self.assertEqual(protocol['auxiliary_max'],run.core.MAX_ALIGNMENTS[condition])
            child=run.condition_config(c,condition)
            child['alignment']['coefficients'][condition]=9
            self.assertNotEqual(c['alignment']['coefficients'][condition],9)
        with self.assertRaises(ValueError):run.condition_config(c,'combo')

    def test_common_protocol_rejects_changed_backbone_inputs_or_evaluation(self):
        old=copy.deepcopy(config());old['optimizer']['lr']=2e-5
        for name in ('optimizer','cache','evaluation','source_receipt'):
            changed=copy.deepcopy(config());changed[name]={'changed':True}
            with self.subTest(name=name),self.assertRaises(ValueError):reference.assert_common(changed,old)

    def test_common_comparison_allows_only_declared_runtime_lr_change(self):
        current=config();old=copy.deepcopy(current);old['optimizer']['lr']=2e-5
        before=copy.deepcopy((current,old))
        reference.assert_common(current,old)
        self.assertEqual((current,old),before)
        for scope,key,value in (('current','lr',5e-5),('old','lr',1e-4),
                                ('current','clip',2.),('current','weight_decay',.01),
                                ('current','global_batch',128)):
            a,b=copy.deepcopy((current,old))
            (a if scope=='current' else b)['optimizer'][key]=value
            with self.subTest(scope=scope,key=key),self.assertRaises(ValueError):reference.assert_common(a,b)

    def test_namespace_protects_historical_runs_and_path_escape(self):
        run.validate_run_key(run.KEY);run.validate_run_key(run.KEY+'_retry')
        for bad in (previous.KEY,run.KEY+'x',run.KEY+'_',run.KEY+'/bad','../'+run.KEY,'x'*97):
            with self.assertRaises(ValueError):run.validate_run_key(bad)

    def test_source_manifest_seals_new_tests_without_overwriting_previous_dependencies(self):
        path=ROOT/'scripts/build_sra_backbone_lr_1k_upload.py'
        spec=importlib.util.spec_from_file_location('targets_upload_fixture',path)
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        expected=set(builder.FILES)|{'experiments/sra_backbone_lr_1k/PROJECT_SOURCES.json',
                                     'experiments/sra_backbone_lr_1k/REFERENCE_EXPECTED.json'}
        self.assertEqual(set(run.NEW_FILES),expected)
        self.assertEqual(len(run.NEW_FILES),len(expected))
        self.assertIn('tests/test_sra_backbone_lr_core.py',expected)
        self.assertIn('tests/test_sra_backbone_lr_workflow.py',expected)
        self.assertNotIn('tests/test_sra_cosine_targets_core.py',expected)
        self.assertNotIn('tests/test_sra_cosine_targets_workflow.py',expected)
        self.assertNotIn('tests/test_sra_cosine_combo_core.py',expected)
        self.assertNotIn('tests/test_sra_cosine_combo_workflow.py',expected)
        self.assertFalse(expected & set(previous.sources()))

    def test_training_gate_three_smokes_decode_then_three_serial_workers(self):
        events=[];c=config()
        with ExitStack() as st:
            st.enter_context(patch.object(run.ev,'preflight',side_effect=lambda *a,**k:events.append('decode' if k.get('decode') else 'preflight')))
            st.enter_context(patch.object(run,'mapping_gate',side_effect=lambda *a:events.append('mapping')))
            st.enter_context(patch.object(run,'smoke',side_effect=lambda *a:events.append(('smoke',a[-1])) or {'initialization':c['source_receipt']}))
            st.enter_context(patch.object(run.original,'call',side_effect=lambda cmd:events.append(('worker',cmd[-1]))))
            st.enter_context(patch.object(run,'require_gate',side_effect=lambda *a:events.append('gate')))
            st.enter_context(patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('verified')))
            evaluate=st.enter_context(patch.object(run.ev,'evaluate'))
            run.execute(self.work,c,{},np.arange(8),'train')
        self.assertEqual(events,['preflight','mapping',('smoke','baseline'),('smoke','sra'),('smoke','residual_top64'),
            'decode',('worker','baseline'),('worker','sra'),('worker','residual_top64'),'gate','verified'])
        evaluate.assert_not_called()

    def test_precheck_is_read_only_without_completed_run(self):
        with patch.object(run.ev,'preflight') as pf,patch.object(run,'require_gate') as gate, \
                patch.object(run.original,'call') as worker,patch.object(run.ev,'evaluate') as evaluate:
            run.execute(self.work,config(),{},[],'precheck')
        pf.assert_called_once();gate.assert_not_called();worker.assert_not_called();evaluate.assert_not_called()

    def test_eval_exactly_six_serial_pairs_requires_gate_and_training(self):
        events=[]
        with patch.object(run,'require_gate',side_effect=lambda *a:events.append('gate')), \
                patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('training')), \
                patch.object(run.ev,'evaluate',side_effect=lambda root,child,c,a,w:events.append((child.name,w))):
            run.execute(self.work,config(),{},[],'eval')
        self.assertEqual(events,['gate','training',('baseline','model'),('sra','model'),('residual_top64','model'),
            ('baseline','ema'),('sra','ema'),('residual_top64','ema')])
        for phase in ('eval','collect'):
            with self.assertRaisesRegex(ValueError,'Missing'):run.execute(self.work,config(),{},[],phase)

    def test_gate_revalidated_on_new_receipt_and_signed_reuse(self):
        value={'status':'PASS','fixture':'mock receipt only'}
        with patch.object(run.gate,'gpu_mapping_gate',return_value=value) as calculate, \
                patch.object(run.gate,'validate_gate_receipt',side_effect=lambda v,c:v) as validate:
            self.assertEqual(run.mapping_gate(self.work,config(),{},[]),value)
            self.assertEqual(run.mapping_gate(self.work,config(),{},[]),value)
            self.assertEqual(validate.call_count,3);calculate.assert_called_once()
        with patch.object(run.gate,'validate_gate_receipt',side_effect=ValueError('stale')):
            with self.assertRaisesRegex(ValueError,'stale'):run.require_gate(self.work,config())

    def summary_fixture(self,missing=None):
        c=config();paths={}
        for i,condition in enumerate(run.CONDITIONS):
            child=self.work/condition;folder=child/'train/sra';folder.mkdir(parents=True)
            run.base.atomic_json(child/'PROTOCOL.json',run.condition_config(c,condition))
            run.base.atomic_json(folder/'TRAIN_DONE.json',{'fixture':True})
            (folder/'checkpoint_final.pt').write_bytes(b'preservedweight')
            for w in ('model','ema'):
                if (condition,w)==missing:continue
                evaluation=child/'eval/sra'/w;evaluation.mkdir(parents=True)
                m=evaluation/'metric_fixture.json';run.base.atomic_json(m,metric(9+i-(w=='ema')))
                run.base.atomic_json(evaluation/'DONE.json',{'fixture':True})
                paths[str(evaluation)]=dict(metrics=str(m))
        st=ExitStack();self.addCleanup(st.close)
        st.enter_context(patch.object(run,'ROOT',self.root))
        st.enter_context(patch.object(run,'require_gate'))
        st.enter_context(patch.object(run,'verify_all_training'))
        st.enter_context(patch.object(run,'verified_training',return_value=c['source_receipt']))
        st.enter_context(patch.object(run.ev,'contract',return_value=(None,{})))
        st.enter_context(patch.object(run.ev,'_verified_done',side_effect=lambda p,e:paths[str(p)]))
        return c

    def test_summary_requires_six_results_and_same_lr_baseline_comparisons(self):
        c=self.summary_fixture();summary=run.build_summary(self.work,c,'COMPLETE')
        self.assertEqual(len(summary['metrics']),6)
        self.assertNotIn('factorial_interaction',summary)
        for w in ('model','ema'):
            self.assertEqual(set(summary['deltas'][w]),{'sra_minus_baseline','residual_top64_minus_baseline'})
            self.assertEqual(len(summary['matched_lr_changes'][w]),3)
            self.assertEqual(set(summary['gain_change'][w]),{'sra','residual_top64'})
            for condition in run.CONDITIONS:
                low=reference.LOW_LR_MAP[condition]
                for k in run.METRICS:
                    self.assertEqual(summary['matched_lr_changes'][w][condition+'_minus_low_lr'][k],
                        summary['metrics'][condition+'_'+w][k]-c['reference']['metrics'][low+'_'+w][k])
                    if condition!='baseline':
                        highgain=summary['metrics'][condition+'_'+w][k]-summary['metrics']['baseline_'+w][k]
                        lowgain=c['reference']['metrics'][low+'_'+w][k]-c['reference']['metrics']['baseline_'+w][k]
                        self.assertEqual(summary['deltas'][w][condition+'_minus_baseline'][k],highgain)
                        self.assertEqual(summary['gain_change'][w][condition][k],highgain-lowgain)
        json.dumps(summary,allow_nan=False)

    def test_partial_eval_cannot_substitute_old_baseline_or_invent_missing_metrics(self):
        c=self.summary_fixture(missing=('residual_top64','ema'))
        summary=run.build_summary(self.work,c,'TRAINING_COMPLETE')
        self.assertEqual(len(summary['metrics']),5)
        self.assertNotIn('residual_top64_ema',summary['metrics'])
        self.assertNotIn('residual_top64_minus_baseline',summary['deltas']['ema'])
        self.assertNotIn('residual_top64',summary['gain_change']['ema'])
        with self.assertRaises(ValueError):run.build_summary(self.work,c,'COMPLETE')

    def test_no_same_lr_baseline_means_no_auxiliary_gain_claim(self):
        c=self.summary_fixture(missing=('baseline','model'))
        summary=run.build_summary(self.work,c,'TRAINING_COMPLETE')
        self.assertEqual(summary['deltas']['model'],{})
        self.assertEqual(summary['gain_change']['model'],{})
        self.assertEqual(len(summary['matched_lr_changes']['model']),2)
        with self.assertRaises(ValueError):run.build_summary(self.work,c,'COMPLETE')

    def test_collect_packs_small_evidence_only_and_preserves_all_three_weights(self):
        c=self.summary_fixture();folder=self.root/reference.RUN;folder.mkdir()
        ref=folder/'reference_fixture.json';run.base.atomic_json(ref,{'not_score':True})
        c['reference']['bundles']={'targets':dict(run_relative=reference.RUN,files={'reference_fixture.json':run.base.sha256(ref)})}
        for condition in run.CONDITIONS:
            run.base.atomic_json(self.work/condition/'PROTOCOL.json',run.condition_config(c,condition))
        run.collect(self.work,c,'COMPLETE')
        latest=json.loads((self.root/'results'/(run.PREFIX+'_LATEST.json')).read_bytes())
        self.assertEqual(latest['status'],'COMPLETE')
        with tarfile.open(latest['archive']) as tar:
            self.assertIn('reference/targets/reference_fixture.json',tar.getnames())
            self.assertFalse(any(n.endswith('.pt') for n in tar.getnames()))
        for condition in run.CONDITIONS:
            self.assertTrue((self.work/condition/'train/sra/checkpoint_final.pt').exists())

    def reference_fixture(self):
        folder=self.root/reference.RUN;folder.mkdir()
        c=config();prior=dict(version=1,bundles={},metrics={k:v for k,v in c['reference']['metrics'].items()
            if not k.startswith(('residual_top64_','strong_cosine_'))})
        old=copy.deepcopy(c);old.update(version='sra_cosine_targets_1k_v1',reference=prior)
        old['optimizer']['lr']=2e-5
        run.base.atomic_json(folder/'PROTOCOL.json',old)
        metrics={condition+'_'+w:metric(12) for condition in ('residual_top64','strong_cosine') for w in ('model','ema')}
        run.base.atomic_json(folder/'SUMMARY.json',dict(status='COMPLETE',workflow_signature=run.base.signature(old),metrics=metrics))
        run.base.atomic_json(folder/'MAPPING_GATE.json',{'fixture':'mocked'})
        files={p.relative_to(folder).as_posix():run.base.sha256(p) for p in folder.rglob('*.json')}
        here=self.root/'expected';here.mkdir()
        run.base.atomic_json(here/'REFERENCE_EXPECTED.json',dict(version=1,run_relative=reference.RUN,files=files,prior_bundles={}))
        st=ExitStack();self.addCleanup(st.close)
        st.enter_context(patch.object(reference,'HERE',here))
        st.enter_context(patch.object(reference.previous.reference,'load',return_value=(prior,old)))
        st.enter_context(patch.object(reference.gate,'validate_gate_receipt'))
        st.enter_context(patch.object(reference.previous,'verified_training',return_value=receipt()))
        st.enter_context(patch.object(reference.previous,'child_dir',side_effect=lambda root,c:root/c))
        st.enter_context(patch.object(reference.previous,'condition_config',return_value={}))
        st.enter_context(patch.object(reference.ev,'contract',return_value=(None,{})))
        p=here/'metric.json';run.base.atomic_json(p,metric(12))
        st.enter_context(patch.object(reference.ev,'_verified_done',return_value={'metrics':str(p)}))
        st.enter_context(patch.object(reference,'load_legacy_smooth_l1',return_value=(
            {'residual_top64_sml1_'+w:metric(13) for w in ('model','ema')},
            dict(run_relative='results/legacy_synthetic',files={}))))
        return folder

    def test_reference_reads_original_targets_without_modifying_any_old_json(self):
        folder=self.reference_fixture();before={p:p.read_bytes() for p in folder.rglob('*') if p.is_file()}
        controls,_=reference.load(self.root,receipt(),{'fixture':True})
        self.assertEqual(set(controls['metrics']),{c+'_'+w for c in reference.CONTROLS for w in ('model','ema')})
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        run.base.atomic_json(folder/'SUMMARY.json',{'changed':True})
        with self.assertRaises(ValueError):reference.load(self.root,receipt(),{'fixture':True})

    def test_reference_refuses_wrong_source_or_evaluation_assets(self):
        self.reference_fixture()
        for r,a in ((dict(receipt(),source_sha256='d'*64),{'fixture':True}),(receipt(),{'changed':True})):
            with self.assertRaises(ValueError):reference.load(self.root,r,a)

    def legacy_fixture(self):
        """Synthetic118 JSONs exercise the actual historical-loss selector."""
        folder=self.root/reference.LEGACY_RUN;folder.mkdir()
        cfg=warm_run.compose_config(receipt(),{'fixture':True},{},{})
        cfg['version']='sra_warm50k_1k_v2'
        metrics={'top64_model':metric(13),'top64_ema':metric(12)}
        run.base.atomic_json(folder/'PROTOCOL.json',cfg)
        run.base.atomic_json(folder/'SUMMARY.json',dict(status='COMPLETE',
            workflow_signature=run.base.signature(cfg),metrics=metrics))
        run.base.atomic_json(folder/'MAPPING_GATE.json',{'fixture':'mocked'})
        paths={}
        for weights in ('model','ema'):
            p=folder/'top64/eval/sra'/weights/'metric_fixture.json'
            p.parent.mkdir(parents=True)
            run.base.atomic_json(p,metrics['top64_'+weights]);paths[weights]=p
        for i in range(116):
            p=folder/'top64/fixture'/f'{i:03d}.json';p.parent.mkdir(parents=True,exist_ok=True)
            run.base.atomic_json(p,{'fixture':i})
        files={p.relative_to(folder).as_posix():run.base.sha256(p) for p in (folder/'top64').rglob('*.json')}
        self.assertEqual(len(files),118)
        expected=dict(legacy_run_relative=reference.LEGACY_RUN,legacy_top64_files=files)
        st=ExitStack();self.addCleanup(st.close)
        st.enter_context(patch.object(reference.gate,'validate_gate_receipt'))
        st.enter_context(patch.object(reference.legacy,'verified_training',return_value=receipt()))
        st.enter_context(patch.object(reference.ev,'contract',return_value=(None,{})))
        st.enter_context(patch.object(reference.ev,'_verified_done',
            side_effect=lambda p,e:dict(metrics=str(paths[p.name]))))
        return folder,cfg,expected,metrics

    def test_legacy_control_loads_smooth_l1_metrics_not_cosine_targets(self):
        folder,cfg,expected,metrics=self.legacy_fixture()
        before={p:p.read_bytes() for p in folder.rglob('*') if p.is_file()}
        actual,bundle=reference.load_legacy_smooth_l1(self.root,receipt(),{'fixture':True},expected,cfg)
        self.assertEqual(actual,{'residual_top64_sml1_'+w:metrics['top64_'+w] for w in ('model','ema')})
        self.assertEqual(bundle,dict(run_relative=reference.LEGACY_RUN,files=expected['legacy_top64_files']))
        self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_legacy_control_refuses_a_cosine_protocol_even_with_consistent_signature(self):
        folder,cfg,expected,metrics=self.legacy_fixture()
        wrong=copy.deepcopy(cfg);wrong['alignment']['type']='cos'
        run.base.atomic_json(folder/'PROTOCOL.json',wrong)
        run.base.atomic_json(folder/'SUMMARY.json',dict(status='COMPLETE',
            workflow_signature=run.base.signature(wrong),metrics=metrics))
        with self.assertRaisesRegex(ValueError,'Smooth-L1 protocol'):
            reference.load_legacy_smooth_l1(self.root,receipt(),{'fixture':True},expected,cfg)

    def test_legacy_control_refuses_changed_or_incomplete_json_bindings(self):
        folder,cfg,expected,_=self.legacy_fixture()
        shortened=copy.deepcopy(expected);shortened['legacy_top64_files'].pop(next(iter(shortened['legacy_top64_files'])))
        with self.assertRaisesRegex(ValueError,'118'):
            reference.load_legacy_smooth_l1(self.root,receipt(),{'fixture':True},shortened,cfg)
        run.base.atomic_json(folder/next(iter(expected['legacy_top64_files'])),{'changed':True})
        with self.assertRaisesRegex(ValueError,'Missing/changed'):
            reference.load_legacy_smooth_l1(self.root,receipt(),{'fixture':True},expected,cfg)

    def test_portable_single_gpu_offline_slurm_preserves_recovery(self):
        folder=ROOT/'scripts/places365_official_sit'
        submit=(folder/'submit_sra_backbone_lr_1k.sh').read_bytes()
        slurm=(folder/'slurm_sra_backbone_lr_1k.sh').read_bytes()
        for b in (submit,slurm):
            self.assertTrue(b.startswith(b'#!/bin/bash\n'))
            for forbidden in (b'\r',b'local -n',b'conda activate',b'pip install',b'sha256sum'):
                self.assertNotIn(forbidden,b)
        self.assertIn(b'--dependency="afterok:${first}"',submit)
        self.assertIn(b'Do NOT resubmit both',submit)
        self.assertIn(b'--gres=gpu:a100-sxm4-40gb:1',slurm)
        self.assertIn(b'experiments/sra_backbone_lr_1k/run.py',slurm)


if __name__=='__main__':unittest.main()


