"""One-worker/two-eval orchestration; synthetic scores are not image metrics."""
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

from experiments.sra_cosine_combo_1k import run,reference
from experiments.sra_cosine_ablation_1k import run as previous
from experiments.sra_warm50k_1k import run as warm_run

ROOT=Path(__file__).resolve().parents[1]


def metric(v):
    return dict(fid=v,sfid=v+20,inception_score=40-v,num_samples=10000,
                fixture='SYNTHETIC only, not measured FID')


def receipt():
    return dict(source_relative='results/fixture/checkpoints/0050000.pt',source_sha256='a'*64,
                metadata_relative='results/fixture/metadata.json',metadata_sha256='b'*64,
                cache=dict(path='data/full_fixture',rows=3606920))


def config():
    r=receipt();assets={'fixture':True}
    old=warm_run.compose_config(r,assets,{}, {})
    old['alignment']=dict(type='cos',cosine_dim=1,warmup_updates=200,eval_ema_decay=.99,
        teacher_decays={'lambda02':.99,'headlr1e4':.99},coefficients={'lambda02':.2,'headlr1e4':.5})
    old['head_learning_rates']=dict(lambda02=2e-5,headlr1e4=1e-4)
    controls=dict(bundles={},metrics={c+'_'+w:metric(10+i) for i,c in enumerate(reference.CONTROLS)
                                     for w in ('model','ema')})
    return run.compose_config(r,assets,{}, {'environment_fixture':True},controls,old)


class ComboWorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        temp=tempfile.TemporaryDirectory(prefix='cosine_combo_workflow_',dir=ROOT/'tmp')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve();self.work=self.root/'results'/run.KEY
        self.work.mkdir(parents=True)

    def test_protocol_is_only_new_combo_with_common_source_and_fixed_recipe(self):
        c=config()
        self.assertEqual(c['conditions'],['combo'])
        self.assertEqual((c['origin_step'],c['steps'],c['end_step']),(50000,1000,51000))
        self.assertEqual(c['head_learning_rates'],{'combo':1e-4})
        self.assertEqual(c['alignment']['coefficients'],{'combo':.2})
        self.assertEqual(c['alignment']['teacher_decays'],{'combo':.99})
        self.assertEqual(c['alignment']['eval_ema_decay'],.99)
        self.assertEqual(c['alignment']['warmup_updates'],200)
        self.assertEqual(c['alignment']['cosine_dim'],1)
        self.assertEqual(c['optimizer']['lr'],2e-5)
        self.assertEqual(c['optimizer']['global_batch'],256)
        self.assertEqual(run.core.training_protocol(c,'combo')['auxiliary_max'],.2)
        child=run.condition_config(c,'combo');child['alignment']['coefficients']['combo']=9
        self.assertEqual(c['alignment']['coefficients']['combo'],.2)
        with self.assertRaises(ValueError):run.condition_config(c,'lambda02')

    def test_common_fields_reject_changed_optimizer_cache_or_assets(self):
        old=config()
        for name in ('optimizer','cache','evaluation','source_receipt'):
            changed=copy.deepcopy(old);changed[name]={'changed':True}
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,name):reference.assert_common(changed,old)

    def test_namespace_protects_old_runs_and_escape_paths(self):
        run.validate_run_key(run.KEY);run.validate_run_key(run.KEY+'_retry')
        for bad in ('places365_sra_cosine_ablation_1k_v1',run.KEY+'x',run.KEY+'_',run.KEY+'/bad','../'+run.KEY,'x'*97):
            with self.assertRaises(ValueError):run.validate_run_key(bad)

    def test_new_source_list_seals_combo_tests_without_overwriting_old_dependencies(self):
        path=ROOT/'scripts/build_sra_cosine_combo_1k_upload.py'
        spec=importlib.util.spec_from_file_location('combo_upload_builder_fixture',path)
        builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        expected=set(builder.FILES)|{
            'experiments/sra_cosine_combo_1k/PROJECT_SOURCES.json',
            'experiments/sra_cosine_combo_1k/REFERENCE_EXPECTED.json'}
        self.assertEqual(set(run.NEW_FILES),expected)
        self.assertEqual(len(run.NEW_FILES),len(expected))
        self.assertIn('tests/test_sra_cosine_combo_core.py',expected)
        self.assertIn('tests/test_sra_cosine_combo_workflow.py',expected)
        self.assertNotIn('tests/test_sra_cosine_ablation_core.py',expected)
        self.assertNotIn('tests/test_sra_cosine_ablation_workflow.py',expected)
        self.assertFalse(expected & set(previous.sources()))

    def test_train_gate_one_smoke_decode_then_exactly_one_worker(self):
        events=[];c=config()
        with ExitStack() as st:
            st.enter_context(patch.object(run.ev,'preflight',side_effect=lambda *a,**k:events.append('decode' if k.get('decode') else 'preflight')))
            st.enter_context(patch.object(run,'mapping_gate',side_effect=lambda *a:events.append('mapping')))
            st.enter_context(patch.object(run,'smoke',side_effect=lambda *a:events.append('smoke') or {'initialization':c['source_receipt']}))
            st.enter_context(patch.object(run.original,'call',side_effect=lambda cmd:events.append(('worker',cmd[-1]))))
            st.enter_context(patch.object(run,'require_gate',side_effect=lambda *a:events.append('gate')))
            st.enter_context(patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('verified')))
            evaluate=st.enter_context(patch.object(run.ev,'evaluate'))
            run.execute(self.work,c,{},np.arange(8),'train')
        self.assertEqual(events,['preflight','mapping','smoke','decode',('worker','combo'),'gate','verified'])
        evaluate.assert_not_called()

    def test_precheck_does_not_train_or_require_completed_run(self):
        with patch.object(run.ev,'preflight') as pf,patch.object(run,'require_gate') as gate, \
                patch.object(run.original,'call') as worker,patch.object(run.ev,'evaluate') as evaluate:
            run.execute(self.work,config(),{},[],'precheck')
        pf.assert_called_once();gate.assert_not_called();worker.assert_not_called();evaluate.assert_not_called()

    def test_eval_exactly_two_serial_pairs_requires_gate_and_training(self):
        events=[]
        with patch.object(run,'require_gate',side_effect=lambda *a:events.append('gate')), \
                patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('training')), \
                patch.object(run.ev,'evaluate',side_effect=lambda root,child,c,a,w:events.append((child.name,w))):
            run.execute(self.work,config(),{},[],'eval')
        self.assertEqual(events,['gate','training',('combo','model'),('combo','ema')])
        for phase in ('eval','collect'):
            with self.assertRaisesRegex(ValueError,'Missing'):run.execute(self.work,config(),{},[],phase)

    def test_gate_is_validated_before_save_and_on_signed_reuse(self):
        value={'status':'PASS','fixture':'mock receipt only'}
        with patch.object(run.gate,'gpu_mapping_gate',return_value=value) as calculate, \
                patch.object(run.gate,'validate_gate_receipt',side_effect=lambda v,c:v) as validate:
            self.assertEqual(run.mapping_gate(self.work,config(),{},[]),value)
            self.assertEqual(run.mapping_gate(self.work,config(),{},[]),value)
            self.assertEqual(validate.call_count,3);calculate.assert_called_once()
        with patch.object(run.gate,'validate_gate_receipt',side_effect=ValueError('stale')):
            with self.assertRaisesRegex(ValueError,'stale'):run.require_gate(self.work,config())

    def summary_fixture(self,missing=None):
        c=config();child=self.work/'combo';folder=child/'train/sra';folder.mkdir(parents=True)
        run.base.atomic_json(child/'PROTOCOL.json',run.condition_config(c,'combo'))
        run.base.atomic_json(folder/'TRAIN_DONE.json',{'fixture':True});(folder/'checkpoint_final.pt').write_bytes(b'preservedweight')
        paths={}
        for w in ('model','ema'):
            if w==missing:continue
            evaluation=child/'eval/sra'/w;evaluation.mkdir(parents=True)
            m=evaluation/'metric_fixture.json';run.base.atomic_json(m,metric(9-(w=='ema')))
            run.base.atomic_json(evaluation/'DONE.json',{'fixture':True});paths[str(evaluation)]=dict(metrics=str(m))
        st=ExitStack();self.addCleanup(st.close)
        for owner,name,value in ((run,'ROOT',self.root),(run,'require_gate',None),(run,'verify_all_training',None)):
            st.enter_context(patch.object(owner,name,value) if name=='ROOT' else patch.object(owner,name))
        st.enter_context(patch.object(run,'verified_training',return_value=c['source_receipt']))
        st.enter_context(patch.object(run.ev,'contract',return_value=(None,{})))
        st.enter_context(patch.object(run.ev,'_verified_done',side_effect=lambda p,e:paths[str(p)]))
        return c

    def test_summary_verified_metrics_all_four_controls_and_descriptive_interaction(self):
        c=self.summary_fixture();s=run.build_summary(self.work,c,'COMPLETE')
        self.assertEqual(len(s['metrics']),2)
        for w in ('model','ema'):
            self.assertEqual(len(s['deltas'][w]),4)
            for control in reference.CONTROLS:
                for k in run.METRICS:self.assertEqual(s['deltas'][w]['combo_minus_'+control][k],
                    s['metrics']['combo_'+w][k]-c['reference']['metrics'][control+'_'+w][k])
            for k in run.METRICS:self.assertEqual(s['factorial_interaction'][w][k],s['metrics']['combo_'+w][k]
                -c['reference']['metrics']['lambda02_'+w][k]-c['reference']['metrics']['headlr1e4_'+w][k]
                +c['reference']['metrics']['cos_ema099_'+w][k])
        json.dumps(s,allow_nan=False)

    def test_partial_eval_does_not_invent_ema_or_interaction(self):
        c=self.summary_fixture(missing='ema');s=run.build_summary(self.work,c,'TRAINING_COMPLETE')
        self.assertNotIn('combo_ema',s['metrics']);self.assertNotIn('ema',s['factorial_interaction'])
        with self.assertRaisesRegex(ValueError,'Two verified'):run.build_summary(self.work,c,'COMPLETE')

    def test_collector_preserves_weights_and_packs_original_small_reference(self):
        c=self.summary_fixture();folder=self.root/reference.RUN;folder.mkdir()
        ref=folder/'reference_fixture.json';run.base.atomic_json(ref,{'not_score':True})
        c['reference']['bundles']={'ablation':dict(run_relative=reference.RUN,files={'reference_fixture.json':run.base.sha256(ref)})}
        run.base.atomic_json(self.work/'combo/PROTOCOL.json',run.condition_config(c,'combo'))
        run.collect(self.work,c,'COMPLETE')
        latest=json.loads((self.root/'results'/(run.PREFIX+'_LATEST.json')).read_bytes())
        self.assertEqual(latest['status'],'COMPLETE')
        with tarfile.open(latest['archive']) as tar:
            self.assertIn('reference/ablation/reference_fixture.json',tar.getnames())
            self.assertFalse(any(n.endswith('.pt') for n in tar.getnames()))
        self.assertTrue((self.work/'combo/train/sra/checkpoint_final.pt').exists())

    def reference_fixture(self):
        folder=self.root/reference.RUN;folder.mkdir()
        c=config();prior=dict(version=1,bundles={},metrics={k:v for k,v in c['reference']['metrics'].items()
            if k.startswith(('baseline_','cos_ema099_'))})
        old=copy.deepcopy(c);old.update(version='sra_cosine_ablation_1k_v1',reference=prior)
        run.base.atomic_json(folder/'PROTOCOL.json',old)
        metrics={condition+'_'+w:metric(12) for condition in ('lambda02','headlr1e4') for w in ('model','ema')}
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
        return folder

    def test_reference_binds_original_json_and_reads_all_completed_control_metrics(self):
        folder=self.reference_fixture();before={p:p.read_bytes() for p in folder.rglob('*') if p.is_file()}
        controls,_=reference.load(self.root,receipt(),{'fixture':True})
        self.assertEqual(set(controls['metrics']),{c+'_'+w for c in reference.CONTROLS for w in ('model','ema')})
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        run.base.atomic_json(folder/'SUMMARY.json',{'changed':True})
        with self.assertRaisesRegex(ValueError,'changed A/B reference'):reference.load(self.root,receipt(),{'fixture':True})

    def test_reference_rejects_source_or_asset_mismatch(self):
        self.reference_fixture()
        for r,a in ((dict(receipt(),source_sha256='d'*64),{'fixture':True}),(receipt(),{'changed':True})):
            with self.assertRaisesRegex(ValueError,'protocol/source/evaluation/reference differs'):reference.load(self.root,r,a)

    def test_shell_single_gpu_afterok_offline_preserves_recovery(self):
        folder=ROOT/'scripts/places365_official_sit'
        submit=(folder/'submit_sra_cosine_combo_1k.sh').read_bytes();slurm=(folder/'slurm_sra_cosine_combo_1k.sh').read_bytes()
        for b in (submit,slurm):
            self.assertTrue(b.startswith(b'#!/bin/bash\n'))
            for forbidden in (b'\r',b'local -n',b'conda activate',b'pip install',b'sha256sum'):self.assertNotIn(forbidden,b)
        self.assertIn(b'--dependency="afterok:${first}"',submit);self.assertIn(b'Do NOT resubmit both',submit)
        self.assertIn(b'--gres=gpu:a100-sxm4-40gb:1',slurm)
        self.assertIn(b'experiments/sra_cosine_combo_1k/run.py',slurm)


if __name__=='__main__':unittest.main()
