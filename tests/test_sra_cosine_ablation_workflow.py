"""CPU orchestration/evidence checks; synthetic metric fixtures are not FID runs."""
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

from experiments.sra_cosine_ablation_1k import run, reference
from experiments.sra_cosine_teacher_1k import run as previous
from experiments.sra_warm50k_1k import run as old_run

ROOT = Path(__file__).resolve().parents[1]


def metric(value):
    return dict(fid=value, sfid=value+20, inception_score=40-value,
        num_samples=10000, fixture='SYNTHETIC orchestration only; not image evaluation')


def fixture_receipt():
    return dict(source_relative='results/source_fixture/checkpoints/0050000.pt',
        source_sha256='a'*64, metadata_relative='results/source_fixture/run_metadata.json',
        metadata_sha256='b'*64, cache=dict(path='data/full_fixture',rows=3606920))


def config():
    receipt, assets = fixture_receipt(), {'fixture_inputs':True}
    warm_cfg = old_run.compose_config(receipt, assets, {}, {'old_environment_fixture':True})
    warm = dict(run_relative='results/places365_sra_warm50k_1k_v2', files={},
        metrics={c+'_'+w:metric(10+(c=='sra')) for c in ('baseline','sra') for w in ('model','ema')})
    old = previous.compose_config(receipt,assets,{}, {},warm,warm_cfg)
    controls = dict(bundles=dict(warm=dict(run_relative=warm['run_relative'],files={}),
        cosine=dict(run_relative=reference.RUN,files={})),
        metrics=dict(warm['metrics'], **{'cos_ema099_'+w:metric(12) for w in ('model','ema')}))
    return run.compose_config(receipt,assets,{}, {'new_environment_fixture':True},controls,old)


class CosineAblationWorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='cosine_ablation_workflow_',dir=ROOT/'tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.work = self.root/'results'/run.KEY
        self.work.mkdir(parents=True)

    def test_compose_preserves_all_common_fields_and_changes_only_intended_recipe(self):
        cfg = config()
        self.assertEqual(cfg['conditions'],list(run.CONDITIONS))
        self.assertEqual((cfg['origin_step'],cfg['steps'],cfg['end_step']),(50000,1000,51000))
        self.assertEqual(cfg['optimizer']['lr'],2e-5)
        self.assertEqual(cfg['optimizer']['global_batch'],256)
        self.assertEqual(cfg['alignment']['coefficients'],dict(lambda02=.2,headlr1e4=.5))
        self.assertEqual(cfg['alignment']['cosine_dim'],1)
        self.assertEqual(cfg['alignment']['teacher_decays'],dict(lambda02=.99,headlr1e4=.99))
        self.assertEqual(cfg['alignment']['eval_ema_decay'],.99)
        self.assertEqual(cfg['alignment']['warmup_updates'],200)
        self.assertNotIn('target',cfg)
        self.assertIn('changes only',cfg['interpretation'])
        self.assertEqual(cfg['head_learning_rates'],dict(lambda02=2e-5,headlr1e4=1e-4))
        for condition in run.CONDITIONS:
            self.assertEqual(run.core.training_protocol(cfg,condition)['auxiliary_max'],run.core.MAX_ALIGNMENTS[condition])
        child = run.condition_config(cfg,run.CONDITIONS[0])
        child['alignment']['coefficients']['lambda02'] = 9
        self.assertEqual(cfg['alignment']['coefficients']['lambda02'],.2)
        with self.assertRaises(ValueError):
            run.condition_config(cfg,'baseline')

    def test_common_field_comparison_rejects_optimizer_cache_or_evaluation_change(self):
        receipt = fixture_receipt()
        old = old_run.compose_config(receipt,{}, {}, {})
        cfg = run.compose_config(receipt,{}, {}, {}, {},old)
        for name in ('optimizer','cache','evaluation','source_receipt'):
            revised = copy.deepcopy(cfg)
            revised[name] = {'changed_fixture':True}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,name):
                reference.assert_common(revised,old)

    def test_namespace_rejects_old_paths_and_escapes(self):
        for key in (run.KEY,run.KEY+'_retry1',run.KEY+'_a-b_2'):
            run.validate_run_key(key)
        for key in ('places365_sra_warm50k_1k_v2','../'+run.KEY,run.KEY+'_',
                    run.KEY+'_x/y',run.KEY+'_x\\y',run.KEY+'_x:y',run.KEY+'x','x'*97,''):
            with self.subTest(key=key),self.assertRaises(ValueError):
                run.validate_run_key(key)

    def test_train_gate_and_smokes_precede_two_serial_workers(self):
        events, cfg = [],config()
        with ExitStack() as stack:
            stack.enter_context(patch.object(run.ev,'preflight',side_effect=lambda *a,**k:events.append('decode' if k.get('decode') else 'preflight')))
            stack.enter_context(patch.object(run,'mapping_gate',side_effect=lambda *a:events.append('mapping')))
            stack.enter_context(patch.object(run,'smoke',side_effect=lambda child,c,a,r,condition:events.append('smoke_'+condition) or {'initialization':cfg['source_receipt']}))
            stack.enter_context(patch.object(run.original,'call',side_effect=lambda command:events.append(('worker',str(command[1]),command[-1]))))
            stack.enter_context(patch.object(run,'require_gate',side_effect=lambda *a:events.append('validated_gate')))
            stack.enter_context(patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('verified')))
            evaluate=stack.enter_context(patch.object(run.ev,'evaluate'))
            run.execute(self.work,cfg,{},np.arange(8),'train')
        self.assertEqual(events,['preflight','mapping','smoke_lambda02','smoke_headlr1e4','decode']+
            [('worker',str(run.HERE/'run.py'),c) for c in run.CONDITIONS]+['validated_gate','verified'])
        evaluate.assert_not_called()

    def test_precheck_does_not_train_or_require_a_completed_run(self):
        with patch.object(run.ev,'preflight') as preflight,patch.object(run,'require_gate') as gate, \
             patch.object(run.original,'call') as worker,patch.object(run.ev,'evaluate') as evaluate:
            run.execute(self.work,config(),{},np.arange(8),'precheck')
        preflight.assert_called_once()
        gate.assert_not_called();worker.assert_not_called();evaluate.assert_not_called()

    def test_eval_order_requires_gate_and_training_then_four_serial_pairs(self):
        events=[]
        with patch.object(run,'require_gate',side_effect=lambda *a:events.append('gate')), \
             patch.object(run,'verify_all_training',side_effect=lambda *a:events.append('training')), \
             patch.object(run.ev,'evaluate',side_effect=lambda root,child,cfg,a,w:events.append((child.name,w,a))), \
             patch.object(run,'smoke') as smoke,patch.object(run.original,'call') as worker:
            run.execute(self.work,config(),{},np.arange(8),'eval')
        self.assertEqual(events,['gate','training']+[(c,w,'sra') for w in ('model','ema') for c in run.CONDITIONS])
        smoke.assert_not_called();worker.assert_not_called()

    def test_eval_collect_cannot_recompute_or_bypass_missing_gate(self):
        for phase in ('eval','collect'):
            with self.subTest(phase=phase),patch.object(run.gate,'gpu_mapping_gate') as gate, \
                 patch.object(run.ev,'evaluate') as evaluate:
                with self.assertRaisesRegex(ValueError,'Missing'):
                    run.execute(self.work,config(),{},np.arange(8),phase)
                gate.assert_not_called();evaluate.assert_not_called()

    def test_gate_is_validated_before_writing_and_on_cached_reuse(self):
        receipt=dict(status='PASS',fixture='gate validation boundary, not measured parity')
        with patch.object(run.gate,'gpu_mapping_gate',return_value=receipt) as calculate, \
             patch.object(run.gate,'validate_gate_receipt',side_effect=lambda value,cfg:value) as validate:
            self.assertEqual(run.mapping_gate(self.work,config(),{},[]),receipt)
            self.assertEqual(run.mapping_gate(self.work,config(),{},[]),receipt)
            calculate.assert_called_once();self.assertEqual(validate.call_count,3)
        with patch.object(run.gate,'validate_gate_receipt',side_effect=ValueError('stale')):
            with self.assertRaisesRegex(ValueError,'stale'):
                run.require_gate(self.work,config())

    def summary_fixture(self, missing=None):
        cfg, receipts = config(),{}
        for i,condition in enumerate(run.CONDITIONS):
            child = self.work/condition
            folder = child/'train/sra'
            folder.mkdir(parents=True)
            run.base.atomic_json(child/'PROTOCOL.json',run.condition_config(cfg,condition))
            run.base.atomic_json(folder/'TRAIN_DONE.json',{'fixture':True})
            (folder/'checkpoint_final.pt').write_bytes(b'kept weight fixture')
            for weights in ('model','ema'):
                if (condition,weights) == missing:
                    continue
                evaluation = child/'eval/sra'/weights
                evaluation.mkdir(parents=True)
                metrics = evaluation/'metrics_fixture.json'
                run.base.atomic_json(metrics,metric(12+i-(weights=='ema')))
                run.base.atomic_json(evaluation/'DONE.json',{'fixture':True})
                receipts[str(evaluation)] = dict(metrics=str(metrics))
        stack=ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(run,'ROOT',self.root))
        stack.enter_context(patch.object(run,'require_gate'))
        stack.enter_context(patch.object(run,'verified_training',return_value=cfg['source_receipt']))
        stack.enter_context(patch.object(run,'verify_all_training'))
        stack.enter_context(patch.object(run.ev,'contract',return_value=(None,{})))
        stack.enter_context(patch.object(run.ev,'_verified_done',side_effect=lambda path,expected:receipts[str(path)]))
        return cfg

    def test_summary_computes_all_deltas_from_verified_original_metrics(self):
        cfg=self.summary_fixture()
        summary=run.build_summary(self.work,cfg,'COMPLETE')
        self.assertEqual(len(summary['metrics']),4)
        self.assertEqual(summary['reference']['metrics'],cfg['reference']['metrics'])
        for weights in ('model','ema'):
            self.assertEqual(len(summary['deltas'][weights]),6)
            for condition in run.CONDITIONS:
                for control in reference.CONTROLS:
                    expected={k:summary['metrics'][condition+'_'+weights][k]-cfg['reference']['metrics'][control+'_'+weights][k] for k in run.METRICS}
                    self.assertEqual(summary['deltas'][weights][condition+'_minus_'+control],expected)
        json.dumps(summary,allow_nan=False)

    def test_partial_evaluation_does_not_invent_ema_or_claim_complete(self):
        cfg=self.summary_fixture(missing=('headlr1e4','ema'))
        summary=run.build_summary(self.work,cfg,'TRAINING_COMPLETE')
        self.assertNotIn('headlr1e4_ema',summary['metrics'])
        self.assertNotIn('headlr1e4_minus_cos_ema099',summary['deltas']['ema'])
        with self.assertRaisesRegex(ValueError,'Four verified'):
            run.build_summary(self.work,cfg,'COMPLETE')

    def test_evidence_collect_omits_weights_but_retains_them_and_packs_original_reference(self):
        cfg=self.summary_fixture()
        reference_root=self.root/reference.RUN
        reference_root.mkdir()
        run.base.atomic_json(reference_root/'REFERENCE_FIXTURE.json',{'not_a_score':True})
        cfg['reference']['bundles']={'cosine':dict(run_relative=reference.RUN, files={'REFERENCE_FIXTURE.json':run.base.sha256(reference_root/'REFERENCE_FIXTURE.json')})}
        # Child identities must follow the amended master receipt.
        for condition in run.CONDITIONS:
            run.base.atomic_json(self.work/condition/'PROTOCOL.json',run.condition_config(cfg,condition))
        run.collect(self.work,cfg,'COMPLETE')
        latest=json.loads((self.root/'results'/(run.PREFIX+'_LATEST.json')).read_bytes())
        self.assertEqual(latest['status'],'COMPLETE')
        with tarfile.open(latest['archive']) as archive:
            names=archive.getnames()
            self.assertIn('reference/cosine/REFERENCE_FIXTURE.json',names)
            self.assertIn('run/SUMMARY.json',names)
            self.assertTrue(all(not n.endswith('.pt') for n in names))
        self.assertTrue((self.work/'headlr1e4/train/sra/checkpoint_final.pt').is_file())

    def test_shell_is_offline_portable_single_gpu_and_afterok(self):
        folder=ROOT/'scripts/places365_official_sit'
        submit=(folder/'submit_sra_cosine_ablation_1k.sh').read_bytes()
        slurm=(folder/'slurm_sra_cosine_ablation_1k.sh').read_bytes()
        for data in (submit,slurm):
            self.assertTrue(data.startswith(b'#!/bin/bash\n'))
            for forbidden in (b'\r',b'local -n',b'conda activate',b'pip install',b'sha256sum'):
                self.assertNotIn(forbidden,data)
            self.assertIn(b'set -euo pipefail',data)
        self.assertIn(b'--dependency="afterok:${first}"',submit)
        self.assertIn(b'Do NOT resubmit both',submit)
        self.assertIn(b'#SBATCH --gres=gpu:a100-sxm4-40gb:1',slurm)
        self.assertIn(b'#SBATCH --time=24:00:00',slurm)
        self.assertIn(b'experiments/sra_cosine_ablation_1k/run.py',slurm)

    def reference_fixture(self):
        folder=self.root/reference.RUN
        folder.mkdir()
        receipt=fixture_receipt()
        warm_cfg=old_run.compose_config(receipt,{}, {}, {})
        warm=dict(version=1,run_relative='results/places365_sra_warm50k_1k_v2',files={},
            metrics={c+'_'+w:metric(10) for c in ('baseline','sra') for w in ('model','ema')})
        cfg=previous.compose_config(receipt,{}, {}, {},warm,warm_cfg)
        run.base.atomic_json(folder/'PROTOCOL.json',cfg)
        run.base.atomic_json(folder/'SUMMARY.json',dict(status='COMPLETE',workflow_signature=run.base.signature(cfg),
            metrics={'cos_ema099_'+w:metric(10) for w in ('model','ema')}))
        run.base.atomic_json(folder/'MAPPING_GATE.json',dict(fixture='gate validation mocked'))
        files={p.relative_to(folder).as_posix():run.base.sha256(p) for p in folder.rglob('*.json')}
        here=self.root/'expected_fixture';here.mkdir()
        run.base.atomic_json(here/'REFERENCE_EXPECTED.json',dict(version=1,run_relative=reference.RUN,files=files,warm_files={}))
        stack=ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(reference,'HERE',here))
        stack.enter_context(patch.object(reference.gate,'validate_gate_receipt'))
        stack.enter_context(patch.object(reference.previous.reference,'load',return_value=(warm,warm_cfg)))
        stack.enter_context(patch.object(reference.previous,'verified_training',return_value=receipt))
        stack.enter_context(patch.object(reference.ev,'contract',return_value=(None,{})))
        def verified(path,expected):
            metric_path=here/'metrics.json'
            run.base.atomic_json(metric_path,metric(10))
            return dict(metrics=str(metric_path))
        stack.enter_context(patch.object(reference.ev,'_verified_done',side_effect=verified))
        return folder,receipt

    def test_reference_load_binds_original_json_bytes_and_is_read_only(self):
        folder,receipt=self.reference_fixture()
        before={p:p.read_bytes() for p in folder.rglob('*') if p.is_file()}
        value,cfg=reference.load(self.root,receipt,{})
        self.assertEqual(set(value['metrics']),{'baseline_model','baseline_ema','sra_model','sra_ema','cos_ema099_model','cos_ema099_ema'})
        self.assertEqual(value['cosine_workflow_signature'],run.base.signature(cfg))
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        run.base.atomic_json(folder/'SUMMARY.json',{'changed':True})
        with self.assertRaisesRegex(ValueError,'changed cosine-control'):
            reference.load(self.root,receipt,{})

    def test_reference_rejects_source_or_evaluation_mismatch(self):
        _,receipt=self.reference_fixture()
        for changed,assets in ((dict(receipt,source_sha256='d'*64),{}),(receipt,{'changed_asset':True})):
            with self.assertRaisesRegex(ValueError,'protocol/source/evaluation/reference differs'):
                reference.load(self.root,changed,assets)


if __name__ == '__main__':
    unittest.main()
