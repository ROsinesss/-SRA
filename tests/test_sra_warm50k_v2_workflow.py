"""CPU checks of the additive v2 recovery; no generated-image metrics or GPU training."""
from contextlib import ExitStack
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.sra_warm50k_1k import run as oldrun
from experiments.sra_warm50k_1k import source50k
from experiments.sra_warm50k_1k_v2 import run


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_NAMES = ('HERE','KEY','PREFIX','sources','compose_config','mapping_gate','execute')


def fixture_receipt():
    return dict(source_relative='results/old50k_fixture/checkpoints/0050000.pt',
        source_sha256='a'*64, metadata_relative='results/old50k_fixture/run_metadata.json',
        metadata_sha256='b'*64, initialization='SYNTHETIC workflow identity only',
        cache=dict(path='data/full_fixture',rows=3606920))


def config():
    with patch.object(run,'recovery_receipt',return_value={'fixture':'validated reference boundary only'}):
        return run.compose_config(fixture_receipt(),{'fixture_inputs':True},
            {'fixture.py':'c'*64},{'fixture_environment':True})


class Warm50KV2WorkflowTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(prefix='warm50k_v2_workflow_',dir=ROOT/'tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
        self.work=self.root/'results'/run.KEY
        self.work.mkdir(parents=True)

    def snapshot(self):
        return {name:getattr(oldrun,name) for name in RUNTIME_NAMES}

    def assert_restored(self,before):
        for name,value in before.items():
            self.assertIs(getattr(oldrun,name),value,name)

    def test_import_and_reload_do_not_patch_immutable_modules(self):
        self.assertEqual(oldrun.KEY,'places365_sra_warm50k_1k_v1')
        self.assertEqual(oldrun.HERE.name,'sra_warm50k_1k')
        self.assertEqual(oldrun.compose_config.__module__,oldrun.__name__)
        before=self.snapshot()
        factory=source50k.legacy_model
        mapping=source50k.gpu_mapping_gate
        importlib.reload(run)
        self.assert_restored(before)
        self.assertIs(source50k.legacy_model,factory)
        self.assertIs(source50k.gpu_mapping_gate,mapping)

    def test_runtime_installs_v2_entrypoints_and_restores_after_success(self):
        before=self.snapshot()
        factory=source50k.legacy_model
        initialize=source50k.initialize
        with run.compatibility_runtime():
            self.assertEqual(oldrun.HERE,run.HERE)
            self.assertEqual(oldrun.KEY,run.KEY)
            self.assertEqual(oldrun.PREFIX,run.PREFIX)
            self.assertIs(oldrun.sources,run.sources)
            self.assertIs(oldrun.compose_config,run.compose_config)
            self.assertIs(oldrun.mapping_gate,run.mapping_gate)
            self.assertIs(oldrun.execute,run.execute)
            # The legacy factory must not remain patched during production.
            self.assertIs(source50k.legacy_model,factory)
            self.assertIs(source50k.initialize,initialize)
        self.assert_restored(before)
        self.assertIs(source50k.legacy_model,factory)

    def test_runtime_restores_after_exception(self):
        before=self.snapshot()
        factory=source50k.legacy_model
        with self.assertRaisesRegex(RuntimeError,'intentional runtime exit'):
            with run.compatibility_runtime():
                self.assertEqual(oldrun.KEY,run.KEY)
                raise RuntimeError('intentional runtime exit')
        self.assert_restored(before)
        self.assertIs(source50k.legacy_model,factory)

    def test_configuration_changes_only_version_sources_and_recovery_metadata(self):
        receipt=fixture_receipt()
        assets={'fixture_inputs':True}
        environment={'fixture_environment':True}
        sources={'fixture.py':'c'*64}
        inputs=copy.deepcopy((receipt,assets,sources,environment))
        reference=oldrun.compose_config(receipt,assets,sources,environment)
        with patch.object(run,'recovery_receipt',return_value={'fixture':'verified recovery'}):
            revised=run.compose_config(receipt,assets,sources,environment)
        self.assertEqual(revised['version'],'sra_warm50k_1k_v2')
        self.assertEqual(revised['mapping_compatibility'],run.gate.COMPATIBILITY)
        self.assertEqual(revised['recovery_reference'],{'fixture':'verified recovery'})
        allowed={'version','mapping_compatibility','recovery_reference','sources'}
        self.assertEqual({k:v for k,v in revised.items() if k not in allowed},
                         {k:v for k,v in reference.items() if k not in allowed})
        self.assertEqual((receipt,assets,sources,environment),inputs)
        self.assertEqual(revised['sources'],sources)
        self.assertEqual(revised['alignment']['ema_decay'],.99)
        self.assertEqual(revised['alignment']['warmup_updates'],200)
        self.assertEqual(revised['optimizer']['lr'],2e-5)
        self.assertEqual((revised['origin_step'],revised['end_step']),(50000,51000))

    def test_run_key_namespace_cannot_reuse_old_failed_or_diagnostic_directories(self):
        allowed=(run.KEY,run.KEY+'_retry1',run.KEY+'_a-b_2',
                 run.KEY+'_'+'a'*(96-len(run.KEY)-1))
        for key in allowed:
            with self.subTest(key=key):
                run.validate_run_key(key)
        denied=('places365_sra_warm50k_1k_v1',
                'places365_sra_warm50k_mapping_diagnostic_v1',
                'places365_sitB2_ft_from_disploss_10ep_cached_hflip',
                '../'+run.KEY,run.KEY+'_../x',run.KEY+'_x/y',run.KEY+'_x\\y',
                run.KEY+'_x:y',run.KEY+'_',run.KEY+'nosuffixseparator',
                run.KEY+'_'+'a'*(97-len(run.KEY)-1),'')
        for key in denied:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    run.validate_run_key(key)

    def test_main_passes_v2_arguments_and_restores_argv_and_module_globals(self):
        before=self.snapshot()
        argv=sys.argv
        arguments=['--phase','precheck','--run-key',run.KEY+'_retry1']
        def fake_main():
            self.assertEqual(sys.argv[1:],arguments)
            self.assertEqual(oldrun.HERE,run.HERE)
            self.assertEqual(oldrun.KEY,run.KEY)
            return 17
        with patch.object(oldrun,'main',side_effect=fake_main):
            self.assertEqual(run.main(arguments),17)
        self.assertIs(sys.argv,argv)
        self.assert_restored(before)

    def test_main_rejects_old_key_before_calling_old_entrypoint(self):
        before=self.snapshot()
        with patch.object(oldrun,'main') as entry:
            with self.assertRaises(ValueError):
                run.main(['--phase','train','--run-key','places365_sra_warm50k_1k_v1'])
            entry.assert_not_called()
        self.assert_restored(before)

    def test_main_exception_also_restores_argv_and_old_module_globals(self):
        before=self.snapshot()
        argv=sys.argv
        with patch.object(oldrun,'main',side_effect=RuntimeError('entry failed')):
            with self.assertRaisesRegex(RuntimeError,'entry failed'):
                run.main(['--phase','smoke','--run-key',run.KEY])
        self.assertIs(sys.argv,argv)
        self.assert_restored(before)

    def test_real_old_execute_preserves_gate_smoke_and_three_worker_order(self):
        events=[]
        cfg=config()
        def worker(command):
            self.assertEqual(Path(command[1]),run.HERE/'run.py')
            self.assertIn('train-worker',command)
            self.assertIn(run.KEY,command)
            events.append('train_'+command[-1])
        with run.compatibility_runtime(),ExitStack() as stack:
            stack.enter_context(patch.object(oldrun.ev,'preflight',side_effect=lambda *a,**k:
                events.append('decode' if k.get('decode') else 'preflight')))
            stack.enter_context(patch.object(oldrun,'mapping_gate',side_effect=lambda *a:events.append('mapping')))
            stack.enter_context(patch.object(oldrun,'smoke',side_effect=lambda child,c,a,r,condition:
                events.append('smoke_'+condition) or {'initialization':{'same':True}}))
            stack.enter_context(patch.object(oldrun.original,'call',side_effect=worker))
            stack.enter_context(patch.object(oldrun,'verify_all_training',side_effect=lambda *a:events.append('verified')))
            evaluation=stack.enter_context(patch.object(oldrun.ev,'evaluate'))
            run.execute(self.work,cfg,{},np.arange(8),'train')
        self.assertEqual(events,['preflight','mapping','smoke_baseline','smoke_sra','smoke_top64',
            'decode','train_baseline','train_sra','train_top64','verified'])
        evaluation.assert_not_called()

    def test_eval_retains_six_serial_raw_ema_evaluations_after_existing_gate(self):
        events=[]
        cfg=config()
        # This fixture exercises cache/validator orchestration, not numerical parity.
        cached=dict(status='PASS',signature=oldrun.base.signature(cfg),fixture='new marker checked separately')
        (self.work/'MAPPING_GATE.json').write_text(json.dumps(cached))
        with run.compatibility_runtime(),ExitStack() as stack:
            stack.enter_context(patch.object(run.gate,'validate_gate_receipt',side_effect=lambda *a,**k:events.append('gate_validated')))
            stack.enter_context(patch.object(run.gate,'gpu_mapping_gate',side_effect=AssertionError('evaluation must not recompute a missing gate')))
            stack.enter_context(patch.object(oldrun,'verify_all_training',side_effect=lambda *a:events.append('verified')))
            stack.enter_context(patch.object(oldrun.ev,'evaluate',side_effect=lambda root,child,c,a,w:events.append((child.name,w,a))))
            smoke=stack.enter_context(patch.object(oldrun,'smoke'))
            worker=stack.enter_context(patch.object(oldrun.original,'call'))
            run.execute(self.work,cfg,{},np.arange(8),'eval')
        self.assertEqual(events,['gate_validated','verified']+
            [(c,w,'sra') for w in ('model','ema') for c in oldrun.CONDITIONS])
        smoke.assert_not_called()
        worker.assert_not_called()

    def test_eval_and_collect_require_existing_gate_without_recomputing(self):
        cfg=config()
        for phase in ('eval','collect'):
            with self.subTest(phase=phase),run.compatibility_runtime(), \
                 patch.object(run.gate,'gpu_mapping_gate') as recompute, \
                 patch.object(oldrun.ev,'evaluate') as evaluate:
                with self.assertRaises((ValueError,FileNotFoundError)):
                    run.execute(self.work,cfg,{},np.arange(8),phase)
                recompute.assert_not_called()
                evaluate.assert_not_called()

    def test_mapping_receipt_is_validated_before_write_and_cached_reuse(self):
        cfg=config()
        receipt=dict(status='PASS',signature=oldrun.base.signature(cfg),fixture='validator boundary')
        with patch.object(run.gate,'gpu_mapping_gate',return_value=receipt) as calculate, \
             patch.object(run.gate,'validate_gate_receipt') as validate:
            self.assertEqual(run.mapping_gate(self.work,cfg,{},[]),receipt)
            self.assertEqual(json.loads((self.work/'MAPPING_GATE.json').read_text()),receipt)
            self.assertEqual(run.mapping_gate(self.work,cfg,{},[]),receipt)
            calculate.assert_called_once()
            self.assertEqual(validate.call_count,3)

    def test_legacy_or_wrong_cached_gate_is_rejected_without_recompute(self):
        cfg=config()
        legacy=dict(status='PASS',signature=oldrun.base.signature(cfg))
        path=self.work/'MAPPING_GATE.json'
        path.write_text(json.dumps(legacy))
        with patch.object(run.gate,'gpu_mapping_gate') as calculate, \
             patch.object(run.gate,'validate_gate_receipt',side_effect=ValueError('missing v2 compatibility marker')):
            with self.assertRaisesRegex(ValueError,'compatibility marker'):
                run.mapping_gate(self.work,cfg,{},[])
            calculate.assert_not_called()
        self.assertEqual(json.loads(path.read_text()),legacy)

    def recovery_fixture(self):
        """Signed small receipts only; never pretend these are measured weights."""
        receipt=fixture_receipt()
        source=self.root/'original_fixture.py'
        source.write_text('# SYNTHETIC recovery fixture; never executed\n')
        sources={'original_fixture.py':oldrun.base.sha256(source)}
        failed=self.root/'results'/run.FAILED_KEY
        diagnostic=self.root/'results'/run.DIAGNOSTIC_KEY
        failed.mkdir();diagnostic.mkdir()
        fp=dict(version='sra_warm50k_1k_v1',source_receipt=receipt,sources=sources)
        fs=dict(status='FAILED_RETAINED',source_receipt=receipt,
            workflow_signature=oldrun.base.signature(fp))
        oldrun.base.atomic_json(failed/'PROTOCOL.json',fp)
        oldrun.base.atomic_json(failed/'SUMMARY.json',fs)
        dp=dict(version='sra_warm50k_mapping_diagnostic_v1',source_receipt=receipt,
            sources=sources,failed_workflow=oldrun.base.signature(fp),
            failed_protocol_sha256=oldrun.base.sha256(failed/'PROTOCOL.json'),
            failed_summary_sha256=oldrun.base.sha256(failed/'SUMMARY.json'))
        names=['patch_output','time_output','class_embedding','preblock_x','condition']
        names += ['h'+str(i) for i in range(12)]+['velocity4']
        controls={str(t):dict(status='MATCH',bit_identical=True,
            rows=[dict(name=n,status='MATCH',bit_identical=True,max_abs=0.) for n in names])
            for t in (.1,.5,.9)}
        ds=dict(status='DIAGNOSTIC_COMPLETE',decision='FREQUENCY_PATH_ISOLATED_IN_TESTED_FIXTURES',
            training_authorized=False,forward_state_unchanged=True,
            source_receipt=receipt,workflow_signature=oldrun.base.signature(dp),
            exact_mapped_state=dict(status='MATCH',checks=132,failed=0,
                rows={str(i):{'status':'MATCH'} for i in range(132)}),
            common_gradient_adam=dict(status='MATCH',checks=657,failed=0,
                rows={str(i):{'status':'MATCH'} for i in range(657)}),
            frequency_matched=controls)
        oldrun.base.atomic_json(diagnostic/'PROTOCOL.json',dp)
        oldrun.base.atomic_json(diagnostic/'SUMMARY.json',ds)
        return receipt,failed,diagnostic,source

    def test_recovery_receipt_binds_signed_failure_and_complete_isolation(self):
        receipt,failed,diagnostic,source=self.recovery_fixture()
        before={p:p.read_bytes() for folder in (failed,diagnostic) for p in folder.iterdir()}
        with patch.object(run,'ROOT',self.root):
            value=run.recovery_receipt(receipt)
            self.assertEqual(value['failed_run'],'results/'+run.FAILED_KEY)
            self.assertEqual(value['diagnostic_run'],'results/'+run.DIAGNOSTIC_KEY)
            self.assertEqual(value['diagnostic_summary_sha256'],oldrun.base.sha256(diagnostic/'SUMMARY.json'))
            self.assertIn('new strict mapping gate',value['policy'])
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        self.assertTrue(source.is_file())

    def test_portable_v2_shell_entrypoints_keep_single_gpu_and_afterok(self):
        folder=Path(__file__).resolve().parents[1]/'scripts/places365_official_sit'
        submit=(folder/'submit_sra_warm50k_1k_v2.sh').read_bytes()
        slurm=(folder/'slurm_sra_warm50k_1k_v2.sh').read_bytes()
        for data in (submit,slurm):
            self.assertTrue(data.startswith(b'#!/bin/bash\n'))
            for forbidden in (b'\r',b'local -n',b'conda activate',b'pip install',b'sha256sum'):
                self.assertNotIn(forbidden,data)
            self.assertIn(b'set -euo pipefail',data)
        self.assertIn(b'--dependency="afterok:${first}"',submit)
        self.assertIn(b'PHASE=train',submit)
        self.assertIn(b'PHASE=eval',submit)
        self.assertIn(b'Do NOT resubmit both',submit)
        self.assertIn(b'places365_sra_warm50k_1k_v2(_[A-Za-z0-9_-]+)?',submit)
        self.assertIn(b'#SBATCH --gres=gpu:a100-sxm4-40gb:1',slurm)
        self.assertIn(b'#SBATCH --time=24:00:00',slurm)
        self.assertIn(b'experiments/sra_warm50k_1k_v2/run.py',slurm)
        self.assertIn(b'--phase "${PHASE}"',slurm)

    def test_recovery_rejects_missing_control_or_changed_immutable_source(self):
        receipt,_,diagnostic,source=self.recovery_fixture()
        summary=diagnostic/'SUMMARY.json'
        original=summary.read_bytes()
        bad=json.loads(original)
        bad['frequency_matched']['0.9']['rows'][-1]['bit_identical']=False
        oldrun.base.atomic_json(summary,bad)
        with patch.object(run,'ROOT',self.root):
            with self.assertRaisesRegex(ValueError,'not exact'):
                run.recovery_receipt(receipt)
            summary.write_bytes(original)
            source.write_text('# Changed recovery source\n')
            with self.assertRaisesRegex(ValueError,'Recovery source changed'):
                run.recovery_receipt(receipt)


if __name__=='__main__':
    unittest.main()
