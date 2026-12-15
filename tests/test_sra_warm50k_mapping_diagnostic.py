"""Actual 12-block mapping observations, never a claimed A100/50K reproduction."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments.sra_warm50k_1k import source50k as source
from experiments.sra_warm50k_mapping_diagnostic import diagnostics as diagnostic
from experiments.sra_warm50k_mapping_diagnostic import run as runner


class MappingDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        """Real 12 blocks/D80, synthetic Adam history relabeled to50000."""
        source.fast.seed_all(87)
        old = source.legacy_model('cpu', hidden=80, size=4, classes=365, heads=8)
        with torch.no_grad():
            for block in old.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            old.final_layer.adaLN_modulation[-1].weight.normal_(std=.02)
            old.final_layer.linear.weight.normal_(std=.02)
        old.eval()
        oldopt = torch.optim.AdamW(old.parameters(), lr=2e-5, weight_decay=0., foreach=False)
        x, target = torch.randn(2,4,4,4), torch.randn(2,4,4,4)
        t, y = torch.tensor([.1,.9]), torch.tensor([0,365])
        oldopt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(old(x,t,y)[0][:,:4], target).backward()
        oldopt.step()
        payload = copy.deepcopy(dict(step=50000, model=old.state_dict(), opt=oldopt.state_dict(),
            args=dict(loss_type='baseline', num_classes=365, lr=2e-5)))
        for state in payload['opt']['state'].values():
            state['step'].fill_(50000)
        oldopt.load_state_dict(copy.deepcopy(payload['opt']))
        source.fast.seed_all(12345)
        native = source.base.make_model('cpu', hidden=80, size=4, classes=365, heads=8, depth=12)
        opt, receipt = source.map_model_and_optimizer(old, native, payload)
        return old, oldopt, native, opt, receipt, (x,t,y,target)

    def assert_state_equal(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_strict_single_outlier_is_not_hidden_by_small_relative_error(self):
        reference = torch.ones(393216)
        reference[17] = 0
        candidate = reference.clone()
        candidate[17] = .000213623046875
        metrics = diagnostic.tensor_metrics(reference, candidate)
        self.assertEqual(metrics['status'], 'MISMATCH')
        self.assertFalse(metrics['strict_match'])
        self.assertLess(metrics['relative_l2'], 2e-5)
        self.assertEqual(metrics['failed_elements'], 1)
        self.assertEqual(metrics['first_bad']['flat_index'], 17)
        self.assertGreater(metrics['max_tolerance_ratio'], 1)
        with self.assertRaisesRegex(ValueError, 'parity failed'):
            source._difference(reference, candidate)
        json.dumps(metrics, allow_nan=False)

    def test_shape_nonfinite_empty_and_zero_tolerance_are_json_safe(self):
        examples = [(torch.ones(2),torch.ones(3)),
            (torch.ones(2),torch.tensor([float('nan'),float('inf')])),
            (torch.empty(0),torch.empty(0)),
            (torch.ones(2),None)]
        for a,b in examples:
            with self.subTest(a=a,b=b):
                metrics = diagnostic.tensor_metrics(a,b)
                self.assertEqual(metrics['status'], 'FAIL')
                json.dumps(metrics, allow_nan=False)
        metrics = diagnostic.tensor_metrics(torch.zeros(2),torch.ones(2),atol=0,rtol=0)
        self.assertEqual(metrics['status'], 'MISMATCH')
        self.assertFalse(metrics['max_tolerance_ratio_is_finite'])
        json.dumps(metrics, allow_nan=False)
        huge = torch.full((4,),torch.finfo(torch.float32).max)
        json.dumps(diagnostic.tensor_metrics(huge,-huge), allow_nan=False)

    def test_fp32_relative_norm_criterion_is_preserved_even_when_all_isclose(self):
        a = torch.zeros(4)
        b = torch.full((4,),1e-5)
        metrics = diagnostic.tensor_metrics(a,b)
        self.assertTrue(metrics['isclose_all'])
        self.assertFalse(metrics['relative_l2_passed'])
        self.assertEqual(metrics['status'],'MISMATCH')
        self.assertIsNone(metrics['first_bad'])
        with self.assertRaisesRegex(ValueError, 'parity failed'):
            source._difference(a,b)

    def test_real_cpu_mapping_captures_all_blocks_preserves_state_modes_and_rng(self):
        old,_,native,_,receipt,(x,t,y,_) = self.fixture()
        old.train(); native.train(); native.ap_head.eval()
        modes = {id(module):module.training for model in (old,native) for module in model.modules()}
        oldstate, newstate = copy.deepcopy(old.state_dict()), copy.deepcopy(native.state_dict())
        rng = torch.get_rng_state().clone()
        self.assertNotIn('timestep_embedding', native.t_embedder.__dict__)
        legacy_values = diagnostic.capture_forward(old,x,t,y,True)
        native_values = diagnostic.capture_forward(native,x,t,y,False)
        result = diagnostic.compare_forward(legacy_values,native_values)
        self.assertEqual(result['status'],'MATCH')
        self.assertTrue(result['bit_identical'])
        self.assertIsNone(result['first_nonidentical'])
        self.assertEqual(set(legacy_values),set(diagnostic.FORWARD_ORDER))
        self.assertEqual(len([name for name in legacy_values if name.startswith('h')]),12)
        for model in (old,native):
            for module in model.modules():
                self.assertEqual(module.training,modes[id(module)])
        self.assert_state_equal(oldstate,old.state_dict())
        self.assert_state_equal(newstate,native.state_dict())
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertNotIn('timestep_embedding',native.t_embedder.__dict__)
        self.assertEqual(receipt['inherited_adam_step_min'],50000)
        json.dumps(result,allow_nan=False)

    def test_common_frequency_restores_no_own_and_existing_attribute_on_exception(self):
        old,_,native,_,_,(x,t,y,_) = self.fixture()
        original_class_function = type(old.t_embedder).timestep_embedding
        oldstate,newstate = copy.deepcopy(old.state_dict()),copy.deepcopy(native.state_dict())
        rng = torch.get_rng_state().clone()
        with diagnostic.common_frequency(old,native):
            self.assertIs(old.t_embedder.timestep_embedding,native.t_embedder.positional_embedding)
            diagnostic.capture_forward(old,x,t,y,True)
        self.assertNotIn('timestep_embedding',old.t_embedder.__dict__)
        self.assertIs(type(old.t_embedder).timestep_embedding,original_class_function)
        sentinel = lambda *args,**kwargs: None
        old.t_embedder.timestep_embedding = sentinel
        with self.assertRaisesRegex(RuntimeError,'probe'):
            with diagnostic.common_frequency(old,native):
                raise RuntimeError('probe')
        self.assertIs(old.t_embedder.timestep_embedding,sentinel)
        del old.t_embedder.timestep_embedding
        self.assertNotIn('timestep_embedding',native.t_embedder.__dict__)
        self.assert_state_equal(oldstate,old.state_dict())
        self.assert_state_equal(newstate,native.state_dict())
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_forward_exception_removes_hooks_and_restores_modes_and_dynamic_attribute(self):
        _,_,native,_,_,(x,t,y,_) = self.fixture()
        native.train(); native.blocks[5].eval()
        before = {id(module):(module.training,len(module._forward_hooks),len(module._forward_pre_hooks))
                  for module in native.modules()}
        with patch.object(native.blocks[4],'forward',side_effect=RuntimeError('intentional')):
            with self.assertRaisesRegex(RuntimeError,'intentional'):
                diagnostic.capture_forward(native,x,t,y,False)
        for module in native.modules():
            self.assertEqual((module.training,len(module._forward_hooks),len(module._forward_pre_hooks)),
                             before[id(module)])
        self.assertNotIn('timestep_embedding',native.t_embedder.__dict__)

    def test_wrong_channel_mapping_and_backbone_perturbation_remain_visible(self):
        old,_,native,_,_,(x,t,y,_) = self.fixture()
        legacy_values = diagnostic.capture_forward(old,x,t,y,True)
        original = native.final_layer.linear.weight.detach().clone()
        with torch.no_grad():
            native.final_layer.linear.weight.copy_(old.final_layer.linear.weight[:16])
        wrong = diagnostic.compare_forward(legacy_values,diagnostic.capture_forward(native,x,t,y,False))
        self.assertEqual(wrong['status'],'MISMATCH')
        self.assertEqual(wrong['first_over_tolerance'],'velocity4')
        with torch.no_grad():
            native.final_layer.linear.weight.copy_(original)
            native.blocks[3].adaLN_modulation[-1].bias.add_(.1)
        changed = diagnostic.compare_forward(legacy_values,diagnostic.capture_forward(native,x,t,y,False))
        self.assertEqual(changed['status'],'MISMATCH')
        self.assertEqual(changed['first_over_tolerance'],'h3')
        self.assertEqual([row['name'] for row in changed['rows']],list(diagnostic.FORWARD_ORDER))
        self.assertEqual(next(row for row in changed['rows'] if row['name']=='h11')['status'],'MISMATCH')
        missing = diagnostic.compare_forward({},legacy_values)
        self.assertEqual(missing['status'],'FAIL')
        json.dumps(missing,allow_nan=False)

    def test_common_gradient_adam_keeps_all_inherited_moments_and_counter(self):
        old,oldopt,native,opt,_,(x,t,y,target) = self.fixture()
        old.eval();native.eval()
        oldopt.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True)
        pred,_,_ = native(x,t,y,ad=3)
        torch.nn.functional.mse_loss(pred,target).backward()
        torch.nn.utils.clip_grad_norm_(native.parameters(),1.,error_if_nonfinite=True)
        old_named,native_named = dict(old.named_parameters()),dict(native.named_parameters())
        for name,param in native_named.items():
            if name.startswith('ap_head.') or name == 'pos_embed':
                self.assertIsNone(param.grad)
                continue
            old_named[name].grad = None if param.grad is None else (
                source.expand_velocity(param.grad,old_named[name].shape) if name in source.FINAL_NAMES
                else param.grad.detach().clone())
        opt.step();oldopt.step()
        for name,value in old.state_dict().items():
            metrics = diagnostic.tensor_metrics(source.velocity_rows(value,name),native.state_dict()[name],
                                                atol=1e-7,rtol=1e-6)
            self.assertEqual(metrics['status'],'MATCH',name)
        checked = 0
        for name,param in old.named_parameters():
            for field,value in oldopt.state.get(param,{}).items():
                other = opt.state[native_named[name]][field]
                mapped = value if field=='step' else source.velocity_rows(value,name)
                self.assertEqual(diagnostic.tensor_metrics(mapped,other,atol=1e-8,rtol=1e-6)['status'],
                                 'MATCH',name+'/'+field)
                if field=='step':self.assertEqual(float(other),50001.)
                checked += 1
        self.assertGreater(checked,0)
        for name,param in native_named.items():
            if name.startswith('ap_head.'):
                self.assertNotIn(param,opt.state)

    @unittest.skipUnless(torch.cuda.is_available(),'Optional local CUDA probe, not A100/source50K')
    def test_optional_cuda_frequency_probe(self):
        old,_,native,_,_,_ = self.fixture()
        # Only a small vector probe is sent to CUDA; no large model or training.
        t = torch.tensor([.1,.5,.9],device='cuda')
        original = old.t_embedder.timestep_embedding(t,256)
        reference = native.t_embedder.positional_embedding(t,256)
        with diagnostic.common_frequency(old,native):
            harmonized = old.t_embedder.timestep_embedding(t,256)
        self.assertTrue(torch.equal(harmonized,reference))
        report = dict(scope='Optional local CUDA frequency-only probe; NOT A100 or actual50K fixture',
            torch=torch.__version__,gpu=torch.cuda.get_device_name(),
            original=diagnostic.tensor_metrics(reference,original),
            harmonized=diagnostic.tensor_metrics(reference,harmonized))
        print('[local_frequency_probe] '+json.dumps(report,allow_nan=False))

    def test_runner_actual_common_gradient_adam_function(self):
        old,oldopt,native,opt,_,(x,_,y,noise) = self.fixture()
        result = runner._adam_check(old,native,oldopt,opt,x,noise,y)
        self.assertEqual(result['status'],'MATCH')
        self.assertEqual(result['failed'],0)
        self.assertTrue(any(name.endswith('.update_delta') for name in result['rows']))
        self.assertTrue(any(name.endswith('.exp_avg_sq') for name in result['rows']))
        self.assertTrue(any(name.endswith('.adam_step') for name in result['rows']))
        self.assertTrue(all(row.get('native',50001)==50001 for row in result['rows'].values()))
        json.dumps(result,allow_nan=False)

    def preserved_fixture(self,root):
        failed = root/'results'/runner.FAILED_KEY
        failed.mkdir(parents=True)
        original = root/'original.py'
        original.write_text('# immutable original\n')
        prior = dict(version='sra_warm50k_1k_v1',origin_step=50000,
            sources={'original.py':source.base.sha256(original)},source_receipt={'fixture':True})
        source.base.atomic_json(failed/'PROTOCOL.json',prior)
        source.base.atomic_json(failed/'SUMMARY.json',dict(status='FAILED_RETAINED',
            workflow_signature=source.base.signature(prior),error='original strict mismatch'))
        return failed,original

    def test_runner_configure_keeps_original_failure_and_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            failed,original = self.preserved_fixture(root)
            before = {p.name:p.read_bytes() for p in failed.iterdir()}
            with patch.object(runner,'ROOT',root),patch.object(runner,'sources',return_value={}), \
                    patch.object(runner.oldrun,'environment',return_value={'fixture':True}):
                cfg,_ = runner.configure(runner.FAILED_KEY)
                self.assertEqual(cfg['original_thresholds'],dict(atol=1e-4,rtol=1e-4,relative_l2_max=2e-5))
                self.assertEqual(cfg['failed_summary_sha256'],source.base.sha256(failed/'SUMMARY.json'))
                self.assertIn('No training/sampling/FID',cfg['policy'])
                original.write_text('# changed\n')
                with self.assertRaisesRegex(ValueError,'Original failed run source changed'):
                    runner.configure(runner.FAILED_KEY)
            self.assertEqual(before,{p.name:p.read_bytes() for p in failed.iterdir()})

    def test_runner_collection_retains_mismatch_without_training_release(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            failed,original = self.preserved_fixture(root)
            with patch.object(runner,'ROOT',root),patch.object(runner,'sources',return_value={}), \
                    patch.object(runner.oldrun,'environment',return_value={'fixture':True}):
                cfg,_ = runner.configure(runner.FAILED_KEY)
                run = root/'results'/runner.KEY
                run.mkdir()
                runner.oldrun.check_cfg(run,cfg)
                result = dict(status='DIAGNOSTIC_COMPLETE',decision='REMAINING_FORWARD_MISMATCH',
                    strict_original_status='MISMATCH',training_authorized=False)
                runner.collect(run,cfg,result)
                latest = json.loads((root/'results'/(runner.PREFIX+'_LATEST.json')).read_bytes())
                self.assertFalse(latest['training_authorized'])
                self.assertEqual(latest['decision'],'REMAINING_FORWARD_MISMATCH')
                with tarfile.open(latest['archive']) as archive:
                    saved = json.load(archive.extractfile('run/SUMMARY.json'))
                    preserved = json.load(archive.extractfile('failed_reference/SUMMARY.json'))
                    self.assertEqual(saved['strict_original_status'],'MISMATCH')
                    self.assertFalse(saved['training_authorized'])
                    self.assertEqual(preserved['status'],'FAILED_RETAINED')
                self.assertTrue(original.exists())
                self.assertTrue((failed/'PROTOCOL.json').exists())


if __name__=='__main__':
    unittest.main()
