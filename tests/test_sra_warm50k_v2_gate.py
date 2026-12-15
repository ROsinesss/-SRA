"""Real tiny-backbone gate checks; not an actual50K/A100 training claim."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.sra_warm50k_1k import source50k as source
from experiments.sra_warm50k_1k_v2 import gate


class FrequencyGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        source.fast.seed_all(87)
        old = source.legacy_model('cpu',hidden=16,size=4,classes=365,heads=2)
        with torch.no_grad():
            for block in old.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            old.final_layer.linear.weight.normal_(std=.02)
        old.eval()
        oldopt = torch.optim.AdamW(old.parameters(),lr=2e-5,weight_decay=0.)
        x = torch.randn(3,4,4,4)
        y = torch.tensor([0,140,364])
        t = torch.tensor([.1,.5,.9])
        oldopt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(old(x,t,y)[0][:,:4],torch.randn_like(x)).backward()
        oldopt.step()
        payload = copy.deepcopy(dict(step=50000,model=old.state_dict(),opt=oldopt.state_dict(),
            args=dict(loss_type='baseline',num_classes=365,lr=2e-5)))
        for state in payload['opt']['state'].values():state['step'].fill_(50000)
        source.fast.seed_all(12345)
        native = source.base.make_model('cpu',hidden=16,size=4,classes=365,heads=2,depth=12)
        opt,mapping = source.map_model_and_optimizer(old,native,payload)
        receipt = dict(fixture='synthetic one-update history relabeled50000',mapping=mapping)
        cfg = dict(seed=0,source_receipt=receipt,mapping_compatibility=copy.deepcopy(gate.COMPATIBILITY))
        arrays = dict(latents=x.detach().numpy().astype(np.float16),labels=y.numpy())
        return old,native,opt,payload,cfg,arrays,(x,t,y)

    def cpu_original_gate(self, fixture, corrupt=False):
        old,native,opt,payload,cfg,arrays,_ = fixture
        old_factory = source.legacy_model
        made = []
        def factory(*args,**kwargs):
            model = old_factory('cpu',hidden=16,size=4,classes=365,heads=2)
            made.append(model)
            return model
        def initialize(*args,**kwargs):
            if corrupt:
                with torch.no_grad():native.final_layer.linear.weight.copy_(payload['model']['final_layer.linear.weight'][:16])
            return native,copy.deepcopy(native).requires_grad_(False),opt,cfg['source_receipt']
        full = torch.full
        def cpu_full(*args,**kwargs):
            if str(kwargs.get('device','')).startswith('cuda'):kwargs['device']='cpu'
            return full(*args,**kwargs)
        with ExitStack() as stack:
            stack.enter_context(patch.object(source,'legacy_model',side_effect=factory))
            stack.enter_context(patch.object(source,'initialize',side_effect=initialize))
            stack.enter_context(patch.object(source,'_read_source',return_value=(copy.deepcopy(payload),{},arrays)))
            stack.enter_context(patch.object(source.base,'attention_context',return_value=nullcontext()))
            stack.enter_context(patch.object(torch.Tensor,'cuda',lambda tensor,*a,**kw:tensor))
            stack.enter_context(patch.object(torch,'full',side_effect=cpu_full))
            stack.enter_context(patch.object(torch.cuda,'empty_cache'))
            factory_before = source.legacy_model
            try:
                value = gate.gpu_mapping_gate(Path.cwd(),cfg,arrays,np.arange(3))
            finally:
                self.assertIs(source.legacy_model,factory_before)
                for model in made:self.assertNotIn('timestep_embedding',model.t_embedder.__dict__)
        self.assertIs(source.legacy_model,old_factory)
        return value

    def test_entire_original_gate_runs_on_real_cpu_models_and_keeps_adam_history(self):
        fixture = self.fixture()
        result = self.cpu_original_gate(fixture)
        self.assertEqual(result['status'],'PASS')
        self.assertEqual(len(result['checks']),12)
        self.assertEqual(result['common_gradient_adam']['step'],50001)
        self.assertEqual(result['common_gradient_adam']['checked_state_fields'],393)
        self.assertEqual(result['mapping_compatibility'],gate.COMPATIBILITY)
        self.assertTrue(all(v['atol']==v['rtol']==1e-4 for v in result['checks'].values()))
        json.dumps(result,allow_nan=False)

    def test_wrong_output_row_selection_still_fails_original_gate_and_restores_factory(self):
        with self.assertRaisesRegex(ValueError,'parity failed'):
            self.cpu_original_gate(self.fixture(),corrupt=True)

    def test_factory_override_changes_only_frequency_and_restores_instances(self):
        factory = source.legacy_model
        official = source.base.upstream()[1].TimestepEmbedder.positional_embedding
        with gate.frequency_compatible_legacy():
            model = source.legacy_model('cpu',hidden=16,size=4,classes=365,heads=2)
            state = copy.deepcopy(model.state_dict())
            rng = torch.get_rng_state().clone()
            self.assertIs(model.t_embedder.timestep_embedding,official)
            t = torch.tensor([.1,.9])
            torch.testing.assert_close(model.t_embedder.timestep_embedding(t,256),official(t,256),rtol=0,atol=0)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertIs(source.legacy_model,factory)
        self.assertNotIn('timestep_embedding',model.t_embedder.__dict__)
        for name,value in state.items():self.assertTrue(torch.equal(value,model.state_dict()[name]),name)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_existing_attribute_and_factory_restored_after_exception(self):
        model = source.legacy_model('cpu',hidden=16,size=4,classes=365,heads=2)
        sentinel = lambda *args,**kwargs: None
        model.t_embedder.timestep_embedding = sentinel
        with patch.object(source,'legacy_model',return_value=model) as factory:
            with self.assertRaisesRegex(RuntimeError,'intentional'):
                with gate.frequency_compatible_legacy():
                    self.assertIs(source.legacy_model(),model)
                    self.assertIsNot(model.t_embedder.timestep_embedding,sentinel)
                    raise RuntimeError('intentional')
            self.assertIs(source.legacy_model,factory)
        self.assertIs(model.t_embedder.timestep_embedding,sentinel)

    def test_marker_signature_source_and_incomplete_checks_rejected(self):
        fixture = self.fixture()
        result = self.cpu_original_gate(fixture)
        cfg = fixture[4]
        variants = []
        v=copy.deepcopy(result);del v['mapping_compatibility'];variants.append(v)
        v=copy.deepcopy(result);v['signature']='old';variants.append(v)
        v=copy.deepcopy(result);v['initialization']={};variants.append(v)
        v=copy.deepcopy(result);v['checks'].pop('0.9_h10');variants.append(v)
        v=copy.deepcopy(result);v['checks']['0.5_h10']['atol']=1e-3;variants.append(v)
        v=copy.deepcopy(result);v['checks']['0.5_h10']['failed_elements']=1;variants.append(v)
        v=copy.deepcopy(result);v['checks']['0.5_h10']['relative_l2']=2.01e-5;variants.append(v)
        v=copy.deepcopy(result);v['common_gradient_adam']['step']=50000;variants.append(v)
        v=copy.deepcopy(result);v['common_gradient_adam']['checked_state_fields']=0;variants.append(v)
        for value in variants:
            with self.assertRaises(ValueError):gate.validate_gate_receipt(value,cfg)
        bad=copy.deepcopy(cfg);bad.pop('mapping_compatibility')
        with self.assertRaisesRegex(ValueError,'explicit'):
            gate.gpu_mapping_gate(Path.cwd(),bad,{},[])

    def test_original_strict_single_outlier_still_rejected(self):
        reference=torch.ones(393216);reference[17]=0
        candidate=reference.clone();candidate[17]=.000213623046875
        with self.assertRaisesRegex(ValueError,'parity failed'):
            source._difference(reference,candidate)
        with self.assertRaisesRegex(ValueError,'shape/nonfinite'):
            source._difference(torch.ones(3),torch.tensor([1.,float('nan'),1.]))

    def test_patch_does_not_replace_original_gate_when_wrapper_is_installed(self):
        original = gate._ORIGINAL_GATE
        with patch.object(source,'gpu_mapping_gate',gate.gpu_mapping_gate):
            self.assertIs(gate._ORIGINAL_GATE,original)
            self.assertIsNot(gate._ORIGINAL_GATE,gate.gpu_mapping_gate)


if __name__=='__main__':unittest.main()
