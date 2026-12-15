import copy
import unittest
import numpy as np
import torch
from torch import nn
from models.dit import DiT
from scripts.places365_official_sit import final_hidden_content_audit as audit


class FinalHiddenTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(9); torch.set_num_threads(1)

    def test_component_identity_and_permutation(self):
        y=torch.randn(3,16,6); parts=audit.components(y)
        torch.testing.assert_close(parts['image_mean']+parts['patch_residual'],nn.functional.normalize(y,dim=-1))
        torch.testing.assert_close(parts['patch_residual'].mean(1),torch.zeros(3,6),atol=1e-7,rtol=0)
        order=torch.randperm(16); shuffled=audit.components(y[:,order])
        torch.testing.assert_close(shuffled['image_mean'],parts['image_mean'])
        torch.testing.assert_close(shuffled['patch_residual'],parts['patch_residual'][:,order])

    def test_signed_error_identity(self):
        p=torch.ones(2,4,4,4); truth=torch.zeros_like(p)
        result=audit.error_decomposition(p,.9*p,truth)
        self.assertTrue((result['flow_delta']<0).all())
        self.assertTrue((result['velocity_change_mse']>0).all())
        torch.testing.assert_close(result['flow_delta'],result['error_cross_term']+result['velocity_change_mse'])

    def test_pipeline_cpu(self): self.pipeline('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_pipeline_cuda(self): self.pipeline('cuda')

    def pipeline(self,device):
        model=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,
                  num_heads=4,num_classes=365,learn_sigma=True).to(device)
        nn.init.normal_(model.final_layer.linear.weight,std=.02)
        for b in model.blocks: nn.init.normal_(b.adaLN_modulation[-1].weight,std=.02)
        model.eval().requires_grad_(False); state=copy.deepcopy(model.state_dict())
        rng=np.random.default_rng(4)
        arrays=dict(latents=rng.normal(size=(48,4,8,8)).astype('float32'),
                    rgb=np.zeros((48,4,4,3),dtype='uint8'),labels=np.repeat(np.arange(4),12))
        fit=np.array([c*12+j for c in range(4) for j in range(8)])
        test=np.array([c*12+8 for c in range(4)])
        parts=audit.components(torch.randn(48,16,6))
        for condition in ('conditional','unconditional'):
            probes,template=audit.fit_panel(model,arrays,fit,{k:v[fit] for k,v in parts.items()},.5,condition,device,classes=4,rank=2)
            result=audit.evaluate(model,arrays,test,{k:v[test] for k,v in parts.items()},probes,template,.5,condition,device,doses=(.1,),seeds=(8100,))
            self.assertEqual(len(result['baseline_flow_mse']),4)
            self.assertEqual(len(result['interventions']),4)
            self.assertLessEqual(result['sham_max_abs'],1e-6)
            for name in audit.COMPONENTS:
                target=result['interventions'][f'{name}_a0.1_target']
                random=result['interventions'][f'{name}_a0.1_8100']
                np.testing.assert_allclose(target['delta_norm'],random['delta_norm'],rtol=1e-5)
                np.testing.assert_allclose(np.array(target['flow_delta']),np.array(target['error_cross_term'])+target['velocity_change_mse'],atol=1e-9)
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))
        self.assertFalse(model.final_layer._forward_pre_hooks)
        self.assertFalse(model.final_layer.linear._forward_pre_hooks)
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,state[k],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__=='__main__': unittest.main()
