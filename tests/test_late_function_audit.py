import copy
import json
import unittest

import numpy as np
import torch
from torch import nn
from models.dit import DiT
from scripts.places365_official_sit import late_function_audit as audit
from scripts.places365_official_sit import core_content_followup as content
from tests.test_observe_core_models import Teacher


class LateFunctionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_cpu_end_to_end(self):
        self.pipeline('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_end_to_end(self):
        self.pipeline('cuda')

    def pipeline(self, name):
        device=torch.device(name)
        model=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,
                  num_heads=4,num_classes=3,learn_sigma=True).to(device)
        nn.init.normal_(model.final_layer.linear.weight,std=.02)
        for b in model.blocks:
            nn.init.normal_(b.adaLN_modulation[-1].weight,std=.02)
        model.eval().requires_grad_(False)
        before=copy.deepcopy(model.state_dict())
        rng=np.random.default_rng(9)
        arrays=dict(labels=np.repeat(np.arange(3),8),
            latents=rng.normal(size=(24,4,8,8)).astype('float32'),
            rgb=rng.integers(0,256,(24,8,8,3),dtype='uint8'))
        fit=np.array([c*8+i for c in range(3) for i in range(4)])
        test=np.array([c*8+5 for c in range(3)])
        td=content.collect_tokens(Teacher().to(device),arrays,dict(fit=fit,test=test),device)
        for condition in audit.CONDITIONS:
            probes,templates=audit.fit_panel(model,arrays,fit,td['fit']['teacher'],.5,condition,device,classes=3,rank=2)
            for layer in (2,8):
                cell=audit.evaluate(model,arrays,test,td['test']['teacher'],probes,templates,.5,condition,layer,device,
                                    classes=3,doses=(.05,.1),random_seeds=(7001,7002))
                json.dumps(cell,allow_nan=False)
                self.assertEqual(cell['sham_max_abs'],0.)
                self.assertEqual(len(cell['baseline_flow_mse']),3)
                self.assertEqual(set(cell['baseline_teacher_mse']),{str(k) for k in audit.LAYERS if k>=layer})
                summary=audit.summarize(cell,random_seeds=(7001,7002))
                self.assertGreater(summary['0.1']['target_velocity_change']['mean'],0.)
                a=np.asarray(cell['interventions']['target_a0.1']['flow_mse'])
                b=np.asarray(cell['interventions']['random_7001_a0.1']['flow_mse'])
                c=np.asarray(cell['interventions']['random_7002_a0.1']['flow_mse'])
                self.assertAlmostEqual(summary['0.1']['target_minus_random_flow']['mean'],float((a-(b+c)/2).mean()))
                self.assertGreater(summary['0.1']['propagation'][str(layer)]['target_hidden_relative_change']['mean'],0.)
                # Dose is removal fraction of projected residual; actual norm doubles.
                np.testing.assert_allclose(np.asarray(cell['interventions']['target_a0.1']['delta_norm']),
                                           2*np.asarray(cell['interventions']['target_a0.05']['delta_norm']))
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,before[key],rtol=0,atol=0)
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))

    def test_hooks_removed_on_failure(self):
        class Broken(nn.Module):
            def __init__(self):
                super().__init__();self.blocks=nn.ModuleList([nn.Identity()])
            def forward(self,*args):
                raise RuntimeError('intentional')
        model=Broken()
        q=torch.eye(4)[:,:2]
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            audit.forward(model,torch.zeros(1,1,4),None,None,(0,),
                          (0,torch.zeros(1,1,4),q,q,.1,False))
        self.assertFalse(model.blocks[0]._forward_hooks)

    def test_ci_is_reproducible_and_finite(self):
        self.assertEqual(audit.mean_ci([1,2,3]),audit.mean_ci([1,2,3]))
        self.assertEqual(audit.mean_ci([2,2,2])['ci95'],[2.,2.])
        with self.assertRaises(ValueError):audit.mean_ci([float('nan')])


if __name__=='__main__':unittest.main()
