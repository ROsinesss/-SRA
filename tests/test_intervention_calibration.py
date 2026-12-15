import copy
import unittest
import numpy as np
import torch
from torch import nn
from models.dit import DiT
from scripts.places365_official_sit import calibrate_teacher_intervention as cal


class CalibrationTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(23);torch.set_num_threads(1)

    def test_cpu(self):self.pipeline('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda(self):self.pipeline('cuda')

    def pipeline(self,device):
        device=torch.device(device)
        m=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,num_heads=4,num_classes=3,learn_sigma=True).to(device)
        nn.init.normal_(m.final_layer.linear.weight,std=.02)
        for block in m.blocks:nn.init.normal_(block.adaLN_modulation[-1].weight,std=.02)
        m.eval().requires_grad_(False);before=copy.deepcopy(m.state_dict())
        rng=np.random.default_rng(7)
        arrays=dict(labels=np.repeat(np.arange(3),8),latents=rng.normal(size=(24,4,8,8)).astype('float32'),rgb=np.zeros((24,8,8,3),dtype='uint8'))
        fit=np.array([c*8+i for c in range(3) for i in range(4)])
        test=np.array([c*8+5 for c in range(3)])
        # Synthetic full-rank teacher tokens test wider nested subspaces.
        teacher_fit=torch.randn(12,16,12);teacher_test=torch.randn(3,16,12)
        for condition in cal.audit.CONDITIONS:
            probes,templates=cal.audit.fit_panel(m,arrays,fit,teacher_fit,.5,condition,device,classes=3,rank=8,layers=(8,11),intervene=(8,))
            for rank in (2,4,8):
                selected=cal.restrict_rank(probes,rank)
                torch.testing.assert_close(selected[8]['q'],probes[8]['q'][:,:rank])
                cell=cal.audit.evaluate(m,arrays,test,teacher_test,selected,templates,.5,condition,8,device,
                    classes=3,doses=cal.DOSES,layers=(8,11),random_seeds=(7001,))
                cal.enrich(cell,teacher_test,probes[8]['ym'],torch.tensor([0,1,2]),random_seeds=(7001,))
                self.assertEqual(cell['sham_max_abs'],0.)
                self.assertEqual(len(cell['summary']),4)
                for dose in cal.DOSES:
                    self.assertGreaterEqual(cell['summary'][str(dose)]['actual_perturbation']['maximum'],0.)
                # 100% removal zeros the chosen projection and leaves complement intact.
                q=selected[8]['q'];h=torch.randn(2,16,32);temp=torch.randn_like(h)
                changed,_=cal.audit.fn.perturb(h,temp,q,q,1.,False)
                torch.testing.assert_close((changed-temp)@q,torch.zeros(2,16,rank),atol=2e-6,rtol=0)
                delta=h-changed
                torch.testing.assert_close(delta,(delta@q)@q.T,atol=2e-6,rtol=1e-5)
        for k,v in m.state_dict().items():torch.testing.assert_close(v,before[k],atol=0,rtol=0)
        self.assertTrue(all(not b._forward_hooks for b in m.blocks))

    def test_enrich_null_gain(self):
        # A deliberately unhelpful probe must not yield a misleading gain-loss ratio.
        base=dict(baseline_flow_mse=[1.,1.],baseline_teacher_mse={'8':[10.,10.]},interventions={})
        for name in ('target_a0.1','random_7001_a0.1'):
            base['interventions'][name]=dict(flow_mse=[1.,1.],velocity_change_mse=[0.,0.],
                relative_hidden_norm=[.01,.02],relative_residual_norm=[.02,.03],
                teacher_mse={'8':[11.,11.]},hidden_relative_change={'8':[.01,.02]})
        cal.enrich(base,torch.ones(2,1,3),torch.zeros(1,1,3),torch.zeros(2,dtype=torch.long),doses=(.1,),random_seeds=(7001,))
        self.assertIsNone(base['summary']['0.1']['teacher_calibration']['fraction_probe_gain_lost'])


if __name__=='__main__':unittest.main()
