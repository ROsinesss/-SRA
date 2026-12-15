import copy
import unittest
import numpy as np
import torch
from torch import nn
from models.dit import DiT
from scripts.places365_official_sit import output_matched_content_audit as audit


class OutputMatchedTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(9); torch.set_num_threads(1)

    def test_linear_matching_per_image(self):
        slope=torch.tensor([1.,2.,.5]); target=torch.tensor([.1,.2,.25]).double()
        result=audit.match_rms(lambda a:a.double()*slope,target,torch.ones(3))
        self.assertTrue(result['success'].all())
        torch.testing.assert_close(result['scale'],torch.tensor([.1,.1,.5]),rtol=1e-4,atol=1e-6)
        self.assertLess(float(result['relative_rms_error'].max()),1e-3)

    def test_failure_and_zero_are_not_success(self):
        target=torch.tensor([0.,1.,.1]).double()
        result=audit.match_rms(lambda a:a.double()*.01,target,torch.ones(3))
        self.assertEqual(result['reason'].tolist(),[1,2,2]); self.assertFalse(result['success'].any())
        self.assertTrue(torch.isfinite(result['relative_rms_error']).all())

    def test_nonmonotonic_first_crossing(self):
        result=audit.match_rms(lambda a:torch.sin(np.pi*a.double()).abs(),torch.tensor([.7]),torch.ones(1))
        self.assertTrue(result['success'].all()); self.assertLess(float(result['scale']),.5)

    def test_rejects_nonfinite_and_nonzero_sham(self):
        with self.assertRaises(ValueError): audit.match_rms(lambda a:a+1,torch.ones(1),torch.ones(1))
        with self.assertRaises(ValueError): audit.match_rms(lambda a:a*float('nan'),torch.ones(1),torch.ones(1))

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
        parts=audit.previous.components(torch.randn(48,16,6))
        for condition in ('conditional','unconditional'):
            probes,templates=audit.previous.fit_panel(model,arrays,fit,{k:v[fit] for k,v in parts.items()},.5,condition,device,classes=4,rank=2)
            result=audit.evaluate(model,arrays,test,{k:v[test] for k,v in parts.items()},probes,templates,.5,condition,device,doses=(.1,),seeds=(8100,8101))
            for component in audit.previous.COMPONENTS:
                key=f'{component}_a0.1'; r=result['summary'][key]
                self.assertGreater(r['n_matched'],0)
                self.assertLessEqual(r['max_relative_rms_error'],.0011)
                self.assertAlmostEqual(r['comparison']['energy_corrected_flow_delta']['mean'],r['comparison']['error_cross_term']['mean'],places=10)
                for other in audit.previous.COMPONENTS:
                    comp=r['comparison']
                    self.assertAlmostEqual(comp['readout_'+other]['mean'],
                        comp['target_readout_delta_'+other]['mean']-comp['random_readout_delta_'+other]['mean'],places=12)
                    target=result['interventions'][key+'_target']
                    mask=np.asarray(target['valid'],dtype=bool)
                    for seed in (8100,8101): mask &= np.asarray(result['interventions'][key+'_'+str(seed)]['success'],dtype=bool)
                    direct=(np.asarray(target['readout_'+other])-result['readout'][other]['fit'])[mask].mean()
                    self.assertAlmostEqual(comp['target_readout_delta_'+other]['mean'],direct,places=12)
                for seed in (8100,8101):
                    item=result['interventions'][key+'_'+str(seed)]
                    self.assertLessEqual(max(item['relative_hidden_norm']),.050001)
                    ok=np.array(item['success']); achieved=np.array(item['achieved_rms']); target=np.array(item['target_rms'])
                    self.assertTrue(np.all(np.abs(achieved[ok]-target[ok])<=1e-7+1e-3*target[ok]))
            # Common subset must exclude a failed random control from BOTH sides.
            modified=copy.deepcopy(result)
            modified['interventions']['image_mean_a0.1_8100']['success']=[False]*4
            ss=audit.summary(modified,doses=(.1,),seeds=(8100,8101))
            self.assertEqual(ss['image_mean_a0.1']['n_matched'],0)
            self.assertIsNone(ss['image_mean_a0.1']['comparison'])
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))
        self.assertFalse(model.final_layer._forward_pre_hooks)
        self.assertFalse(model.final_layer.linear._forward_pre_hooks)
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,state[k],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__=='__main__': unittest.main()
