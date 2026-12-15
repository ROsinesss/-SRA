import copy
import unittest
import numpy as np
import torch
from models.dit import DiT
from scripts.places365_official_sit import relation_dose as r

class RelationDoseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1); torch.set_num_threads(1)

    def test_projection_and_direction(self):
        h=torch.randn(40,16,16); labels=torch.arange(2).repeat_interleave(20)
        torch.testing.assert_close(r.cr.project(h),h@r.projection(16))
        y=torch.randn(40,120)
        q,template,s=r.directions(h,y,labels,2,4)
        torch.testing.assert_close(q.T@q,torch.eye(4),atol=1e-5,rtol=1e-5)
        self.assertEqual(template.shape,(2,16,16))

    def test_norm_matching_sham_and_support(self):
        h=torch.randn(3,256,8); template=torch.randn(3,16,8)
        q=torch.linalg.qr(torch.randn(128,4))[0]; random=torch.linalg.qr(torch.randn(128,4))[0]
        zero,_=r.perturb(h,template,q,None,0.)
        torch.testing.assert_close(zero,h,rtol=0,atol=0)
        for dose in (.1,.25,.5,1.):
            a,sa=r.perturb(h,template,q,None,dose); b,sb=r.perturb(h,template,q,random,dose)
            torch.testing.assert_close(sa['hidden_delta_norm'],sb['hidden_delta_norm'])
            pos=r.obs.positions(256); other=[i for i in range(256) if i not in pos.tolist()]
            torch.testing.assert_close(a[:,other],h[:,other],rtol=0,atol=0)

    def test_raw_slope_mapping(self):
        h=torch.randn(40,16,8); labels=torch.arange(2).repeat_interleave(20); target=torch.randn(40,120)
        p=r.probe(r.cr.project(h).flatten(1),target,labels,2)
        slope=p['fit'][2][:-1].float()/p['fit'][1][:,None]
        raw=torch.einsum('dc,pco->pdo',r.projection(8),slope.reshape(16,32,-1)).flatten(0,1)
        delta=torch.randn(4,16,8)*.01
        torch.testing.assert_close(delta.flatten(1)@raw,r.cr.project(delta).flatten(1)@slope,atol=1e-6,rtol=1e-4)

    def test_frozen_pipeline(self):
        model=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,num_heads=4,num_classes=365,learn_sigma=True).eval().requires_grad_(False)
        torch.nn.init.normal_(model.final_layer.linear.weight,std=.02)
        for b in model.blocks: torch.nn.init.normal_(b.adaLN_modulation[-1].weight,std=.02)
        state=copy.deepcopy(model.state_dict()); rng=np.random.default_rng(12)
        arrays=dict(latents=rng.normal(size=(24,4,8,8)).astype('float32'),rgb=np.zeros((24,32,32,3),dtype='uint8'),labels=np.repeat(np.arange(2),12))
        fit=np.array([0,2,4,6,12,14,16,18]); test=np.array([8,10,20,22]); labels=torch.tensor(arrays['labels'][fit])
        h=r.prior.features(model,arrays,fit,.5,'conditional','cpu')
        targets={k:torch.randn(8,120) for k in ('relation_s0','relation_s4')}
        q,template,_=r.directions(h['8']['patch'],targets['relation_s0'],labels,2,2)
        probes=r.observers(h,targets,labels,2)
        result=r.evaluate(model,arrays,test,{k:torch.randn(4,120) for k in targets},probes,template,q,.5,'conditional','cpu',2,doses=(0.,.1),seeds=(7001,))
        self.assertEqual(result['summary']['0.0']['velocity_change_mse']['mean'],0.)
        self.assertTrue(np.isfinite(result['interventions']['target_a0.1']['flow_mse']).all())
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,state[k],rtol=0,atol=0)
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

if __name__=='__main__': unittest.main()
