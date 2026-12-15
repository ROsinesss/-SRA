import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from models.dit import DiT
from scripts.places365_official_sit.mechanism_pilot import split_rows
from scripts.places365_official_sit.geometry_pilot import atomic_json,sha256
from scripts.places365_official_sit.observe_core_models import (
    select_panel,noise_for,forward_layers,fit_ridge,predict_ridge,spatial_scores,unflip_tokens,
    collect_teacher,observe,completed,teacher_readout,linear_cka)

class Teacher(nn.Module):
    def forward(self,rgb):
        return F.avg_pool2d(rgb.permute(0,3,1,2).float(),2).flatten(2).transpose(1,2).repeat(1,1,8)/255

class ObserveTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(9);torch.set_num_threads(1)
    def arrays(self):
        g=np.random.default_rng(5);n=384
        return dict(labels=np.repeat(np.repeat(np.arange(3),64),2),source_rows=np.arange(n),
            latents=g.normal(size=(n,4,8,8)).astype('float16'),rgb=g.integers(0,256,(n,8,8,3),dtype='uint8'))
    def model(self,device='cpu'):
        m=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=4,num_heads=4,num_classes=3,learn_sigma=True)
        nn.init.normal_(m.final_layer.linear.weight,std=.02)
        return m.eval().requires_grad_(False).to(device)
    def test_panel_disjoint_balanced(self):
        a=self.arrays();p=select_panel(a,split_rows(a,classes=3),classes=3)
        self.assertEqual(len(p['fit']),12);self.assertEqual(len(p['test']),6)
        self.assertFalse(set(p['fit']//2)&set(p['test']//2))
        self.assertTrue(np.all(p['test']%2==0))
    def test_noise_independent_batching(self):
        x=torch.zeros(3,4,8,8);ids=[8,3,12]
        n=noise_for(x,ids)
        torch.testing.assert_close(n,torch.cat([noise_for(x[:1],ids[:1]),noise_for(x[1:],ids[1:])]))
        self.assertFalse(torch.equal(n,noise_for(x,ids,1)))
    def test_hooks_match_native_and_removed(self):
        m=self.model();x=torch.randn(3,4,8,8);t=torch.full((3,),.5);y=torch.tensor([0,1,2])
        _,hs=forward_layers(m,x,t,y,(0,2,3))
        for k in hs:
            _,h=m(x,t,y,return_features=True,feature_layer_idx=k)
            torch.testing.assert_close(h,hs[k]);self.assertFalse(m.blocks[k]._forward_hooks)
    def test_spatial_flip_and_position_null(self):
        h=torch.randn(4,16,32);r=spatial_scores(h,unflip_tokens(h),torch.zeros(16,32))
        self.assertEqual(r['match_top1'],1.);self.assertAlmostEqual(r['aligned_cosine'],1.,places=5)
        template=torch.randn(16,32);position_only=template[None].expand(4,-1,-1)
        r=spatial_scores(position_only,position_only,template)
        self.assertEqual(r['degenerate_query_fraction'],1.)
        self.assertEqual(r['aligned_cosine'],0.)
    def test_ridge_and_null(self):
        x=torch.randn(20,5);y=x@torch.randn(5,3);q=torch.randn(6,5)
        fit=fit_ridge(x,y);before=tuple(z.clone() for z in fit)
        predict_ridge(fit,q)
        for a,b in zip(before,fit):torch.testing.assert_close(a,b)
        yy=torch.randn(16,4,3);yy[:]=yy[0]
        out=teacher_readout(torch.randn(16,4,5),yy,torch.randn(6,4,5),yy[:6])
        self.assertAlmostEqual(out['positional_mean_null']['mse'],0.,places=10)
        self.assertAlmostEqual(linear_cka(x,x),1.)
    def test_done_digest_guard(self):
        root=Path(__file__).resolve().parents[1]/'tmp';root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as d:
            p=Path(d)/'obs.json';atomic_json(p,dict(test=1))
            self.assertFalse(completed(p,'sig'))
            atomic_json(p.with_suffix('.DONE.json'),dict(signature='sig',digest=sha256(p)))
            self.assertTrue(completed(p,'sig'))
            with self.assertRaises(ValueError):completed(p,'other')
            atomic_json(p,dict(test=2))
            with self.assertRaises(ValueError):completed(p,'sig')
    def real_pipeline(self,device):
        a=self.arrays();panel=select_panel(a,split_rows(a,classes=3),3)
        td=collect_teacher(Teacher().to(device),a,panel,device)
        m=self.model(device);head=nn.Linear(32,24).to(device).eval();before=copy.deepcopy(m.state_dict())
        for condition in ('conditional','unconditional'):
            r=observe(m,head,td,a,panel,.5,condition,device,layers=(0,1,2,3),classes=3)
            json.dumps(r,allow_nan=False)
            self.assertEqual(len(r['flow_mse_per_image']),6);self.assertEqual(len(r['layers']),4)
            self.assertEqual(set(r['spatial']),{'coupled_noise','independent_noise'})
        for k,v in m.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        self.assertTrue(all(not b._forward_hooks for b in m.blocks))
    def test_real_cpu_observation(self):self.real_pipeline(torch.device('cpu'))
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_real_cuda_observation(self):self.real_pipeline(torch.device('cuda'))

if __name__=='__main__':unittest.main()
