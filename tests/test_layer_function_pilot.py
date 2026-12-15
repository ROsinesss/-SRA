import copy
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from torch import nn
from models.dit import DiT
from scripts.places365_official_sit import layer_guidance_pilot as train
from scripts.places365_official_sit import core_function_test as fn
from scripts.places365_official_sit import core_content_followup as content
from scripts.places365_official_sit.geometry_pilot import atomic_json,sha256
from tests.test_observe_core_models import Teacher

class LayerFunctionTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(11)
    def model(self,device):
        m=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=9,num_heads=4,num_classes=3,learn_sigma=True)
        nn.init.normal_(m.final_layer.linear.weight,std=.02)
        for b in m.blocks:nn.init.normal_(b.adaLN_modulation[-1].weight,std=.02)
        return m.to(device)
    def arrays(self):
        g=np.random.default_rng(9)
        return dict(labels=np.repeat(np.arange(3),8),latents=g.normal(size=(24,4,8,8)).astype('float32'),rgb=g.integers(0,256,(24,8,8,3),dtype='uint8'))
    def test_heads_independent_identical_rng_preserved(self):
        state=torch.get_rng_state().clone();obj=train.MultiObjective((2,8),32,24,48)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        for p,q in zip(obj.heads['2'].parameters(),obj.heads['8'].parameters()):
            self.assertNotEqual(p.data_ptr(),q.data_ptr());torch.testing.assert_close(p,q)
    def test_loss_budget_and_real_backward_cpu(self):self.train_path('cpu')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_loss_budget_and_real_backward_cuda(self):self.train_path('cuda')
    def train_path(self,device):
        teacher=Teacher().to(device);x=torch.randn(2,4,8,8,device=device);y=torch.tensor([0,1],device=device);rgb=torch.randint(0,255,(2,8,8,3),device=device)
        for layers in train.LAYERS.values():
            m=self.model(device);o=train.MultiObjective(layers,32,24,48).to(device)
            opt=torch.optim.AdamW(list(m.parameters())+list(o.parameters()),lr=1e-4)
            fm,aux,terms=train.losses(m,o,teacher,x,y,rgb)
            torch.testing.assert_close(aux,sum(terms.values())*(.5/len(layers)))
            before=copy.deepcopy(o.state_dict());(fm+aux).backward()
            for head in o.heads.values():self.assertGreater(sum(float(p.grad.abs().sum()) for p in head.parameters()),0.)
            opt.step();self.assertTrue(any(not torch.equal(v,before[k]) for k,v in o.state_dict().items()))
            self.assertTrue(all(not b._forward_hooks for b in m.blocks))
    def test_raw_direction_conversion(self):
        labels=torch.arange(3).repeat_interleave(4);x=torch.randn(12,4,8);y=torch.randn(12,4,6)
        fit,xm,ym,q,s=fn.fit_directions(x,y,labels,3,3)
        torch.testing.assert_close(q.T@q,torch.eye(3),atol=1e-5,rtol=1e-5)
        raw=fit[2][:-1]/fit[1].double()[:,None]
        u,_,_=torch.linalg.svd(raw,full_matrices=False)
        torch.testing.assert_close(q@q.T,(u[:,:3]@u[:,:3].T).float(),atol=1e-5,rtol=1e-5)
    def test_norm_matching_and_sham(self):
        h=torch.randn(3,16,32);temp=torch.randn_like(h);q=fn.random_basis(32,4,1);r=fn.random_basis(32,4,2)
        unchanged,_=fn.perturb(h,temp,q,q,0.,False);torch.testing.assert_close(h,unchanged,atol=0,rtol=0)
        a,sa=fn.perturb(h,temp,q,q,.1,False);b,sb=fn.perturb(h,temp,q,r,.1,True)
        torch.testing.assert_close(sa['delta_norm'],sb['delta_norm'],rtol=1e-5,atol=1e-6)
        self.assertTrue((sa['relative_residual_norm']<=.100001).all())
    def test_function_real_cpu(self):self.function_path('cpu')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_function_real_cuda(self):self.function_path('cuda')
    def function_path(self,device):
        device=torch.device(device);m=self.model(device).eval().requires_grad_(False);a=self.arrays()
        fitrows=np.array([c*8+i for c in range(3) for i in range(4)])
        testrows=np.array([c*8+5 for c in range(3)])
        td=content.collect_tokens(Teacher().to(device),a,dict(fit=fitrows,test=testrows),device)
        before=copy.deepcopy(m.state_dict())
        for cond in ('conditional','unconditional'):
            x,template=fn.fit_features(m,a,fitrows,.5,cond,device,classes=3)
            # Tiny teacher repeats RGB channels, so its true output rank is <=3.
            fit,xm,ym,q,_=fn.fit_directions(x,td['fit']['teacher'],torch.tensor(a['labels'][fitrows]),3,2)
            out=fn.evaluate_cell(m,a,testrows,.5,cond,device,fit,xm,ym,template,q,td['test']['teacher'],classes=3,doses=(.05,))
            json.dumps(out,allow_nan=False)
            self.assertEqual(len(out['baseline_flow_mse']),3);self.assertEqual(len(out['interventions']),4)
            self.assertEqual(out['sham_max_abs'],0.)
            self.assertGreater(out['interventions']['target_a0.05']['means']['velocity_change_mse'],0.)
        for k,v in m.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        self.assertTrue(all(not b._forward_hooks for b in m.blocks))
    def test_completion_guard(self):
        root=Path(__file__).resolve().parents[1]/'tmp';root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            p=Path(folder);atomic_json(p/'metadata.json',dict(a=1))
            self.assertFalse(train.verify_done(p,'x'))
            atomic_json(p/'TRAIN_DONE.json',dict(signature='x',files={'metadata.json':sha256(p/'metadata.json')}))
            self.assertTrue(train.verify_done(p,'x'))
            atomic_json(p/'metadata.json',dict(a=2))
            with self.assertRaises(ValueError):train.verify_done(p,'x')
    def test_diagnostic_rng_and_scope(self):
        m=self.model('cpu');o=train.MultiObjective((2,8),32,24,48);rng=torch.get_rng_state().clone()
        records=train.diagnose(m,o,Teacher(),self.arrays(),np.arange(8),torch.device('cpu'))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(m.training)
        self.assertEqual(len(records),3)
        self.assertTrue(all(r['parameter_scope']=='embedding_and_blocks_0_to_8_no_final_layer' for r in records))
    def test_optimizer_sampler_rng_resume(self):
        m=self.model('cpu');o=train.MultiObjective((2,8),32,24,48);a=self.arrays();teacher=Teacher()
        opt=torch.optim.AdamW(list(m.parameters())+list(o.parameters()),lr=2e-5,weight_decay=0)
        sampler=train.base.legacy.ShuffledMemmapSampler(24,0)
        def step():
            m.train();opt.zero_grad(set_to_none=True)
            x,y,rgb=train.base.batch(a,sampler.next_indices(2),torch.device('cpu'))
            fm,aux,_=train.losses(m,o,teacher,x,y,rgb);(fm+aux).backward();opt.step()
        step()
        state=copy.deepcopy(dict(model=m.state_dict(),objective=o.state_dict(),opt=opt.state_dict(),sampler=sampler.state_dict(),rng=train.base.legacy.capture_rng_state()))
        step();expected=copy.deepcopy(m.state_dict());expected_head=copy.deepcopy(o.state_dict())
        m.load_state_dict(state['model']);o.load_state_dict(state['objective']);opt.load_state_dict(state['opt'])
        sampler.load_state_dict(state['sampler']);train.base.legacy.restore_rng_state(state['rng']);step()
        for k,v in m.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=0,atol=0)
        for k,v in o.state_dict().items():torch.testing.assert_close(v,expected_head[k],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
