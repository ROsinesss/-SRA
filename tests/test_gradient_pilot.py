import copy
import json
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from torch import nn
from models.dit import DiT
from scripts.places365_official_sit.gradient_pilot import Objective, GradientAccumulator, losses
from scripts.places365_official_sit.run_gradient_pilot import finish_arm, verify_retained
from scripts.places365_official_sit.geometry_pilot import atomic_json, sha256
from scripts.places365_official_sit import train_places365_finetune_cached_latents as legacy


class Teacher(nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer('z',torch.randn(1,16,24))
    def forward(self,rgb): return self.z.expand(len(rgb),-1,-1)


class GradientTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(19); torch.set_num_threads(1)
    def objects(self,device='cpu'):
        m=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=2,num_heads=4,num_classes=3,learn_sigma=True)
        nn.init.normal_(m.final_layer.linear.weight,std=.02)
        return m.to(device),Objective('linear_conflict',32,24,40).to(device),Teacher().to(device)

    def test_projection_global_and_head_unchanged(self):
        m=nn.Linear(2,1,bias=False); o=nn.Linear(1,1,bias=False)
        acc=GradientAccumulator(m,o)
        m.weight.grad=torch.tensor([[1.,0.]])
        acc.aux=[torch.tensor([[-2.,3.]]),torch.tensor([[7.]])]
        r=acc.finish(True)
        torch.testing.assert_close(m.weight.grad,torch.tensor([[1.,3.]]))
        torch.testing.assert_close(o.weight.grad,torch.tensor([[7.]]))
        self.assertTrue(r['projected']); self.assertAlmostEqual(r['dot_after'],0)
        self.assertAlmostEqual(r['removed_norm'],2)

    def test_nonconflict_zero_and_disabled(self):
        for f,a,enabled in (([1.,0.],[2.,3.],True),([0.,0.],[-2.,3.],True),([1.,0.],[-2.,3.],False)):
            m=nn.Linear(2,1,bias=False); o=nn.Identity(); acc=GradientAccumulator(m,o)
            m.weight.grad=torch.tensor([f]); acc.aux=[torch.tensor([a])]
            r=acc.finish(enabled)
            torch.testing.assert_close(m.weight.grad,torch.tensor([f])+torch.tensor([a]))
            self.assertFalse(r['projected'])

    def test_accumulate_before_project(self):
        m=nn.Linear(2,1,bias=False); acc=GradientAccumulator(m,nn.Identity())
        # Individually opposing first microbatch; aggregate dot positive, must NOT project.
        acc.backward(m.weight.sum(),-2*m.weight.sum(),1.,2)
        acc.backward(m.weight.sum(),4*m.weight.sum(),1.,2)
        r=acc.finish(True)
        self.assertFalse(r['projected'])
        torch.testing.assert_close(m.weight.grad,torch.full_like(m.weight,2.))

    def check_real_model(self,device):
        m,o,t=self.objects(device); m2=copy.deepcopy(m); o2=copy.deepcopy(o)
        m.eval();m2.eval()
        data=[]
        for _ in range(2):
            data.append((torch.randn(3,4,8,8,device=device),torch.tensor([0,1,2],device=device),
                         torch.zeros(3,8,8,3,device=device),torch.rand(3,device=device),torch.randn(3,4,8,8,device=device)))
        acc=GradientAccumulator(m,o,layer=0)
        for x,y,rgb,tau,noise in data:
            f,a,_=losses(m,o,t,x,y,rgb,0,tau,noise);acc.backward(f,a,.1,2)
            f2,a2,_=losses(m2,o2,t,x,y,rgb,0,tau,noise);((f2+.1*a2)/2).backward()
        acc.finish(False)
        for p,q in zip(list(m.parameters())+list(o.parameters()),list(m2.parameters())+list(o2.parameters())):
            if p.grad is None:self.assertIsNone(q.grad)
            else:torch.testing.assert_close(p.grad,q.grad,rtol=2e-4,atol=2e-6)
        # Actual conflict-mode update with real SiT; downstream FM-only gradients unchanged.
        m.zero_grad(set_to_none=True);o.zero_grad(set_to_none=True)
        acc=GradientAccumulator(m,o,layer=0)
        x,y,rgb,tau,noise=data[0];f,a,_=losses(m,o,t,x,y,rgb,0,tau,noise)
        acc.backward(f,a,.5,1)
        downstream=m.final_layer.linear.weight.grad.clone()
        r=acc.finish(True)
        torch.testing.assert_close(m.final_layer.linear.weight.grad,downstream)
        self.assertGreaterEqual(r['dot_after'],-1e-7)
        before=m.final_layer.linear.weight.detach().clone()
        torch.optim.AdamW(list(m.parameters())+list(o.parameters()),lr=2e-5).step()
        self.assertFalse(torch.equal(before,m.final_layer.linear.weight))

    def test_real_sit_cpu(self): self.check_real_model('cpu')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_real_sit_cuda(self): self.check_real_model('cuda')

    def test_resume_adam_rng_equivalence(self):
        m,o,t=self.objects();opt=torch.optim.AdamW(list(m.parameters())+list(o.parameters()),lr=2e-5)
        sampler=legacy.ShuffledMemmapSampler(12,0)
        def step(model,objective,optimizer,s):
            model.train();optimizer.zero_grad(set_to_none=True)
            acc=GradientAccumulator(model,objective,0)
            for _ in range(2):
                ids=s.next_indices(3)
                x=torch.randn(3,4,8,8);y=torch.tensor(ids%3,dtype=torch.long)
                f,a,_=losses(model,objective,t,x,y,torch.zeros(3,8,8,3),0)
                acc.backward(f,a,.5,2)
            r=acc.finish(True);optimizer.step();return r
        step(m,o,opt,sampler)
        buf=io.BytesIO();torch.save(dict(model=m.state_dict(),objective=o.state_dict(),opt=opt.state_dict(),
            sampler=sampler.state_dict(),rng=legacy.capture_rng_state()),buf)
        expected=step(m,o,opt,sampler)
        m2,o2,_=self.objects();opt2=torch.optim.AdamW(list(m2.parameters())+list(o2.parameters()),lr=2e-5)
        s2=legacy.ShuffledMemmapSampler(12,0);buf.seek(0);ck=torch.load(buf,weights_only=False)
        m2.load_state_dict(ck['model']);o2.load_state_dict(ck['objective']);opt2.load_state_dict(ck['opt'])
        s2.load_state_dict(ck['sampler']);legacy.restore_rng_state(ck['rng'])
        actual=step(m2,o2,opt2,s2);self.assertEqual(expected,actual)
        for p,q in zip(list(m.parameters())+list(o.parameters()),list(m2.parameters())+list(o2.parameters())):
            torch.testing.assert_close(p,q,rtol=0,atol=0)

    def test_bad_retained_blocks_cleanup(self):
        tmp=Path(__file__).resolve().parents[1]/'tmp';tmp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            root=Path(d);run=root/'run';tr=run/'train'/'linear_weak';tr.mkdir(parents=True)
            (tr/'latest.pt').write_bytes(b'keep')
            atomic_json(tr/'retained_weights.json',{'checkpoint_final.pt':'bad','projector_final.pt':'bad'})
            with self.assertRaises(ValueError):finish_arm(root,run,'linear_weak')
            self.assertTrue((tr/'latest.pt').exists())

    def test_cleanup_interrupt_retains_final(self):
        tmp=Path(__file__).resolve().parents[1]/'tmp';tmp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            root=Path(d);run=root/'results'/'test';tr=run/'train'/'linear_weak';tr.mkdir(parents=True)
            for n in ('checkpoint_final.pt','projector_final.pt','latest.pt'):(tr/n).write_bytes(n.encode())
            atomic_json(tr/'retained_weights.json',{n:sha256(tr/n) for n in ('checkpoint_final.pt','projector_final.pt')})
            atomic_json(tr/'TRAIN_DONE.json',{'done':True})
            ev=run/'eval'/'linear_weak';ev.mkdir(parents=True);(ev/'samples.npz').write_bytes(b'x')
            atomic_json(ev/'adm_metrics.json',{'fid':25.})
            atomic_json(ev/'DONE.json',{'metrics':str((ev/'adm_metrics.json').resolve()),'metrics_sha256':sha256(ev/'adm_metrics.json')})
            original=Path.unlink; count=[0]
            def interrupted(p,*a,**kw):
                count[0]+=1
                if count[0]==2:raise OSError('simulated interruption')
                return original(p,*a,**kw)
            with patch.object(Path,'unlink',interrupted):
                with self.assertRaises(OSError):finish_arm(root,run,'linear_weak')
            self.assertTrue((run/'linear_weak_CLEANUP_PENDING.json').exists())
            finish_arm(root,run,'linear_weak');verify_retained(run,'linear_weak')
            self.assertFalse((tr/'latest.pt').exists());self.assertFalse((ev/'samples.npz').exists())
            self.assertEqual(json.loads((run/'linear_weak_COMPLETE.json').read_text())['status'],'COMPLETE_FINAL_WEIGHTS_RETAINED')

if __name__=='__main__':unittest.main()
