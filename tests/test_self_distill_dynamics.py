import copy
import unittest
import torch
from torch.nn import functional as F
from scripts.places365_official_sit import self_distill_dynamics as d
from scripts.places365_official_sit import run_self_distill_dynamics as run


class DynamicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)

    def test_noise_direction_pairing_and_gate_boundaries(self):
        x=torch.randn(6,4,3,3);noise=torch.randn_like(x)
        t=torch.tensor([0.,.1,.5,.7499,.75,1.])
        rng=torch.get_rng_state().clone()
        student,teacher,tt,mask=d.paired_inputs(x,noise,t)
        torch.testing.assert_close(1-tt,.1*(1-t),atol=1e-7,rtol=1e-6)
        sigma=(1-t)[:,None,None,None]
        torch.testing.assert_close(student,(1-sigma)*x+sigma*noise)
        torch.testing.assert_close(teacher,(1-.1*sigma)*x+.1*sigma*noise)
        self.assertEqual(mask.tolist(),[True,True,True,True,False,False])
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_fast_ema_schedule_and_warmup(self):
        self.assertAlmostEqual(d.ema_decay(1),2/11)
        self.assertAlmostEqual(d.ema_decay(1000),1001/1010)
        self.assertEqual(d.ema_decay(100000),.999)
        self.assertEqual(d.warmup(1),.005)
        self.assertEqual(d.warmup(100),.5)
        self.assertEqual(d.warmup(200),1.)
        self.assertEqual(d.warmup(1000),1.)
        s=torch.nn.Linear(3,3);teacher=copy.deepcopy(s).requires_grad_(False)
        old=teacher.weight.clone()
        with torch.no_grad():s.weight.add_(1)
        d.update_teacher(teacher,s,1)
        torch.testing.assert_close(teacher.weight,old+9/11)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_centering_and_microbatch_moments(self):
        state=d.ResidualTarget(5)
        shallow=torch.randn(6,8,5);deep=torch.randn(6,8,5)
        sums=[torch.zeros(5,5,dtype=torch.float64) for _ in range(3)];count=0
        for s,t in zip(shallow.split(2),deep.split(2)):
            values,n=state.moments(s,t);count+=n
            for total,value in zip(sums,values):total.add_(value)
        state.update(sums,count)
        s,t=d.center(shallow).flatten(0,1),d.center(deep).flatten(0,1)
        torch.testing.assert_close(state.ss,s.T@s/len(s))
        torch.testing.assert_close(state.sd,s.T@t/len(s))
        torch.testing.assert_close(d.center(shallow).mean(1),torch.zeros(6,5,dtype=torch.float64),atol=1e-15,rtol=0)

    def test_regression_then_soft_whitening_and_raw_energy(self):
        state=d.ResidualTarget(5)
        s=torch.randn(4,12,5);deep=.8*s+torch.randn_like(s)*.3
        moments,n=state.moments(s,deep);state.update(moments,n);diag=state.refresh(1)
        residual=d.center(deep)-d.center(s)@state.A
        flat=residual.flatten(0,1);cov=flat.T@flat/len(flat)
        algebra=state.dd-state.sd.T@state.A-state.A.T@state.sd+state.A.T@state.ss@state.A
        torch.testing.assert_close(cov,algebra)
        vals,u=torch.linalg.eigh(cov)
        torch.testing.assert_close(state.W,(u*(vals+.05).rsqrt()[None,:])@u.T)
        target,w=state.target(s,deep)
        torch.testing.assert_close(target,(residual@state.W).float())
        torch.testing.assert_close(w,d.patch_energy_weights(residual))
        tcov=state.W@cov@state.W
        torch.testing.assert_close(torch.linalg.eigvalsh(tcov),vals/(vals+.05))
        self.assertLess(diag['transformed_eigen_max'],1.)
        self.assertFalse(target.requires_grad)

    def test_zero_residual_and_dead_channels_finite(self):
        state=d.ResidualTarget(6)
        x=torch.ones(3,8,6)
        values,n=state.moments(x,x);state.update(values,n);state.refresh(1)
        target,w=state.target(x,x)
        self.assertTrue(torch.isfinite(state.W).all())
        self.assertEqual(float(target.abs().sum()),0.)
        self.assertEqual(float(w.sum()),0.)
        p=torch.zeros_like(target,requires_grad=True)
        for loss in ('cosine','smooth_l1'):
            value=d.weighted_alignment(p,target,w,torch.ones(3,dtype=torch.bool),loss)
            self.assertTrue(torch.isfinite(value));self.assertEqual(float(value),0.)

    def test_energy_clamp_no_grad_and_near_zero_suppression(self):
        r=torch.tensor([[[0.,0.],[0.,0.],[10.,0.],[0.,0.]]],requires_grad=True)
        w=d.patch_energy_weights(r)
        self.assertEqual(w.tolist(),[[0.,0.,2.,0.]])
        self.assertFalse(w.requires_grad)
        tiny=d.patch_energy_weights(torch.full((1,4,2),1e-12))
        self.assertLess(float(tiny.max()),2e-6)

    def test_weighted_loss_channel_reduction_and_gradient_gate(self):
        for loss in ('cosine','smooth_l1'):
            p=torch.randn(3,4,5,requires_grad=True);t=torch.randn_like(p,requires_grad=True)
            w=torch.tensor([[0.,1.,2.,.5],[1.,1.,1.,1.],[1.,1.,1.,1.]],requires_grad=True)
            mask=torch.tensor([True,False,True])
            value=d.weighted_alignment(p,t,w,mask,loss)
            per=(1-F.cosine_similarity(p,t,dim=-1,eps=1e-6) if loss=='cosine' else
                 F.smooth_l1_loss(p,t,reduction='none',beta=.05).mean(-1))
            torch.testing.assert_close(value,(per*w*mask[:,None]).mean())
            value.backward()
            self.assertEqual(float(p.grad[1].abs().sum()),0.)
            self.assertEqual(float(p.grad[0,0].abs().sum()),0.)
            self.assertGreater(float(p.grad[2].abs().sum()),0.)
            self.assertIsNone(t.grad);self.assertIsNone(w.grad)

    def test_all_three_arms_real_backbone_and_resume(self):
        from models.dit import DiT
        for arm,profile in run.ARMS.items():
            with self.subTest(arm=arm):
                model=DiT(input_size=4,patch_size=2,in_channels=4,hidden_size=16,
                          depth=12,num_heads=4,num_classes=3,class_dropout_prob=.5,learn_sigma=True)
                teacher=copy.deepcopy(model).eval().requires_grad_(False)
                head=(run.SimpleHead(16) if profile['head']=='sra' else
                      run.guide.MultiObjective((profile['student_layer'],),dim=16,target_dim=16,hidden=32))
                stats=d.ResidualTarget(16)
                opt=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=2e-5)
                sampler=run.base.legacy.ShuffledMemmapSampler(20,0)

                def step(number):
                    model.train();teacher.eval();opt.zero_grad(set_to_none=True)
                    sums=[torch.zeros_like(stats.ss) for _ in range(3)];count=0
                    for _ in range(2):
                        sampler.next_indices(4)
                        x=torch.randn(4,4,4,4);noise=torch.randn_like(x)
                        t=torch.tensor([.1,.5,.75,.9]);y=torch.arange(4)%3
                        xt,tx,tt,mask=d.paired_inputs(x,noise,t)
                        rng=torch.get_rng_state()
                        pred,hs,actual=run.student_forward(model,xt,t,y,profile['student_layer'])
                        after=torch.get_rng_state()
                        torch.set_rng_state(rng)
                        self.assertTrue(torch.equal(actual,model.y_embedder.token_drop(y)))
                        self.assertTrue(torch.equal(after,torch.get_rng_state()))
                        with torch.no_grad():
                            _,ht=run.guide.forward_features(teacher,tx,tt,actual,(2,10))
                            moments,n=stats.moments(ht[2],ht[10]);count+=n
                            for dest,value in zip(sums,moments):dest.add_(value)
                        loss=F.mse_loss(pred,x-noise)
                        if bool(stats.ready):
                            target,w=stats.target(ht[2],ht[10])
                            p=(head(hs[profile['student_layer']]) if profile['head']=='sra' else
                               head.heads[str(profile['student_layer'])](hs[profile['student_layer']]))
                            loss=loss+profile['coefficient']*d.warmup(number,2)*d.weighted_alignment(p,target,w,mask,profile['loss'])
                        (loss/2).backward()
                        self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                    opt.step();d.update_teacher(teacher,model,number)
                    stats.update(sums,count);stats.refresh(number)

                step(1);step(2)
                ck=copy.deepcopy(run.serial.state_dict(model,head,opt,sampler,2,'test'))
                ck.update(teacher=copy.deepcopy(teacher.state_dict()),stats=copy.deepcopy(stats.state_dict()))
                step(3)
                expected=copy.deepcopy(model.state_dict());expected_t=copy.deepcopy(teacher.state_dict())
                expected_stats=copy.deepcopy(stats.state_dict());expected_head=copy.deepcopy(head.state_dict())
                self.assertEqual(run.serial.restore(ck,model,head,opt,sampler),2)
                teacher.load_state_dict(ck['teacher']);stats.load_state_dict(ck['stats'])
                step(3)
                for obj,want in ((model,expected),(teacher,expected_t),(stats,expected_stats),(head,expected_head)):
                    for k,v in obj.state_dict().items():torch.testing.assert_close(v,want[k],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
