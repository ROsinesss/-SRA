import copy
import unittest
import torch
from scripts.places365_official_sit import self_residual_h6_cap as m


class ResidualTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(9); torch.set_num_threads(1)

    def test_teacher_time_rule_and_rng(self):
        t=torch.tensor([0.,.1,.2,.3,.79,.8,.9,1.])
        rng=torch.get_rng_state().clone()
        tt=m.teacher_time(t)
        torch.testing.assert_close(tt,torch.tensor([.8,.8,.8,.8,.8,.8,.9,1.]))
        torch.testing.assert_close(1-tt,torch.minimum(1-t,torch.full_like(t,.2)))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue((tt>=t).all())

    def test_independent_run_identity(self):
        self.assertEqual(m.RUN,'places365_self_residual_h6_cap_v1')

    def test_schedule(self):
        self.assertEqual(m.ramp(200),0)
        self.assertAlmostEqual(m.ramp(201),1/300)
        self.assertEqual(m.ramp(500),1)
        self.assertEqual(m.ramp(1000),1)

    def test_residual_identity(self):
        s=m.center(torch.randn(4,16,7)); d=m.center(torch.randn(4,16,7)+s.float()*.8)
        sf,df=s.flatten(0,1),d.flatten(0,1)
        state=m.JointEMA(7)
        state.update([sf.T@sf,sf.T@df,df.T@df],len(sf));state.refresh()
        r=df-sf@state.A
        algebra=state.dd-state.sd.T@state.A-state.A.T@state.sd+state.A.T@state.ss@state.A
        torch.testing.assert_close(algebra,r.T@r/len(r))
        target=state.target(s,d)
        torch.testing.assert_close(target.norm(dim=-1),torch.ones(4,16))
        self.assertFalse(target.requires_grad)

    def test_microbatch_aggregation_and_resume(self):
        s=m.center(torch.randn(4,12,6)).flatten(0,1);d=m.center(torch.randn(4,12,6)).flatten(0,1)
        state=m.JointEMA(6); sums=[s.T@s,s.T@d,d.T@d]
        state.update(sums,len(s)); state.refresh()
        restored=m.JointEMA(6);restored.load_state_dict(copy.deepcopy(state.state_dict()))
        for obj in (state,restored):obj.update([x*2 for x in sums],len(s));obj.refresh()
        for k,v in state.state_dict().items():torch.testing.assert_close(v,restored.state_dict()[k])
        torch.testing.assert_close(state.ss, sums[0]/len(s)*1.05)

    def test_rank_deficient_and_zero_safe(self):
        state=m.JointEMA(5); zero=torch.zeros(5,5,dtype=torch.float64)
        state.update([zero,zero,zero],10);state.refresh()
        self.assertTrue(torch.isfinite(state.W).all())
        self.assertEqual(float(state.target(torch.ones(2,3,5),torch.ones(2,3,5)).abs().sum()),0)

    def test_online_teacher_and_gradient(self):
        student=torch.nn.Linear(4,4); teacher=copy.deepcopy(student).requires_grad_(False)
        old=teacher.weight.clone()
        with torch.no_grad():student.weight.add_(1)
        m.update_teacher(teacher,student,.9)
        torch.testing.assert_close(teacher.weight,old+.1)
        stats=m.JointEMA(4);s=torch.randn(3,8,4);d=torch.randn(3,8,4)
        sf,df=m.center(s).flatten(0,1),m.center(d).flatten(0,1)
        stats.update([sf.T@sf,sf.T@df,df.T@df],len(sf));stats.refresh()
        x=torch.randn(3,8,4,requires_grad=True);target=stats.target(s,d)
        loss=-torch.nn.functional.cosine_similarity(student(x),target,dim=-1).mean();loss.backward()
        self.assertGreater(float(x.grad.norm()),0)
        self.assertIsNone(teacher.weight.grad)

    def test_real_backbone_label_hook_rng_and_backward(self):
        from models.dit import DiT
        model=DiT(input_size=4,patch_size=2,in_channels=4,hidden_size=16,
                  depth=12,num_heads=4,num_classes=3,class_dropout_prob=.5,learn_sigma=True)
        teacher=copy.deepcopy(model).eval().requires_grad_(False)
        head=m.guide.MultiObjective((6,),dim=16,target_dim=16,hidden=32)
        model.train();x=torch.randn(8,4,4,4);t=torch.full((8,),.2);y=torch.arange(8)%3
        rng=torch.get_rng_state()
        pred,hidden,actual=m.student_forward(model,x,t,y)
        after=torch.get_rng_state()
        torch.set_rng_state(rng)
        expected_y=model.y_embedder.token_drop(y)
        self.assertTrue(torch.equal(actual,expected_y))
        self.assertTrue(torch.equal(after,torch.get_rng_state()))
        with torch.no_grad():
            _,ht=m.guide.forward_features(teacher,x,torch.full_like(t,.9),actual,(2,10))
        stats=m.JointEMA(16)
        s,d=m.center(ht[2]).flatten(0,1),m.center(ht[10]).flatten(0,1)
        stats.update([s.T@s,s.T@d,d.T@d],len(s));stats.refresh()
        target=stats.target(ht[2],ht[10]);aux=head(hidden,target)[6]
        loss=(pred-x).square().mean()+.5*aux
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.x_embedder.proj.weight.grad.norm()),0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_accumulate_all_microbatches_before_ema(self):
        s=m.center(torch.randn(6,9,4));d=m.center(torch.randn(6,9,4))
        sums=[torch.zeros(4,4,dtype=torch.float64) for _ in range(3)]
        for a,b in zip(s.split(2),d.split(2)):
            a,b=a.flatten(0,1),b.flatten(0,1)
            for dest,v in zip(sums,(a.T@a,a.T@b,b.T@b)):dest.add_(v)
        state=m.JointEMA(4);state.update(sums,54)
        torch.testing.assert_close(state.sd,s.flatten(0,1).T@d.flatten(0,1)/54)


if __name__=='__main__':unittest.main()
