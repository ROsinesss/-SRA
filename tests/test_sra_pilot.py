import copy
import unittest
import torch
from scripts.places365_official_sit import sra_pilot as m


class SRATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)

    def test_time_mapping_and_rng(self):
        t=torch.linspace(0,1,100)
        rng=torch.get_rng_state().clone()
        tt=m.teacher_time(t,torch.Generator().manual_seed(42))
        delta=.2*torch.rand(t.shape,generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(1-tt,(1-t-delta).clamp_min(0),atol=1e-7,rtol=1e-6)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue((tt>=t).all())

    def test_head(self):
        h=m.SimpleHead(16)
        self.assertEqual(h.linear1.weight.shape,(32,16))
        self.assertEqual(h.linear2.weight.shape,(16,32))
        self.assertIsInstance(h.act,torch.nn.SiLU)
        self.assertEqual(float(h.linear1.bias.abs().sum()),0.)
        self.assertEqual(h(torch.randn(2,4,16)).shape,(2,4,16))

    def test_loss_stopgrad_and_formula(self):
        x=torch.tensor([0.,.01,.2],requires_grad=True)
        y=torch.zeros(3,requires_grad=True)
        loss=m.alignment_loss(x,y)
        self.assertAlmostEqual(float(loss),(0.+.001+.175)/3,places=6)
        loss.backward()
        self.assertIsNone(y.grad)
        self.assertGreater(float(x.grad.norm()),0.)

    def test_ema(self):
        s=torch.nn.Linear(3,3);t=copy.deepcopy(s).requires_grad_(False)
        old=t.weight.clone()
        with torch.no_grad():s.weight.add_(1.)
        m.update_teacher(t,s,.9999)
        torch.testing.assert_close(t.weight,old+.0001)
        self.assertIsNone(t.weight.grad)

    def test_real_backbone_cfg_rng_and_gradients(self):
        from models.dit import DiT
        model=DiT(input_size=4,patch_size=2,in_channels=4,hidden_size=16,
                  depth=12,num_heads=4,num_classes=3,class_dropout_prob=.5,learn_sigma=True)
        teacher=copy.deepcopy(model).eval().requires_grad_(False)
        head=m.SimpleHead(16)
        model.train();x=torch.randn(8,4,4,4);t=torch.linspace(0,1,8);y=torch.arange(8)%3
        rng=torch.get_rng_state()
        pred,hidden,actual=m.student_forward(model,x,t,y)
        after=torch.get_rng_state()
        torch.set_rng_state(rng)
        self.assertTrue(torch.equal(actual,model.y_embedder.token_drop(y)))
        self.assertTrue(torch.equal(after,torch.get_rng_state()))
        with torch.no_grad():
            _,ht=m.guide.forward_features(teacher,x,m.teacher_time(t,torch.Generator().manual_seed(1)),actual,(7,))
        loss=(pred-x).square().mean()+.2*m.alignment_loss(head(hidden[2]),ht[7])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.x_embedder.proj.weight.grad.norm()),0)
        self.assertGreater(float(head.linear1.weight.grad.norm()),0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_identity_and_no_old_transform(self):
        self.assertEqual(m.RUN,'places365_sra_pilot_v1')
        self.assertFalse(hasattr(m,'JointEMA'))
        self.assertFalse(hasattr(m,'ramp'))

    def test_resume_model_head_optimizer_sampler_rng_teacher(self):
        student=torch.nn.Linear(4,4);head=m.SimpleHead(4)
        teacher=copy.deepcopy(student).requires_grad_(False)
        opt=torch.optim.AdamW(list(student.parameters())+list(head.parameters()),lr=2e-5)
        sampler=m.base.legacy.ShuffledMemmapSampler(20,0)
        def step():
            ids=sampler.next_indices(4).copy()
            x=torch.randn(4,4)
            opt.zero_grad();m.alignment_loss(head(student(x)),teacher(x)).backward()
            opt.step();m.update_teacher(teacher,student,.9999)
            return ids
        step()
        ck=copy.deepcopy(m.serial.state_dict(student,head,opt,sampler,1,'test'))
        ts=copy.deepcopy(teacher.state_dict())
        ids=step();expected=copy.deepcopy(student.state_dict());expected_t=copy.deepcopy(teacher.state_dict())
        self.assertEqual(m.serial.restore(ck,student,head,opt,sampler),1)
        teacher.load_state_dict(ts)
        self.assertTrue((step()==ids).all())
        for k,v in student.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=0,atol=0)
        for k,v in teacher.state_dict().items():torch.testing.assert_close(v,expected_t[k],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
