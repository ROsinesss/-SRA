import unittest
from unittest.mock import patch
import torch
from scripts.places365_official_sit import self_residual_teacher as m

class Tests(unittest.TestCase):
    def setUp(self):torch.manual_seed(1);torch.set_num_threads(1)
    def test_center(self):
        x=torch.randn(4,16,8);torch.testing.assert_close(m.center(x).mean(1),torch.zeros(4,8),atol=1e-7,rtol=0)
    def test_regression_after_whitening(self):
        shallow=m.center(torch.randn(8,16,6)).double();deep=shallow@torch.randn(6,6,dtype=torch.float64)
        a=shallow.flatten(0,1);b=deep.flatten(0,1)
        stats=m.fit_statistics(len(a),b.sum(0),b.T@b,a.T@a,a.T@b,1e-8)
        r=m.residual(deep,shallow,stats)
        self.assertLess(float(r.square().mean()),1e-8)
        self.assertTrue(torch.isfinite(stats['matrix']).all())
    def test_frozen_teacher_target(self):
        stats=dict(mean=torch.zeros(4),matrix=torch.eye(4),projection=torch.eye(4)*.2)
        model=torch.nn.Linear(4,4)
        x=torch.randn(2,3,4,requires_grad=True)
        def forward(model,xt,t,y,layers):
            self.assertTrue(torch.allclose(t,torch.full_like(t,.9)))
            return xt,{2:xt,11:model(xt)}
        with patch.object(m,'load_teacher',return_value=model),patch.object(m.s.guide,'forward_features',side_effect=forward):
            teacher=m.SelfTeacher(stats,'cpu');target=teacher(x,torch.zeros(2,dtype=torch.long),torch.zeros_like(x))
            self.assertFalse(target.requires_grad)
            self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
            self.assertEqual(target.shape,x.shape)
    def test_loss_window_labels_and_gradient(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.y_embedder=torch.nn.Module();self.y_embedder.embedding_table=torch.nn.Embedding(366,4)
                self.h=torch.nn.Parameter(torch.randn(4,3,4))
        model=Model();seen=[]
        def forward(model,x,t,y,layers):
            model.y_embedder.embedding_table(torch.full_like(y,365))
            return x*model.h.mean(),{8:model.h}
        def teacher(x,y,noise):seen.append(y);return torch.ones(len(x),3,4)
        def objective(h,target):return {8:h[8].square().mean()}
        x=torch.randn(4,4,2,2);y=torch.arange(4)
        with patch.object(m.s.guide,'forward_features',side_effect=forward):
            fm,aux=m.loss(model,objective,teacher,x,y,None,'full',0,t=torch.tensor([.1,.2,.5,.9]),noise=torch.zeros_like(x))
            torch.testing.assert_close(aux,.25*model.h[:2].square().mean())
            self.assertEqual(seen[0].tolist(),[365,365]);(fm+aux).backward();self.assertIsNotNone(model.h.grad)
            _,aux=m.loss(model,objective,teacher,x,y,None,'full',0,t=torch.ones(4),noise=torch.zeros_like(x))
            self.assertEqual(float(aux),0);self.assertEqual(len(seen),1)

if __name__=='__main__':unittest.main()
