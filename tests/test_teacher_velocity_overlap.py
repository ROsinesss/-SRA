import copy
import unittest
import numpy as np
import torch
from torch import nn
from models.dit import DiT
from scripts.places365_official_sit import teacher_velocity_overlap as tv


class LinearModel(nn.Module):
    def __init__(self):
        super().__init__();self.blocks=nn.ModuleList([nn.Identity() for _ in range(9)])
        self.register_buffer('weights',torch.tensor([1.,2.,3.,4.]))
    def forward(self,x,t,y):
        h=x.flatten(2).transpose(1,2)
        for block in self.blocks:h=block(h)
        return (h*self.weights).transpose(1,2).reshape_as(x),None


class OverlapTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42);torch.set_num_threads(1)

    def test_known_jacobian_and_batch_invariance(self):
        model=LinearModel().eval();x=torch.randn(2,4,1,1);t=torch.ones(2);y=torch.zeros(2,dtype=torch.long)
        c=tv.batch_covariances(model,x,t,y,[4,5],probes=4)
        expected=torch.tensor([1.,4.,9.,16.],dtype=torch.float64)/4
        for row in c:torch.testing.assert_close(row.diag(),expected)
        for i in range(2):
            single=tv.batch_covariances(model,x[i:i+1],t[i:i+1],y[i:i+1],[4+i],probes=4)
            torch.testing.assert_close(c[i],single[0])
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))

    def test_subspace_geometry_and_heldout_energy(self):
        c=torch.diag(torch.tensor([1.,2.,3.,4.],dtype=torch.float64))
        q=torch.eye(4,dtype=torch.float64).flip(1)
        result=tv.compare_subspaces(c,c,[c,c],q,ranks=(1,2),seeds=(8100,8101,8102))
        self.assertAlmostEqual(result['ranks']['2']['teacher_velocity_overlap']['mean_squared_cosine'],1.)
        self.assertAlmostEqual(result['ranks']['2']['teacher_heldout_energy'],.7)
        self.assertAlmostEqual(tv.overlap(torch.eye(4)[:,:2],torch.eye(4)[:,2:])['mean_squared_cosine'],0.)
        self.assertAlmostEqual(result['ranks']['1']['velocity_fit_split_stability']['mean_squared_cosine'],1.)

    def test_real_sit_cpu(self):self.real('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_real_sit_cuda(self):self.real('cuda')

    def real(self,device):
        model=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,num_heads=4,num_classes=3,learn_sigma=True).to(device)
        nn.init.normal_(model.final_layer.linear.weight,std=.02)
        for block in model.blocks:nn.init.normal_(block.adaLN_modulation[-1].weight,std=.02)
        model.eval().requires_grad_(False);state=copy.deepcopy(model.state_dict())
        x=torch.randn(2,4,8,8,device=device);t=torch.full((2,),.5,device=device)
        c=tv.batch_covariances(model,x,t,torch.tensor([0,3],device=device),[2,7],probes=2)
        self.assertEqual(tuple(c.shape),(2,32,32));self.assertTrue(torch.isfinite(c).all())
        vals,q=tv.eigenbasis(c.mean(0));self.assertGreater(float(vals[0]),0.)
        out=tv.compare_subspaces(c.mean(0),c[0],[c[0],c[1]],q,ranks=(2,4),seeds=(8100,8101))
        self.assertTrue(0<=out['ranks']['4']['velocity_heldout_energy']<=1.00001)
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))
        for k,v in model.state_dict().items():torch.testing.assert_close(v,state[k],atol=0,rtol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__=='__main__':unittest.main()
