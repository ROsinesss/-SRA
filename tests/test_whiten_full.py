import unittest
from unittest.mock import patch
import torch
from scripts.places365_official_sit import whiten_full as w
class WhiteningTests(unittest.TestCase):
    def test_evaluation_memory_handoff(self):
        calls=[]
        with patch.object(w.gc,'collect',side_effect=lambda:calls.append('gc')), patch.object(w.torch.cuda,'empty_cache',side_effect=lambda:calls.append('cuda')):
            w.release_training_memory()
        self.assertEqual(calls,['gc','cuda'])
    def setUp(self):torch.manual_seed(7);torch.set_num_threads(1)
    def test_zca_covariance(self):
        z=torch.randn(400,12,dtype=torch.float64)@torch.randn(12,12,dtype=torch.float64)+3
        stats=w.zca(len(z),z.sum(0),z.T@z,floor=1e-9)
        white=(z.float()-stats['mean'])@stats['matrix']
        torch.testing.assert_close(white.mean(0),torch.zeros(12),atol=1e-5,rtol=0)
        torch.testing.assert_close(white.T@white/len(z),torch.eye(12),atol=1e-4,rtol=1e-4)
    def test_singular_safe_full_dim(self):
        z=torch.randn(100,7);z=torch.cat((z,z[:,:1]),1).double()
        stats=w.zca(len(z),z.sum(0),z.T@z)
        self.assertEqual(stats['matrix'].shape,(8,8));self.assertGreater(stats['regularized_dimensions'],0)
        self.assertTrue(torch.isfinite(stats['matrix']).all())
    def test_teacher_frozen_and_context_restored(self):
        class Teacher(torch.nn.Module):
            def forward(self,x):return x*2
        stats=dict(mean=torch.ones(4),matrix=torch.eye(4)*3)
        wrapped=w.WhitenTeacher(Teacher(),stats,'cpu');x=torch.randn(2,3,4,requires_grad=True)
        out=wrapped(x);torch.testing.assert_close(out,(x*2-1)*3);self.assertFalse(out.requires_grad)
        original=w.serial.DinoTeacher
        with self.assertRaises(RuntimeError):
            with w.teacher_override(stats):
                self.assertIsNot(w.serial.DinoTeacher,original);raise RuntimeError('test')
        self.assertIs(w.serial.DinoTeacher,original)
    def test_head_gradient_with_whitened_target(self):
        head=w.serial.guide.MultiObjective((8,),dim=16,target_dim=16,hidden=32)
        hidden=torch.randn(2,16,16,requires_grad=True);z=torch.randn(40,16,dtype=torch.float64)
        stats=w.zca(len(z),z.sum(0),z.T@z)
        target=(torch.randn(2,16,16)-stats['mean'])@stats['matrix']
        loss=head({8:hidden},target)[8]*.5;loss.backward()
        self.assertTrue(torch.isfinite(hidden.grad).all());self.assertGreater(float(hidden.grad.norm()),0)
if __name__=='__main__':unittest.main()
