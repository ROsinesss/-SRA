import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from models.dit import DiT
from scripts.places365_official_sit import teacher_mechanism_serial as serial


class Teacher(nn.Module):
    def forward(self, rgb):
        return rgb.flatten(2).transpose(1,2)


def tiny(device='cpu'):
    model=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,
              num_heads=4,num_classes=3,learn_sigma=True).to(device)
    nn.init.normal_(model.final_layer.linear.weight,std=.02)
    for block in model.blocks: nn.init.normal_(block.adaLN_modulation[-1].weight,std=.02)
    return model


class SerialTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(13); torch.set_num_threads(1)

    def test_head_skip_rejects_missing_or_changed_matrix(self):
        from unittest.mock import Mock
        path=Mock(); matrix=path.with_suffix.return_value
        matrix.is_file.return_value=False
        with patch.object(serial.obs,'completed',return_value=True):
            self.assertFalse(serial.head_completed(path,'sig'))
            matrix.is_file.return_value=True
            path.read_text.return_value='{"covariance_digest":"expected"}'
            with patch.object(serial,'sha256',return_value='changed'):
                self.assertFalse(serial.head_completed(path,'sig'))
            with patch.object(serial,'sha256',return_value='expected'):
                self.assertTrue(serial.head_completed(path,'sig'))

    def test_content_transforms_preserve_rng_and_patch_multiset(self):
        x=torch.randn(3,16,8,requires_grad=True); rng=torch.get_rng_state().clone()
        shuffled=serial.transform_target(x,'shuffle',8)
        torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
        torch.testing.assert_close(shuffled.sort(dim=1).values,x.detach().sort(dim=1).values)
        self.assertFalse(shuffled.requires_grad)
        self.assertFalse(torch.equal(shuffled,x))
        torch.testing.assert_close(shuffled,serial.transform_target(x,'shuffle',8),rtol=0,atol=0)
        self.assertFalse(torch.equal(shuffled,serial.transform_target(x,'shuffle',9)))
        mean=serial.transform_target(x,'mean',8)
        torch.testing.assert_close(mean,x.detach().mean(1,keepdim=True).expand_as(x))

    def test_real_training_cpu(self): self.training('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_real_training_cuda(self): self.training('cuda')

    def training(self,device):
        model=tiny(device); objective=serial.guide.MultiObjective((8,),32,3,16).to(device)
        teacher=Teacher().to(device); x=torch.randn(2,4,8,8,device=device)
        rgb=torch.randn(2,3,4,4,device=device); y=torch.tensor([0,1],device=device)
        params=list(model.parameters())+list(objective.parameters())
        opt=torch.optim.AdamW(params,lr=1e-3)
        for arm in serial.ARMS:
            opt.zero_grad(set_to_none=True)
            fm,aux=serial.train_loss(model,objective,teacher,x,y,rgb,arm,0)
            self.assertTrue(torch.isfinite(fm+aux)); (fm+aux).backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()))
            if arm in ('baseline','stop'):
                self.assertTrue(all(p.grad is None for p in objective.parameters()))
            else:
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in objective.parameters()))
            opt.step()
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))

    def test_full_state_fork_and_exact_next_step(self):
        model=tiny(); head=serial.guide.MultiObjective((8,),32,3,16)
        opt=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=1e-3)
        sampler=serial.base.legacy.ShuffledMemmapSampler(12,0)
        x=torch.randn(12,4,8,8); rgb=torch.randn(12,3,4,4); y=torch.arange(12)%3
        def update():
            ids=sampler.next_indices(2); opt.zero_grad(set_to_none=True)
            fm,aux=serial.train_loss(model,head,Teacher(),x[ids],y[ids],rgb[ids],'full',1)
            (fm+aux).backward(); opt.step(); return ids, float(fm.detach())
        update(); snapshot=copy.deepcopy(serial.state_dict(model,head,opt,sampler,1,'sig'))
        ids,loss=update(); expected=copy.deepcopy(model.state_dict())
        self.assertEqual(serial.restore(copy.deepcopy(snapshot),model,head,opt,sampler),1)
        ids2,loss2=update(); np.testing.assert_array_equal(ids,ids2); self.assertEqual(loss,loss2)
        for name,value in model.state_dict().items(): torch.testing.assert_close(value,expected[name],rtol=0,atol=0)

    def test_tail_counterfactual_preserves_parameters_and_hooks(self):
        model=tiny().eval().requires_grad_(False); original=copy.deepcopy(model.state_dict())
        x=torch.randn(2,4,8,8); t=torch.full((2,),.5); y=torch.tensor([0,1])
        actual=serial.tv.batch_covariances(model,x,t,y,[1,2],probes=2)
        with serial.bypass_tail(model):
            direct=serial.tv.batch_covariances(model,x,t,y,[1,2],probes=2)
        after=serial.tv.batch_covariances(model,x,t,y,[1,2],probes=2)
        self.assertGreater(float(direct.abs().sum()),0)
        self.assertFalse(torch.equal(actual,direct)); torch.testing.assert_close(actual,after)
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,original[k],atol=0,rtol=0)
        with self.assertRaises(RuntimeError):
            with serial.bypass_tail(model): raise RuntimeError('test')
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))

    def test_matched_noise_rng_across_arms(self):
        model=tiny(); head=serial.guide.MultiObjective((8,),32,3,16)
        x=torch.randn(2,4,8,8); y=torch.tensor([0,1]); rgb=torch.randn(2,3,4,4)
        before=serial.base.legacy.capture_rng_state(); states=[]; flows=[]
        for arm in serial.ARMS:
            serial.base.legacy.restore_rng_state(before)
            fm,_=serial.train_loss(model,head,Teacher(),x,y,rgb,arm,0)
            states.append(torch.get_rng_state()); flows.append(float(fm.detach()))
        self.assertTrue(all(torch.equal(states[0],s) for s in states))
        self.assertTrue(all(f==flows[0] for f in flows))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_disk_training_branch_readout_and_skip(self):
        # Real train/save/load/readout orchestration with tiny SiT and synthetic data.
        # Only offline asset loaders / model dimensions are substituted.
        rng=np.random.default_rng(7)
        arrays=dict(latents=rng.normal(size=(32,4,8,8)).astype('float32'),
                    rgb=rng.normal(size=(32,3,4,4)).astype('float32'),labels=np.repeat(np.arange(4),8))
        panel=dict(fit=np.array([c*8+j for c in range(4) for j in range(4)]),
                   test=np.array([c*8+j for c in range(4) for j in range(4,8)]))
        split=dict(train=panel['fit'],valid=panel['test'])
        def model_loader(device):
            m=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,
                  num_heads=4,num_classes=365,learn_sigma=True).to(device)
            nn.init.normal_(m.final_layer.linear.weight,std=.02)
            return m
        real_head=serial.guide.MultiObjective
        cfg=dict(steps=2,fork_step=1,accum=1,smoke=True)
        inputs=(arrays,panel,None,None,None,None,cfg)
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(serial,'build_model',side_effect=model_loader), \
             patch.object(serial,'DinoTeacher',side_effect=lambda *args: Teacher().cuda()), \
             patch.object(serial.guide,'MultiObjective',side_effect=lambda layers: real_head(layers,32,3,16)), \
             patch.object(serial.base,'split_rows',return_value=split), \
             patch.object(serial.base.legacy,'load_init_checkpoint',return_value=dict(missing_keys=['y_embedder.embedding_table.weight'],unexpected_keys=[])):
            run=Path(folder)
            for arm in serial.ARMS:
                serial.train(run,arm,inputs)
                serial.checked_training(run,arm)
            fork=torch.load(run/'train/full/fork.pt',map_location='cpu',weights_only=False)
            self.assertEqual(fork['step'],1)
            self.assertIn('opt',fork); self.assertIn('rng',fork)
            serial.train(run,'stop',inputs)  # Verified skip, no checkpoint mutation.
            serial.readout(run,'full_mid',inputs)
            serial.readout(run,'stop',inputs)
            self.assertTrue((run/'readout/stop/t0.5_conditional.DONE.json').is_file())


if __name__=='__main__': unittest.main()
