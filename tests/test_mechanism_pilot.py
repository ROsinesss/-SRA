import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from models.dit import DiT
from scripts.places365_official_sit.mechanism_pilot import (
    ARMS, COEFF, Objective, split_rows, losses, diagnose, ridge_probe, grad_stats, probe)
from scripts.places365_official_sit import train_places365_finetune_cached_latents as legacy
from scripts.places365_official_sit.run_mechanism_pilot import check_archive, safe_file, finish_arm
from scripts.places365_official_sit.geometry_pilot import atomic_json, sha256


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('z', torch.randn(1,16,24))
    def forward(self, rgb):
        return self.z.expand(len(rgb), -1, -1)


class MechanismTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def model(self):
        m = DiT(input_size=8, patch_size=2, in_channels=4, hidden_size=32,
                depth=2, num_heads=4, num_classes=3, learn_sigma=True)
        # Nonzero output and gates exercise prefix gradients, unlike zero-init output.
        nn.init.normal_(m.final_layer.linear.weight, std=.02)
        return m

    def test_split_original_not_flip(self):
        a = dict(labels=np.repeat(np.repeat(np.arange(3),64),2), source_rows=np.arange(384))
        s = split_rows(a, classes=3)
        self.assertEqual(len(s['train']),3*56*2)
        self.assertFalse(set(s['train']//2)&set(s['valid']//2))
        self.assertTrue(set(s['probe_train']) <= set(s['train']))
        self.assertTrue(set(s['probe_valid']) <= set(s['valid']))
        a['source_rows'][1] = 20
        with self.assertRaises(ValueError): split_rows(a,classes=3)

    def test_all_arms_real_sit_update_and_frozen(self):
        for arm in ARMS:
            m, teacher = self.model(), Teacher()
            o = Objective(arm,32,24,40)
            if arm == 'head_only': m.requires_grad_(False)
            before = copy.deepcopy(m.state_dict())
            params = [p for p in list(m.parameters())+list(o.parameters()) if p.requires_grad]
            opt = torch.optim.AdamW(params,lr=1e-3)
            fm,aux,h = losses(m,o,teacher,torch.randn(4,4,8,8),torch.tensor([0,1,2,0]),torch.zeros(4,8,8,3),0)
            total = COEFF[arm]*aux if arm=='head_only' else fm+COEFF[arm]*aux
            total.backward(); opt.step()
            self.assertTrue(torch.isfinite(total))
            changed = any(not torch.equal(before[k],v) for k,v in m.state_dict().items())
            self.assertEqual(changed,arm!='head_only')
            if arm.startswith('repa') or arm=='head_only':
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in o.parameters()))
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_diagnostic_preserves_rng_and_mcrr_buffers(self):
        m,o = self.model(),Objective('mcrr',32,24,40)
        o(torch.randn(4,16,32))
        state = copy.deepcopy(o.state_dict())
        arrays = dict(latents=np.random.default_rng(1).normal(size=(8,4,8,8)).astype('float32'),
                      labels=np.arange(8)%3,rgb=np.zeros((8,8,8,3),np.uint8))
        rng = torch.get_rng_state().clone()
        rows = diagnose(m,o,None,arrays,np.arange(8),0,torch.device('cpu'))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(m.training)
        for k,v in state.items(): self.assertTrue(torch.equal(v,o.state_dict()[k]),k)
        self.assertEqual(len(rows),3)
        self.assertTrue(all(np.isfinite(r['shared_prefix_gradients']['dot']) for r in rows))
        self.assertTrue(all(p.grad is None for p in m.parameters()))

    def test_gradient_sign_and_zero(self):
        x = nn.Parameter(torch.tensor([1.,2.]))
        s = grad_stats(x.square().sum(), -x.square().sum(), [x], .5)
        self.assertAlmostEqual(s['cosine'],-1)
        self.assertAlmostEqual(s['ratio'],.5)
        s = grad_stats(x.square().sum(), x.sum()*0, [x],1)
        self.assertIsNone(s['cosine'])

    def test_ridge_heldout_targets_do_not_fit(self):
        x,q = torch.randn(40,4),torch.randn(20,4)
        w = torch.randn(4,3)
        y,z = x@w,q@w
        a = ridge_probe(x,y,q,z,.0001)
        b = ridge_probe(x,y,q,z*10,.0001)
        self.assertEqual(a['train'],b['train'])
        self.assertGreater(a['heldout']['cosine'],.999)

    def test_cleanup_boundary(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tmp') as d:
            root=Path(d)/'run'; root.mkdir()
            outside=Path(d)/'outside.pt';outside.write_bytes(b'x')
            with self.assertRaises(ValueError):safe_file(root,outside)
            with self.assertRaises(ValueError):safe_file(root,root)

    def test_probe_pipeline_real_tiny_model(self):
        m,t = self.model(),Teacher()
        a = dict(latents=np.random.default_rng(4).normal(size=(16,4,8,8)).astype('float32'),
                 labels=np.arange(16)%3, rgb=np.zeros((16,8,8,3),np.uint8))
        r = probe(m,t,a,dict(probe_train=np.arange(8),probe_valid=np.arange(8,16)),0,torch.device('cpu'))
        self.assertEqual(len(r),3)
        self.assertTrue(all(np.isfinite(x['heldout']['mse']) for x in r))

    def test_cleanup_interruption_recovery(self):
        import tarfile
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tmp') as d:
            root=Path(d); run=root/'results'/'run'; tr=run/'train'/'head_only'; tr.mkdir(parents=True)
            atomic_json(tr/'TRAIN_DONE.json',dict(done=True))
            (tr/'latest.pt').write_bytes(b'weights')
            # Simulate receipt established and first payload already deleted.
            archive=run/'head_only_evidence.tar.gz'
            name=str((tr/'TRAIN_DONE.json').relative_to(root)).replace('\\','/')
            with tarfile.open(archive,'w:gz') as tar:tar.add(tr/'TRAIN_DONE.json',arcname=name)
            stat=(tr/'latest.pt').stat()
            atomic_json(run/'head_only_CLEANUP_PENDING.json',dict(archive=archive.name,archive_digest=sha256(archive),
                files={name:sha256(tr/'TRAIN_DONE.json')}, cleanup=[dict(path=str((tr/'latest.pt').relative_to(root)),
                bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)]))
            (tr/'latest.pt').unlink()
            finish_arm(root,run,'head_only')
            self.assertEqual(json.loads((run/'head_only_COMPLETE.json').read_text())['status'],'RESULTS_ONLY')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_real_sit_six_objectives(self):
        for arm in ARMS:
            m,o,t=self.model().cuda(),Objective(arm,32,24,40).cuda(),Teacher().cuda()
            if arm=='head_only':m.requires_grad_(False)
            fm,aux,_=losses(m,o,t,torch.randn(4,4,8,8,device='cuda'),torch.tensor([0,1,2,0],device='cuda'),
                            torch.zeros(4,8,8,3,device='cuda'),0)
            loss=COEFF[arm]*aux if arm=='head_only' else fm+COEFF[arm]*aux
            loss.backward()
            self.assertTrue(torch.isfinite(loss))


if __name__=='__main__':unittest.main()
