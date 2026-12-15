from __future__ import annotations
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from models.dit import DiT
from scripts.places365_official_sit.geometry_pilot import Auxiliary, balanced_rows, local_pair_mask, signature, sha256, load_paired
from scripts.places365_official_sit.train_places365_geometry_pilot import optimization_step, checkpoint, validate_existing
from scripts.places365_official_sit import train_places365_finetune_cached_latents as legacy
from scripts.places365_official_sit.run_places365_geometry_pilot import export_sampling_weights


class FakeTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('tokens', torch.randn(2, 16, 24))

    def forward(self, rgb):
        return self.tokens[:len(rgb)]


class GeometryPilotTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)

    def tiny(self):
        return DiT(input_size=8, patch_size=2, in_channels=4, hidden_size=32,
                   depth=2, num_heads=4, num_classes=3, learn_sigma=True)

    def test_sampling_export_cannot_silently_select_ema(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d)/'checkpoint.pt', Path(d)/'sampling.pt'
            torch.save({'model': {'w': torch.ones(2)}, 'ema': {'w': torch.zeros(2)}}, src)
            for kind, wanted in [('model', torch.ones(2)), ('ema', torch.zeros(2))]:
                export_sampling_weights(src, dst, kind)
                payload = torch.load(dst, weights_only=True)
                self.assertEqual(list(payload), ['model'])
                self.assertTrue(torch.equal(legacy.select_state_dict(payload)['w'], wanted))

    def test_balanced_original_selection_keeps_flip_pairs(self):
        labels = np.repeat(np.repeat(np.arange(3), 5), 2)
        ids, rows = balanced_rows(labels, 2, 2, 10, num_classes=3)
        self.assertEqual(len(ids), 6)
        self.assertTrue(np.all(rows[1::2] == rows[::2]+1))
        np.testing.assert_array_equal(np.bincount(labels[rows]), [4, 4, 4])
        self.assertEqual(len(set(ids)), 6)
        with self.assertRaises(ValueError):
            balanced_rows(labels, 2, 6, 10, num_classes=3)

    def test_local_pairs_no_self_and_exact_neighbours(self):
        m = local_pair_mask(16)
        self.assertEqual(m.sum().item(), 480)
        self.assertFalse(m.diagonal().any())

    def test_relations_are_scale_invariant_and_target_detached(self):
        h = torch.randn(2, 16, 12, requires_grad=True)
        t = torch.randn(2, 16, 24, requires_grad=True)
        aux = Auxiliary('relation', side=4)
        self.assertTrue(torch.allclose(aux(h, t), aux(3*h, 2*t), atol=1e-6))
        loss = aux(h, t)
        loss.backward()
        self.assertGreater(h.grad.abs().sum().item(), 0)
        self.assertIsNone(t.grad)
        self.assertAlmostEqual(aux(h.detach(), h.detach()).item(), 0, places=6)

    def test_repa_matches_negative_cosine(self):
        aux = Auxiliary('repa', student_dim=12, teacher_dim=24, projector_dim=20, side=4)
        x, y = torch.randn(2, 16, 12), torch.randn(2, 16, 24)
        expected = -torch.nn.functional.cosine_similarity(aux.projector(x), y, dim=-1).mean()
        self.assertTrue(torch.allclose(aux(x, y), expected))

    def test_shuffle_changes_correspondence(self):
        x = torch.randn(2, 16, 8)
        self.assertGreater(Auxiliary('relation_shuffle', side=4)(x, x).item(), 0.01)
        with self.assertRaises(ValueError):
            Auxiliary('relation_shuffle', side=4)(x[:1], x[:1])

    def test_real_tiny_sit_backward_all_arms(self):
        for method in ('baseline', 'repa', 'relation', 'relation_shuffle', 'latent_relation'):
            model = self.tiny()
            aux = Auxiliary(method, student_dim=32, teacher_dim=24, projector_dim=40, side=4)
            teacher = None if method in ('baseline', 'latent_relation') else FakeTeacher()
            values = optimization_step(model, aux, teacher, torch.randn(2,4,8,8), torch.tensor([0,1]),
                torch.zeros(2,16,16,3), 0, .5, 1, 'none', measure=True)
            self.assertTrue(np.isfinite(values['total']), method)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
            if method == 'repa':
                self.assertTrue(any(p.grad is not None for p in aux.parameters()))

    def test_resume_preserves_optimizer_aux_rng_sampler(self):
        model, teacher = self.tiny(), FakeTeacher()
        aux = Auxiliary('repa', student_dim=32, teacher_dim=24, projector_dim=40, side=4)
        ema = copy.deepcopy(model)
        opt = torch.optim.AdamW(list(model.parameters())+list(aux.parameters()), lr=1e-3)
        sampler = legacy.ShuffledMemmapSampler(10, 0)
        x, y, rgb = torch.randn(2,4,8,8), torch.tensor([0,1]), torch.zeros(2,16,16,3)
        def step(m, a, o):
            o.zero_grad()
            optimization_step(m,a,teacher,x,y,rgb,0,.5,1,'none')
            o.step()
        step(model,aux,opt)
        sampler.next_indices(2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'checkpoint.pt'
            checkpoint(path,model,ema,aux,opt,sampler,SimpleNamespace(seed=0,method='repa'),{'test':1},1)
            expected_idx = sampler.next_indices(2)
            step(model,aux,opt)
            m2 = self.tiny()
            a2 = Auxiliary('repa',student_dim=32,teacher_dim=24,projector_dim=40,side=4)
            o2 = torch.optim.AdamW(list(m2.parameters())+list(a2.parameters()),lr=1e-3)
            saved = torch.load(path,weights_only=False)
            m2.load_state_dict(saved['model']); a2.load_state_dict(saved['auxiliary'])
            o2.load_state_dict(saved['opt'])
            s2 = legacy.ShuffledMemmapSampler(10,0)
            s2.load_state_dict(saved['sampler_state'])
            legacy.restore_rng_state(saved['rng_state'])
            np.testing.assert_array_equal(expected_idx,s2.next_indices(2))
            step(m2,a2,o2)
            for a,b in zip(list(model.parameters())+list(aux.parameters()),list(m2.parameters())+list(a2.parameters())):
                self.assertTrue(torch.equal(a,b))
            self.assertEqual(saved['config_signature'], signature({'test':1}))

    def test_precheck_rejects_stale_metadata_and_final(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out/'run_metadata.json').write_text(json.dumps({'config_signature':'old'}))
            with self.assertRaisesRegex(ValueError, 'Configuration changed'):
                validate_existing(out, 'new', 10000)
            torch.save({'config_signature':'old','step':2},out/'checkpoint_final.pt')
            with self.assertRaisesRegex(ValueError, 'Final checkpoint'):
                validate_existing(out,'old',10000)

    def test_cache_detects_same_size_content_change(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, value in dict(rgb=np.zeros((2,256,256,3),np.uint8),
                                    latents=np.zeros((2,4,32,32),np.float16),
                                    labels=np.array([0,1]),source_rows=np.array([0,1])).items():
                np.save(root/(name+'.npy'),value)
            records = {p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in root.glob('*.npy')}
            (root/'DONE.json').write_text(json.dumps(dict(num_rows=2,files=records)))
            load_paired(root,verify_hashes=True)
            a = np.load(root/'rgb.npy',mmap_mode='r+')
            a[0,0,0,0] = 1
            a.flush()
            del a
            with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):
                load_paired(root,verify_hashes=True)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_tiny_forward_backward(self):
        for precision in ('none','bf16'):
            if precision == 'bf16' and not torch.cuda.is_bf16_supported():
                continue
            model = self.tiny().cuda()
            aux = Auxiliary('repa',student_dim=32,teacher_dim=24,projector_dim=40,side=4).cuda()
            teacher = FakeTeacher().cuda()
            stats = optimization_step(model,aux,teacher,torch.randn(2,4,8,8,device='cuda'),
                torch.tensor([0,1],device='cuda'),torch.zeros(2,16,16,3,device='cuda'),
                0,.5,1,precision,measure=True)
            self.assertTrue(np.isfinite(stats['total']))


if __name__ == '__main__':
    unittest.main()
