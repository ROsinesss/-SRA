"""Real12-block source/Adam mapping tests, no large checkpoint required.

The tiny fixture takes two actual updates then relabels counters50000 solely
to test warm-fork mechanics; it is not a claimed50K trained model or FID run.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tarfile
import unittest

import torch

from experiments.sra_warm50k_1k import source50k as source

ROOT = Path(__file__).resolve().parents[1]


class MatureSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        source.fast.seed_all(87)
        old = source.legacy_model('cpu', hidden=16, size=4, classes=365, heads=2)
        with torch.no_grad():
            for block in old.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            old.final_layer.linear.weight.normal_(std=.02)
        old.eval()
        opt = torch.optim.AdamW(old.parameters(), lr=2e-5, weight_decay=0.)
        x = torch.randn(3,4,4,4)
        t = torch.tensor([.1,.5,.9])
        y = torch.tensor([0,140,365])
        target = torch.randn_like(x)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(old(x,t,y)[0][:,:4],target).backward()
            opt.step()
        payload = copy.deepcopy(dict(step=50000,model=old.state_dict(),opt=opt.state_dict(),
            args=dict(loss_type='baseline',num_classes=365,lr=2e-5)))
        for value in payload['opt']['state'].values():
            value['step'].fill_(50000)
        opt.load_state_dict(copy.deepcopy(payload['opt']))
        source.fast.seed_all(12345)
        native = source.base.make_model('cpu',hidden=16,size=4,classes=365,heads=2,depth=12)
        return old,opt,native,payload,(x,t,y,target)

    def equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a,b))
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for key in a:self.equal(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.equal(x,y)
        else:self.assertEqual(a,b)

    def test_per_patch_selection_not_first_half_and_gradient_roundtrip(self):
        value = torch.arange(32*7,dtype=torch.float32).reshape(32,7)
        mapped = source.velocity_rows(value,'final_layer.linear.weight')
        self.assertTrue(torch.equal(mapped,value.reshape(4,8,7)[:,:4].reshape(16,7)))
        self.assertFalse(torch.equal(mapped,value[:16]))
        restored = source.expand_velocity(mapped,value.shape)
        self.assertTrue(torch.equal(source.velocity_rows(restored,'final_layer.linear.weight'),mapped))
        self.assertEqual(float(restored.reshape(4,8,7)[:,4:].abs().sum()),0.)
        with self.assertRaises(ValueError):source.velocity_rows(torch.ones(16),'final_layer.linear.bias')

    def test_full_named_state_and_adam_mapping_preserves_source_and_embeddings(self):
        old,_,native,payload,_ = self.fixture()
        before = copy.deepcopy(payload)
        head = copy.deepcopy(native.ap_head.state_dict())
        opt, receipt = source.map_model_and_optimizer(old,native,payload)
        self.equal(payload,before)
        self.equal(head,native.ap_head.state_dict())
        self.assertEqual(len(opt.param_groups),2)
        self.assertEqual(receipt['head_adam_states'],0)
        self.assertEqual(receipt['inherited_adam_step_min'],50000)
        self.assertEqual(receipt['inherited_adam_step_max'],50000)
        self.assertEqual(receipt['copied_fixed_buffer_parameters'],['pos_embed'])
        self.assertFalse(any(p is native.pos_embed for g in opt.param_groups for p in g['params']))
        for name,value in old.state_dict().items():
            self.assertTrue(torch.equal(native.state_dict()[name],source.velocity_rows(value,name)),name)
        self.assertTrue(torch.equal(old.y_embedder.embedding_table.weight,native.y_embedder.embedding_table.weight))
        self.assertEqual(native.y_embedder.embedding_table.weight.shape[0],366)
        for name,param in native.named_parameters():
            if name.startswith('ap_head.'):
                self.assertNotIn(param,opt.state)
        old_params = dict(old.named_parameters())
        group = payload['opt']['param_groups'][0]
        native_params = dict(native.named_parameters())
        for (name,_),identifier in zip(old_params.items(),group['params']):
            if identifier not in payload['opt']['state']:continue
            for field,value in payload['opt']['state'][identifier].items():
                expected = value if field=='step' else source.velocity_rows(value,name)
                self.assertTrue(torch.equal(opt.state[native_params[name]][field],expected),name+'/'+field)

    def test_true_forward_and_common_gradient_adam_continue_at50001(self):
        old,oldopt,native,payload,(x,t,y,target) = self.fixture()
        opt,_ = source.map_model_and_optimizer(old,native,payload)
        old.eval();native.eval()
        features = {}
        handles = [old.blocks[k].register_forward_hook(
            lambda module,args,output,k=k:features.__setitem__(k,output.detach())) for k in (2,7,10)]
        try:
            with torch.no_grad():
                expected = old(x,t,y)[0][:,:4]
                actual,_,labels = native(x,t,y,ad=3)
                source._difference(expected,actual,atol=1e-6,rtol=1e-5)
                self.assertTrue(torch.equal(labels,y))
                for k in (2,7,10):
                    _,hidden,_ = native(x,t,y,ad=k+1)
                    source._difference(features[k],hidden,atol=1e-6,rtol=1e-5)
        finally:
            for handle in handles:handle.remove()
        opt.zero_grad(set_to_none=True);oldopt.zero_grad(set_to_none=True)
        actual,_,_ = native(x,t,y,ad=3)
        torch.nn.functional.mse_loss(actual,target).backward()
        torch.nn.utils.clip_grad_norm_(native.parameters(),1.)
        old_named = dict(old.named_parameters())
        for name,param in native.named_parameters():
            if name.startswith('ap_head.'):
                self.assertIsNone(param.grad)
                continue
            if name == 'pos_embed':
                self.assertIsNone(param.grad)
                continue
            old_named[name].grad = None if param.grad is None else (
                source.expand_velocity(param.grad,old_named[name].shape) if name in source.FINAL_NAMES else param.grad.clone())
        opt.step();oldopt.step()
        for name,value in old.state_dict().items():
            source._difference(source.velocity_rows(value,name),native.state_dict()[name],atol=1e-7,rtol=1e-6)
        native_named = dict(native.named_parameters())
        for name,param in old.named_parameters():
            for field,value in oldopt.state.get(param,{}).items():
                expected = value if field=='step' else source.velocity_rows(value,name)
                other = opt.state[native_named[name]][field]
                if field=='step':self.assertEqual(float(other),50001.)
                torch.testing.assert_close(expected,other,atol=1e-8,rtol=1e-6)

    def test_missing_wrong_or_reset_adam_and_regularized_source_are_rejected(self):
        old,_,native,payload,_ = self.fixture()
        bad = []
        value = copy.deepcopy(payload);value['step']=49999;bad.append(value)
        value = copy.deepcopy(payload);value['args']['loss_type']='mcrr';bad.append(value)
        value = copy.deepcopy(payload);value['args']['disp']=True;bad.append(value)
        value = copy.deepcopy(payload);value['args']['num_classes']=1000;bad.append(value)
        value = copy.deepcopy(payload);value['opt']['param_groups'][0]['lr']=1e-4;bad.append(value)
        value = copy.deepcopy(payload);value['opt']['state']={};bad.append(value)
        value = copy.deepcopy(payload);next(iter(value['opt']['state'].values()))['step'].fill_(0);bad.append(value)
        value = copy.deepcopy(payload);first=next(iter(value['opt']['state']));del value['opt']['state'][first];bad.append(value)
        value = copy.deepcopy(payload);value['opt']['param_groups'][0]['params'][0]=value['opt']['param_groups'][0]['params'][1];bad.append(value)
        for value in bad:
            with self.assertRaises(ValueError):source.map_model_and_optimizer(old,native,value)

    def test_wrong_native_head_or_class_shape_has_no_positional_fallback(self):
        old,_,native,payload,_ = self.fixture()
        native.y_embedder.embedding_table = torch.nn.Embedding(365,16)
        with self.assertRaisesRegex(ValueError,'tensor mapping'):
            source.map_model_and_optimizer(old,native,payload)

    def test_source_expected_matches_actual_accepted_october17_receipt(self):
        archive = ROOT/'results/places365_anchored_mid50k_v1_2k_RESULTS.tar.gz'
        if not archive.is_file():self.skipTest('Optional actual returned evidence unavailable')
        with tarfile.open(archive) as source_archive:
            cfg = json.load(source_archive.extractfile('shared/PROTOCOL.json'))['protocol']
        expected = json.loads((source.HERE/'SOURCE_EXPECTED.json').read_bytes())
        self.assertEqual(expected['source_relative'],cfg['source'])
        self.assertEqual(expected['source_sha256'],cfg['source_sha256'])
        self.assertEqual(expected['metadata_sha256'],cfg['source_metadata_sha256'])
        self.assertEqual(expected['cache_labels_sha256'],cfg['data']['labels_sha256'])
        self.assertEqual(expected['cache_metadata_sha256'],cfg['data']['metadata_sha256'])

    def test_source_path_and_negative_parity_sensitivity(self):
        for name in ('../outside.pt','C:/outside.pt','a\\b.pt','a/./b'):
            with self.assertRaises(ValueError):source._safe(ROOT,name)
        with self.assertRaisesRegex(ValueError,'parity failed'):
            source._difference(torch.ones(4),torch.zeros(4))
        with self.assertRaisesRegex(ValueError,'shape/nonfinite'):
            source._difference(torch.ones(4),torch.full((4,),float('nan')))


if __name__=='__main__':unittest.main()
