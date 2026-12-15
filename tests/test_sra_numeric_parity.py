import copy
import unittest
from unittest.mock import patch
import torch
from experiments.sra_numeric_parity import parity as p


class NumericParityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)

    def test_pinned_official_sources_load_without_train_import(self):
        loss,sit,ema,origin=p.upstream()
        self.assertEqual(origin['commit'],'1723f85069408f6df7d11db35549575c97bfa5b2')
        self.assertTrue(callable(loss.SRALoss) and callable(sit.SiT) and callable(ema))

    def test_output_mapping_is_per_patch_and_roundtrips(self):
        a=torch.arange(32*5).reshape(32,5).float()
        selected=p.velocity_rows(a,8)
        self.assertTrue(torch.equal(selected.reshape(4,4,5),a.reshape(4,8,5)[:,:4]))
        self.assertFalse(torch.equal(selected,a[:16]))
        expanded=p.expand_velocity(selected,8)
        torch.testing.assert_close(p.velocity_rows(expanded,8),selected,atol=0,rtol=0)
        self.assertEqual(float(expanded.reshape(4,8,5)[:,4:].abs().sum()),0.)

    def test_checker_rejects_none_shape_nan_and_real_discrepancy(self):
        c=p.Checks()
        c.tensor('none',None,torch.zeros(1))
        c.tensor('shape',torch.ones(2),torch.ones(3))
        c.tensor('nan',torch.tensor([float('nan')]),torch.zeros(1))
        c.tensor('different',torch.zeros(3),torch.ones(3))
        self.assertEqual(c.result()['failed'],4)

    def test_ema_probe_rejects_deleted_update_despite_tiny_training_innovation(self):
        _,sit,ema,_=p.upstream()
        self.assertEqual(p.ema_probe(sit,ema)['status'],'MATCH')
        with patch.object(p.legacy,'update_teacher',lambda *args,**kwargs:None):
            self.assertEqual(p.ema_probe(sit,ema)['status'],'MISMATCH')

    def test_original_and_legacy_recipe_real_twelve_block_paths(self):
        for recipe in (dict(name='official',lr=1e-4,clip=1.),dict(name='legacy',lr=2e-5,clip=None)):
            result=p.run_case(recipe=recipe,rounds=2,negative_controls=recipe['name']=='official')
            self.assertEqual(result['status'],'MATCH',result)
            self.assertTrue(all(r['checks']>500 and r['teacher_gradients_absent'] for r in result['rounds']))
            for row in result['negative_controls']:
                self.assertTrue(row['detected'],row)


if __name__=='__main__':
    unittest.main()
