import copy
import json
import unittest
from unittest.mock import patch
import numpy as np
import torch
from scripts.places365_official_sit import core_content_followup as mod
from tests.test_observe_core_models import ObserveTests,Teacher

class ContentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(31)
    def test_panel_original_split(self):
        a=ObserveTests().arrays();p=mod.panel_rows(a,mod.split_rows(a,classes=3),3)
        self.assertEqual((len(p['fit']),len(p['test'])),(48,12))
        self.assertFalse(set(p['fit']//2)&set(p['test']//2))
        for ids in p.values():self.assertTrue(np.all(ids%2==0))
    def test_rotate_preserves_class_and_moves_image(self):
        y=torch.arange(3).repeat_interleave(4);order=mod.within_class_rotate(y)
        self.assertTrue(torch.equal(y,y[order]));self.assertTrue((order!=torch.arange(12)).all())
    def test_class_only_ties_and_pair_null(self):
        labels=torch.arange(3).repeat_interleave(4)
        means=torch.randn(3,4,5);template=means[labels];target=template+torch.randn_like(template)
        r=mod.readout_scores(template,target,template,labels)
        self.assertAlmostEqual(r['same_class_retrieval'],.25)
        self.assertAlmostEqual(r['pair_difference_mse'],r['pair_difference_zero_null'])
        self.assertEqual(r['pair_difference_cosine'],0.)
    def test_exact_content_retrieval(self):
        labels=torch.arange(3).repeat_interleave(4);target=torch.randn(12,4,5)
        r=mod.readout_scores(target,target,torch.zeros_like(target),labels)
        self.assertEqual(r['same_class_retrieval'],1.)
        self.assertEqual(r['pair_difference_mse'],0.)
    def test_train_only_mean(self):
        y=torch.arange(3).repeat_interleave(4);x=torch.randn(12,4,5);z=torch.randn(12,4,6)
        test=torch.randn(12,4,6)
        r=mod.content_readout(x,z,x,test,y,y,3)
        expected=mod.class_means(torch.nn.functional.normalize(z,dim=-1),y,3)[y]
        self.assertAlmostEqual(r['class_mean_only']['mse'],float((expected-torch.nn.functional.normalize(test,dim=-1)).square().mean()),places=7)
    def test_eval_points_at_retained(self):
        from types import SimpleNamespace
        with patch.object(mod,'prior_contract',return_value=(1,2,3,4,5,{})) as mocked:
            mod.evaluation_contract(SimpleNamespace(root=mod.ROOT), 'repa')
            args=mocked.call_args.args[0]
            self.assertEqual(args.run_key,'places365_core_weights_v1');self.assertEqual(args.samples,10000)
    def test_real_cpu_path(self):self.real_path('cpu')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_real_cuda_path(self):self.real_path('cuda')
    def real_path(self,device):
        helper=ObserveTests();a=helper.arrays();p=mod.panel_rows(a,mod.split_rows(a,classes=3),3)
        device=torch.device(device);teacher=Teacher().to(device);model=helper.model(device)
        before=copy.deepcopy(model.state_dict())
        td=mod.collect_tokens(teacher,a,p,device)
        labels={k:torch.tensor(a['labels'][v]).long() for k,v in p.items()}
        for condition in ('conditional','unconditional'):
            fs=mod.collect_tokens(model,a,p,device,.5,condition,layers=(0,2,3),classes=3)
            for k in (0,2,3):
                r=mod.content_readout(fs['fit'][k],td['fit']['teacher'],fs['test'][k],td['test']['teacher'],labels['fit'],labels['test'],3)
                json.dumps(r,allow_nan=False)
                self.assertEqual(len(r['matched']['mse_per_image']),12)
        for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))

if __name__=='__main__':unittest.main()
