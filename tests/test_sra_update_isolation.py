import unittest
from unittest.mock import patch
import torch
from experiments.sra_update_isolation import isolation as i


class IsolationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_common_state_copy_includes_position_and_head(self):
        _,sit,_,_=i.p.upstream()
        ro,ot,local,lt,head,_=i.p.build_pair(sit,'cpu')
        source=i.p.model_state(ro)
        with torch.no_grad():
            local.pos_embed.add_(.01)
            head.linear1.weight.add_(.02)
            local.final_layer.linear.weight.add_(.03)
        self.assertFalse(i.common_state_check(ro,local,head)['bit_identical'])
        i.load_common(local,source,head)
        self.assertTrue(i.common_state_check(ro,local,head)['bit_identical'])

    def test_fp32_and_fp64_fm_and_linear_shape_probes(self):
        torch.manual_seed(414)
        reduction=i.reduction_probe(torch.randn(2,4,8,8),torch.randn(2,4,8,8),'cpu')
        linear=i.linear_shape_probe(torch.randn(2,16,32),torch.randn(16,32),torch.randn(16),'cpu')
        self.assertEqual(reduction['torch.float64']['status'],'MATCH')
        self.assertEqual(linear['torch.float64']['status'],'MATCH')
        self.assertEqual(linear['torch.float32']['unused_weight_gradient_max'],0)
        self.assertEqual(linear['torch.float32']['unused_bias_gradient_max'],0)
        self.assertTrue(linear['torch.float32']['wrong_cotangent_detected'])

    def test_common_gradient_adam_covers_existing_moments_and_output_mapping(self):
        torch.manual_seed(21)
        initial={'weight':torch.randn(5,7),'final_layer.linear.weight':torch.randn(16,7)}
        gradients={n:torch.randn_like(v)*.01 for n,v in initial.items()}
        tail={'final_layer.linear.weight':i.p.expand_velocity(initial['final_layer.linear.weight'],8)}
        r=i.adam_common_gradient(initial,gradients,8,tail,'cpu',dict(lr=2e-5))
        self.assertEqual(r['status'],'MATCH')
        self.assertTrue(r['bit_identical'])
        self.assertEqual(r['nonzero_second_moment_parameters'],2)
        self.assertEqual(r['checks'],20)

    def test_real_case_both_recipes_and_controls(self):
        for recipe in (dict(name='official',lr=1e-4,clip=1.),dict(name='legacy',lr=2e-5,clip=None)):
            r=i.run_case(recipe=recipe)
            self.assertEqual(r['status'],'ISOLATION_GATES_PASS',r['gates'])
            self.assertTrue(r['adam']['bit_identical'])
            self.assertTrue(r['common_all_state_replay']['bit_identical_activations'])
            self.assertTrue(all(r['negative_controls'].values()))
            self.assertTrue(r['ema']['matched_arithmetic_and_position']['state']['position']['bit_identical'])

    def test_missing_position_is_rejected(self):
        _,sit,_,_=i.p.upstream()
        ro,ot,local,lt,head,_=i.p.build_pair(sit,'cpu')
        state=i.p.model_state(ro);del state['pos_embed']
        with self.assertRaisesRegex(ValueError,'pos_embed'):
            i.load_common(local,state,head)

    def test_noop_ema_cannot_pass_isolation(self):
        with patch.object(i.p.legacy,'update_teacher',lambda *args,**kwargs:None):
            r=i.run_case(recipe=dict(name='noop_probe',lr=1e-4,clip=1.))
        self.assertEqual(r['status'],'ISOLATION_REQUIRES_ATTENTION')
        self.assertFalse(r['gates']['ema_formula'])


if __name__=='__main__':unittest.main()
