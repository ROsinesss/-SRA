import copy
import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import torch
from models.dit import DiT
from scripts.places365_official_sit import noise_content_readout as n


class NoiseContentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)

    def test_relation_rotation_and_order(self):
        z=torch.randn(5,16,8)
        q=torch.linalg.qr(torch.randn(8,8))[0]
        zn=torch.nn.functional.normalize(z,dim=-1)
        ij=torch.triu_indices(16,16,1)
        torch.testing.assert_close(n.relation(z),(zn[:,ij[0]]*zn[:,ij[1]]).sum(-1))
        torch.testing.assert_close(n.relation(z),n.relation(z@q),atol=1e-6,rtol=1e-5)
        self.assertEqual(n.relation(z).shape,(5,120))
        self.assertFalse(torch.allclose(n.relation(z),n.relation(z[:,torch.randperm(16)])))

    def test_signed_benefit(self):
        b=torch.ones(3,4,8,8); f=.8*b; y=torch.zeros_like(b)
        out=n.correction(b,f,y)
        torch.testing.assert_close(out['benefit'],torch.full((3,),.36,dtype=torch.float64))
        torch.testing.assert_close(out['benefit'],out['directional_benefit']-out['change_energy'])

    def test_cfg_matches_three_channel_sampling_contract(self):
        c=torch.ones(2,4,2,2); u=torch.zeros_like(c)
        v=n.guided_velocity(c,u)
        torch.testing.assert_close(v[:,:3],c[:,:3]*1.5)
        torch.testing.assert_close(v[:,3:],c[:,3:])

    def test_readout_known_signal(self):
        fy=torch.randn(64,16,8); ty=torch.randn(16,16,8)
        fl=torch.arange(4).repeat_interleave(16); tl=torch.arange(4).repeat_interleave(4)
        scores=n.score_content(fy,ty,fy,ty,fl,tl,4)
        self.assertLess(np.mean(scores['matched']),np.mean(scores['mismatched_fit']))
        self.assertLess(np.mean(scores['matched']),np.mean(scores['wrong_image_target']))
        mean=n.score_mean(fy.mean(1),ty.mean(1),fy.mean(1),ty.mean(1),fl,tl,4)
        self.assertLess(np.mean(mean['matched']),np.mean(mean['class_mean']))
        self.assertEqual(n.ci(scores['matched'])['n'],16)

    def test_cpu_pipeline_real_dit(self):
        model=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,
                  num_heads=4,num_classes=365,learn_sigma=True)
        torch.nn.init.normal_(model.final_layer.linear.weight,std=.02)
        for block in model.blocks: torch.nn.init.normal_(block.adaLN_modulation[-1].weight,std=.02)
        model.eval().requires_grad_(False); state=copy.deepcopy(model.state_dict())
        rng=np.random.default_rng(4)
        arrays=dict(latents=rng.normal(size=(48,4,8,8)).astype('float32'),
                    rgb=np.zeros((48,4,4,3),dtype='uint8'),labels=np.repeat(np.arange(4),12))
        fit=np.array([c*12+j for c in range(4) for j in (0,2,4,6)])
        test=np.array([c*12+j for c in range(4) for j in (8,10)])
        fy=torch.randn(len(fit),16,8); ty=torch.randn(len(test),16,8)
        fl=torch.tensor(arrays['labels'][fit]); tl=torch.tensor(arrays['labels'][test])
        for condition in n.serial.CONDITIONS:
            a=n.features(model,arrays,fit,.5,condition,'cpu')
            b=n.features(model,arrays,test,.5,condition,'cpu')
            for layer in ('8','11','latent'):
                n.score_content(a[layer]['patch'],b[layer]['patch'],fy,ty,fl,tl,4)
                n.score_mean(a[layer]['mean'],b[layer]['mean'],fy.mean(1),ty.mean(1),fl,tl,4)
        result=n.paired_velocity(dict(baseline=model,full=model),arrays,test,.5,'cpu')
        for condition in n.serial.CONDITIONS:
            self.assertEqual(result['summary'][condition]['benefit']['mean'],0.)
            self.assertEqual(result['summary'][condition]['benefit']['n'],len(test))
        self.assertEqual(result['cfg']['summary']['mean'],0.)
        self.assertTrue(all(not block._forward_hooks for block in model.blocks))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for key,value in model.state_dict().items(): torch.testing.assert_close(value,state[key],rtol=0,atol=0)

    def test_noise_batch_invariance(self):
        x=torch.zeros(4,4,8,8); ids=np.array([0,2,4,6])
        all_=n.obs.noise_for(x,ids,2)
        chunks=torch.cat([n.obs.noise_for(x[:2],ids[:2],2),n.obs.noise_for(x[2:],ids[2:],2)])
        torch.testing.assert_close(all_,chunks,rtol=0,atol=0)
        self.assertFalse(torch.equal(all_,n.obs.noise_for(x,ids,0)))

    def test_collection_and_tamper_rejection(self):
        scratch=n.ROOT/'tmp'; scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            run=Path(temp)/'run'; (run/'cells').mkdir(parents=True)
            rows=[0,2,4,6]; sig='test_signature'
            for arm in n.ARMS:
                scores={l:{g:{'matched':[1.,2.,3.,4.] if arm=='baseline' else [.5,1.,2.,3.]}
                           for g in ('spatial','global_mean')} for l in ('8','11','latent')}
                for condition in n.serial.CONDITIONS:
                    n.write_cell(run/'cells'/f'A_{arm}_t0.5_{condition}.json',sig,
                                 dict(rows=rows,scores=scores,summary={}))
            v={c:dict(benefit=[[.1,.2,.3,.4]]*3) for c in n.serial.CONDITIONS}
            path=run/'cells/B_t0.5.json'
            n.write_cell(path,sig,dict(rows=rows,per_stream=v,summary={}))
            n.collect(run,dict(times=[.5],sources={}),sig)
            self.assertTrue((Path(temp)/'run_RESULTS.tar.gz').is_file())
            saved=json.loads((run/'SUMMARY.json').read_text())
            self.assertEqual(len(saved['paired_comparisons']),2)
            path.write_text('{}')
            with self.assertRaises(ValueError): n.collect(run,dict(times=[.5],sources={}),sig)


if __name__=='__main__': unittest.main()
