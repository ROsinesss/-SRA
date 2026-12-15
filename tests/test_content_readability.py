import unittest
import copy
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scripts.places365_official_sit import content_readability as c
from models.dit import DiT


class ContentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)

    def test_blur_constant_and_high_frequency(self):
        x=torch.ones(2,32,32,3)*123
        torch.testing.assert_close(c.blur_rgb(x,2),x)
        x[:,::2]=255; x[:,1::2]=0
        self.assertLess(float(c.blur_rgb(x,2).std()),float(x.std())*.2)
        torch.testing.assert_close(c.blur_rgb(x,0),x)

    def test_projection_shared_and_linear(self):
        a=torch.randn(2,16,768); b=torch.randn_like(a)
        torch.testing.assert_close(c.project(a-b),c.project(a)-c.project(b),atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(c.project(a),c.project(a))

    def test_direct_readout_and_controls(self):
        fx=torch.randn(96,12); tx=torch.randn(24,12); w=torch.randn(12,120)
        fl=torch.arange(4).repeat_interleave(24); tl=torch.arange(4).repeat_interleave(6)
        out=c.regress(fx,tx,fx@w,tx@w,fl,tl,4,True)
        e=out['errors']
        self.assertLess(np.mean(e['matched']),np.mean(e['mismatched_fit']))
        self.assertLess(np.mean(e['matched']),np.mean(e['class_position']))
        self.assertEqual(len(e['distance_only']),24)
        self.assertTrue(all(np.isfinite(v).all() for v in e.values()))

    def test_repeatability(self):
        fx=torch.randn(48,8); tx=torch.randn(12,8); fy=torch.randn(48,12); ty=torch.randn(12,12)
        fl=torch.arange(3).repeat_interleave(16); tl=torch.arange(3).repeat_interleave(4)
        a=c.regress(fx,tx,fy,ty,fl,tl,3)
        self.assertEqual(a['summary']['matched']['n'],12)
        self.assertEqual(c.regress(fx,tx,fy,ty,fl,tl,3),a)

    def test_heldout_target_not_used_to_fit(self):
        fx=torch.randn(48,8); tx=torch.randn(12,8); fy=torch.randn(48,12); ty=torch.randn(12,12)
        fl=torch.arange(3).repeat_interleave(16); tl=torch.arange(3).repeat_interleave(4)
        predict=c.obs.predict_ridge; captured=[]
        def record(*args):
            out=predict(*args); captured.append(out.clone()); return out
        with patch.object(c.obs,'predict_ridge',side_effect=record):
            c.regress(fx,tx,fy,ty,fl,tl,3)
            c.regress(fx,tx,fy,ty*100+12,fl,tl,3)
        torch.testing.assert_close(captured[0],captured[1],rtol=0,atol=0)

    def test_cpu_pipeline_frozen_dit(self):
        model=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=12,
                  num_heads=4,num_classes=365,learn_sigma=True).eval().requires_grad_(False)
        state=copy.deepcopy(model.state_dict())
        rng=np.random.default_rng(4)
        arrays=dict(latents=rng.normal(size=(24,4,8,8)).astype('float32'),
                    rgb=rng.integers(0,256,size=(24,32,32,3),dtype='uint8'),labels=np.repeat(np.arange(2),12))
        panel=dict(fit=np.array([k*12+j for k in range(2) for j in (0,2,4,6)]),
                   test=np.array([k*12+j for k in range(2) for j in (8,10)]))
        class TinyTeacher(torch.nn.Module):
            def forward(self,rgb):
                return torch.nn.functional.adaptive_avg_pool2d(rgb.permute(0,3,1,2).float(),(4,4)).flatten(2).transpose(1,2)
        targets=c.teacher_targets(TinyTeacher(),arrays,panel,'cpu')
        labels={k:torch.tensor(arrays['labels'][r]) for k,r in panel.items()}
        for condition in ('conditional','unconditional'):
            hs={k:c.prior.features(model,arrays,r,.5,condition,'cpu') for k,r in panel.items()}
            for layer in ('8','11','latent'):
                out=c.score(hs['fit'][layer],hs['test'][layer],targets,labels,2)
                self.assertEqual(len(out),9)
                json.dumps(out,allow_nan=False)
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,state[k],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))

    def test_collect_and_tamper(self):
        scratch=c.ROOT/'tmp'; scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            run=Path(temp)/'run'; (run/'cells').mkdir(parents=True)
            sig='test'; rows=[0,2]
            c.prior.write_cell(run/'teacher.json',sig,dict(rows=rows))
            for arm in c.prior.ARMS:
                scores={l:dict(relation_s0=dict(errors=dict(matched=[1.,2.] if arm=='baseline' else [.5,1.]))) for l in ('8','11')}
                for condition in c.serial.CONDITIONS:
                    c.prior.write_cell(run/'cells'/f'{arm}_t0.5_{condition}.json',sig,dict(rows=rows,scores=scores))
            c.collect(run,dict(times=[.5],sources={}),sig)
            self.assertTrue((Path(temp)/'run_RESULTS.tar.gz').exists())
            (run/'cells/full_t0.5_conditional.json').write_text('{}')
            with self.assertRaises(ValueError): c.collect(run,dict(times=[.5],sources={}),sig)


if __name__=='__main__': unittest.main()
