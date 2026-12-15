import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from models.dit import DiT
from scripts.places365_official_sit import window_sampling as w
from scripts.places365_official_sit import run_window_sampling as run


class WindowTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(7); torch.set_num_threads(1)

    def test_partition(self):
        high=[w.route('full_high',i,250) for i in range(250)]
        rest=[w.route('full_rest',i,250) for i in range(250)]
        self.assertEqual(high.count('full'),75)
        self.assertEqual(rest.count('full'),175)
        self.assertTrue(all(a!=b for a,b in zip(high,rest)))
        self.assertEqual(high[74:76],['full','baseline'])
        with self.assertRaises(ValueError): w.route('full_high',0,7)

    def test_space_fail_fast(self):
        with patch.object(run.shutil,'disk_usage',return_value=SimpleNamespace(free=7*2**30)):
            with self.assertRaises(RuntimeError): run.check_space(w.ROOT,False)
            run.check_space(w.ROOT,True)

    def test_real_model_endpoint_equivalence(self):
        model=DiT(input_size=8,patch_size=2,in_channels=4,hidden_size=32,depth=2,
                  num_heads=4,num_classes=365,learn_sigma=True).eval().requires_grad_(False)
        torch.nn.init.normal_(model.final_layer.linear.weight,std=.02)
        full=copy.deepcopy(model)
        with torch.no_grad(): full.final_layer.linear.weight.mul_(1.1)
        initial=copy.deepcopy(model.state_dict())
        kw=dict(shape=(2,4,8,8),labels=torch.tensor([0,1]),num_classes=365,device=torch.device('cpu'),
                method='heun',num_steps=10,cfg_scale=1.5,time_scale=1.,time_max=None,
                forward_time=True,cfg_channels=3)
        models=dict(baseline=model,full=full)
        for arm in ('baseline','full'):
            torch.manual_seed(42); expected=w.sampler.sample_ode(model=models[arm],**kw)
            torch.manual_seed(42); actual=w.integrate(models,arm,**kw)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        # Identical endpoints must collapse every switch schedule to one model.
        for arm in w.ARMS:
            torch.manual_seed(42); actual=w.integrate(dict(baseline=model,full=model),arm,**kw)
            torch.manual_seed(42); expected=w.sampler.sample_ode(model=model,**kw)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        trace=[]; records=[]; w.integrate(models,'full_high',trace=trace,noise_records=records,**kw)
        self.assertEqual(records[0]['labels'],[0,1])
        self.assertEqual(records[0]['shape'],[2,4,8,8])
        self.assertEqual(len(records[0]['digest']),64)
        self.assertTrue(all(key=='full' for step,key,t in trace if step==2))
        self.assertTrue(all(key=='baseline' for step,key,t in trace if step==3))
        for key,value in model.state_dict().items(): torch.testing.assert_close(value,initial[key],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_raw_not_ema(self):
        scratch=w.ROOT/'tmp'; scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            path=Path(temp)/'weights.pt'; model=torch.nn.Linear(2,2)
            raw=copy.deepcopy(model.state_dict()); ema={k:torch.zeros_like(v) for k,v in raw.items()}
            torch.save(dict(model=raw,ema=ema),path)
            w.load_raw(model,path)
            for k,v in model.state_dict().items(): torch.testing.assert_close(v,raw[k])

    def test_completion_guard(self):
        scratch=w.ROOT/'tmp'; scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            folder=Path(temp); f=folder/'metric.json'; run.atomic_json(f,dict(fid=1.))
            self.assertIsNone(run.checked_done(folder,'a',10000))
            run.atomic_json(folder/'DONE.json',dict(signature='a',num_samples=10000,
                files={'metric.json':run.sha256(f)},metrics=dict(fid=1.)))
            self.assertIsNotNone(run.checked_done(folder,'a',10000))
            with self.assertRaises(ValueError): run.checked_done(folder,'b',10000)
            run.atomic_json(f,dict(fid=2.))
            with self.assertRaises(ValueError): run.checked_done(folder,'a',10000)

    def test_collection_requires_same_noise(self):
        scratch=w.ROOT/'tmp'; scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            root=Path(temp)/'run'; root.mkdir()
            for arm in w.ARMS:
                folder=root/arm; (folder/'attempt').mkdir(parents=True)
                path=folder/'attempt/routing.json'
                run.atomic_json(path,dict(arm=arm,initial_noise=[dict(shape=[2,4,8,8],labels=[0,1],digest='same')]))
                run.atomic_json(folder/'DONE.json',dict(signature='s',num_samples=2,metrics={},
                    files={'attempt/routing.json':run.sha256(path)}))
            cfg=dict(samples=2,smoke=True,sources={})
            run.collect(root,cfg,'s')
            self.assertTrue((Path(temp)/'run_RESULTS.tar.gz').exists())
            path=root/'full/attempt/routing.json'
            value=json.loads(path.read_text()); value['initial_noise'][0]['digest']='different'
            run.atomic_json(path,value)
            done=root/'full/DONE.json'; value=json.loads(done.read_text())
            value['files']['attempt/routing.json']=run.sha256(path); run.atomic_json(done,value)
            with self.assertRaises(ValueError): run.collect(root,cfg,'s')


if __name__=='__main__': unittest.main()
