"""Real tiny RGB ODE/serialization tests; fake metric fixtures are not FID."""
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.cifar10_sra_scratch20k import evaluate as ev
from experiments.cifar10_sra_scratch20k import protocol as p

ROOT = Path(__file__).resolve().parents[1]


class Constant(torch.nn.Module):
    def __init__(self,value=.25):
        super().__init__();self.value=value;self.times=[]

    def forward(self,x,t,y,ad=3):
        self.times.extend(t.detach().cpu().tolist())
        return torch.full_like(x,self.value),None,y


class Labels(torch.nn.Module):
    def forward(self,x,t,y,ad=3):
        return y.to(x.dtype).view(-1,1,1,1).expand_as(x),None,y


class SelfVelocity(torch.nn.Module):
    def forward(self,x,t,y,ad=3):
        return x,None,y


class FakeStats:
    def __init__(self,mu,cov):self.mu,self.sigma=mu,cov
    def frechet_distance(self,other):
        # Deliberately synthetic, testing separate reference routing only.
        return float(np.square(self.mu-other.mu).sum())


class FakeEvaluator:
    def __init__(self,*args,**kwargs):self.read=[]
    def warmup(self):pass
    def compute_statistics(self,a):return FakeStats(a.mean(0),np.atleast_2d(np.cov(a,rowvar=False)))
    def compute_inception_score(self,a):return 1.25
    def read_activations(self,path):
        self.read.append(str(path))
        reference = 'reference_train' in str(path)
        n = 50000 if reference else 10000
        a = np.arange(n,dtype=np.float64)[:,None]%7
        a = np.concatenate((a,a*.2),axis=1)+(3. if reference else 0.)
        return a,a[:,:1]


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix='cifar_eval_',dir=ROOT/'tmp')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()

    def asset_fixture(self):
        for name in (ev.EVALUATOR,ev.ENTRY,p.EVALUATION['graph'],p.EVALUATION['reference']):
            path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(('SYNTHETIC_ASSET_ONLY:'+name).encode())
        return ev.inputs(self.root)[2]

    def test_only_twelve_explicit_evaluation_cases(self):
        self.assertEqual(len(p.evaluation_cases()),12)
        for step,c,w in p.evaluation_cases():ev.validate_case(c,step,w)
        for case in (('baseline',5000,'model'),('sra',10000,'model'),
                     ('sra',20000,'auto'),('other',20000,'ema'),('sra',True,'ema')):
            with self.assertRaises(ValueError):ev.validate_case(*case)

    def test_constant_velocity_uses_positive_native_clock_and_terminal_heun(self):
        model=Constant(.25);noise=torch.zeros(2,3,32,32);labels=torch.tensor([0,1])
        result=ev.heun(model,noise,labels,steps=4,cfg_scale=1.)
        self.assertTrue(torch.equal(noise,torch.zeros_like(noise)))
        self.assertTrue(torch.equal(result,torch.full_like(noise,.25)))
        self.assertEqual(len(model.times),16)  # 2 samples x 2 calls x 4 intervals
        self.assertEqual(min(model.times),0.)
        self.assertEqual(max(model.times),1.)

    def test_heun_is_predictor_corrector_not_euler(self):
        n=10;noise=torch.full((1,3,32,32),.1)
        got=ev.heun(SelfVelocity(),noise,torch.tensor([0]),steps=n,cfg_scale=1.)
        expected=noise*(1+1/n+.5/n**2)**n
        torch.testing.assert_close(got,expected,rtol=1e-6,atol=1e-7)
        self.assertGreater(float((got-noise*(1+1/n)**n).abs().max()),.005)

    def test_cfg_guides_all_three_rgb_channels_with_null_label10(self):
        x=torch.zeros(2,3,32,32);labels=torch.tensor([1,2])
        got=ev.velocity(Labels(),x,.8,labels,1.5)
        expected=(10+1.5*(labels.float()-10)).view(-1,1,1,1).expand_as(x)
        self.assertTrue(torch.equal(got,expected))
        self.assertTrue(torch.equal(ev.velocity(Labels(),x,.8,labels,1.),labels.view(-1,1,1,1).expand_as(x)))
        with self.assertRaises(ValueError):ev.velocity(Constant(),torch.zeros(1,4,32,32),.5,labels[:1],1.)
        with self.assertRaises(ValueError):ev.velocity(Constant(float('nan')),x,.5,labels,1.)

    def test_pixel_conversion_has_no_vae_scale_and_rounds_clamps(self):
        x=torch.zeros(1,3,32,32)
        x[:,0]=-.1;x[:,1]=-2;x[:,2]=2
        result=ev.rgb_uint8(x)
        self.assertEqual(result.shape,(1,32,32,3));self.assertEqual(result.dtype,np.uint8)
        np.testing.assert_array_equal(result[0,0,0],np.array([115,0,255],np.uint8))
        self.assertEqual(int(ev.rgb_uint8(torch.zeros_like(x))[0,0,0,0]),128)
        with self.assertRaises(ValueError):ev.rgb_uint8(torch.zeros(1,4,32,32))

    def test_generation_uses_own_rng_and_balanced_cycle_labels(self):
        options=dict(p.EVALUATION,samples=11,batch=4,steps=2,cfg=1.)
        torch.manual_seed(42);before=torch.get_rng_state().clone()
        first,counts=ev.generate(Constant(0.),options,'cpu')
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        second,counts2=ev.generate(Constant(0.),options,'cpu')
        np.testing.assert_array_equal(first,second);self.assertEqual(counts,counts2)
        self.assertEqual(counts,[2]+[1]*9)
        self.assertEqual(first.shape,(11,32,32,3));self.assertEqual(first.dtype,np.uint8)

    def test_npz_rejects_latents_extra_arrays_and_wrong_dtype(self):
        path=self.root/'samples.npz'
        np.savez(path,np.zeros((2,32,32,3),dtype=np.uint8))
        self.assertEqual(ev.sample_info(path,2)['shape'],[2,32,32,3])
        for arr in (np.zeros((2,256,256,3),np.uint8),np.zeros((2,32,32,3),np.float32)):
            np.savez(path,arr)
            with self.assertRaises(ValueError):ev.sample_info(path,2)
        np.savez(path,np.zeros((2,32,32,3),np.uint8),labels=np.zeros(2))
        with self.assertRaises(ValueError):ev.sample_info(path,2)

    def test_inputs_are_offline_fixed_and_require_assets(self):
        with self.assertRaises(FileNotFoundError):ev.inputs(self.root)
        receipts=self.asset_fixture()
        self.assertEqual(set(receipts),{'graph','reference'})
        altered=dict(p.EVALUATION,cfg=2.)
        with self.assertRaises(ValueError):ev.inputs(self.root,{'evaluation':altered})
        self.assertTrue(all(v['bytes']>0 for v in receipts.values()))

    def test_real_reference_routing_and_cache_reuse_not_sample_self_statistics(self):
        receipts=self.asset_fixture();evaluator=FakeEvaluator()
        with patch.object(ev,'sample_info',return_value={}):
            stats,cache=ev.reference_statistics(self.root,receipts,evaluator)
        self.assertEqual(evaluator.read,[receipts['reference']['path']])
        self.assertGreater(float(stats['mu'].min()),3.)
        cached,_=ev.reference_statistics(self.root,receipts,evaluator)
        self.assertEqual(len(evaluator.read),1)
        for name in stats:np.testing.assert_array_equal(stats[name],cached[name])
        self.assertEqual(cache['protocol']['count'],50000)
        self.assertIn('never sample',cache['protocol']['scope'])

    def test_cache_is_bound_to_reference_graph_and_metric_source(self):
        receipts=self.asset_fixture()
        with patch.object(ev,'sample_info',return_value={}):
            _,old=ev.reference_statistics(self.root,receipts,FakeEvaluator())
            changed=copy.deepcopy(receipts);changed['graph']['sha256']='f'*64
            _,new=ev.reference_statistics(self.root,changed,FakeEvaluator())
        self.assertNotEqual(old['path'],new['path'])
        Path(new['path']).write_bytes(b'CORRUPTED')
        with self.assertRaises(ValueError):ev.reference_statistics(self.root,changed,FakeEvaluator())

    def test_reference_cache_rejects_missing_receipt_and_bad_moments(self):
        receipts=self.asset_fixture()
        with patch.object(ev,'sample_info',return_value={}):
            _,cache=ev.reference_statistics(self.root,receipts,FakeEvaluator())
        Path(cache['path']).with_suffix('.json').unlink()
        with self.assertRaises(ValueError):ev.reference_statistics(self.root,receipts,FakeEvaluator())
        for invalid in ({},dict(mu=np.zeros(2),sigma=np.zeros((3,3)),mu_s=np.zeros(1),sigma_s=np.ones((1,1))),
                        dict(mu=np.array([np.nan]),sigma=np.eye(1),mu_s=np.zeros(1),sigma_s=np.ones((1,1)))):
            with self.assertRaises(ValueError):ev._validate_moments(invalid)

    def test_metric_worker_uses_separate_actual_reference_features(self):
        receipts=self.asset_fixture()
        value=dict(condition='sra',step=20000,weights='ema',evaluation=dict(p.EVALUATION),input_receipts=receipts)
        protocol=self.root/'protocol.json';p.atomic_json(protocol,value)
        sample=self.root/'samples.npz';sample.write_bytes(b'SYNTHETIC_SAMPLE_FIXTURE');out=self.root/'metrics.json'
        class Session:
            def __init__(self,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
        fake_tf=types.SimpleNamespace(disable_eager_execution=lambda:None,
            ConfigProto=lambda **kwargs:types.SimpleNamespace(gpu_options=types.SimpleNamespace()),Session=Session)
        fake=types.SimpleNamespace(tf=fake_tf,Evaluator=FakeEvaluator,FIDStatistics=FakeStats)
        with patch.object(ev,'sample_info',return_value={}),patch.object(ev,'_load_adm',return_value=fake):
            ev.metrics_worker(self.root,sample,out,protocol)
        result=json.loads(out.read_bytes())
        # This is a fake mathematical routing fixture, not measured Inception FID.
        self.assertGreater(result['fid'],10.)
        self.assertGreater(result['sfid'],5.)
        self.assertEqual(result['num_samples'],10000)
        self.assertEqual(result['inception_score'],1.25)
        self.assertEqual(result['evaluation_signature'],p.signature(value))

    def test_verified_completion_detects_sample_metric_or_protocol_tampering(self):
        folder=self.root/'results/case';folder.mkdir(parents=True)
        value=dict(evaluation=dict(samples=2),fixture='SYNTHETIC ONLY')
        sample=folder/'samples.npz';np.savez(sample,np.zeros((2,32,32,3),np.uint8))
        metrics=folder/'metrics.json'
        p.atomic_json(metrics,dict(num_samples=2,sample_npz=str(sample),fid=2.,sfid=3.,inception_score=1.,
            fid_note=None,evaluation_signature=p.signature(value),sample_sha256=p.sha256(sample)))
        done=dict(signature=p.signature(value),protocol=value,sample_npz=str(sample),sample_sha256=p.sha256(sample),
            sample_info=ev.sample_info(sample,2),metrics=str(metrics),metrics_sha256=p.sha256(metrics))
        p.atomic_json(folder/'DONE.json',done)
        self.assertEqual(ev.verified_done(folder,value),done)
        with self.assertRaises(ValueError):ev.verified_done(folder,dict(value,changed=True))
        sample.write_bytes(b'CHANGED')
        with self.assertRaises(ValueError):ev.verified_done(folder,value)

    def test_readonly_verified_does_not_start_evaluation(self):
        run=self.root/'results/run'
        value={'fixture':'synthetic'}
        with patch.object(ev,'contract',return_value=(None,None,None,value)),patch.object(ev,'_call') as call:
            self.assertIsNone(ev.verified(self.root,run,{},'baseline',5000,'ema'))
            call.assert_not_called()
        self.assertEqual(ev.done_path(run,'baseline',5000,'ema'),run/'baseline/eval/step_0005000/ema/DONE.json')

    def checkpoint_fixture(self):
        from experiments.cifar10_sra_scratch20k import training
        receipts=self.asset_fixture()
        cfg=dict(seed=0,steps=p.STEPS,milestones=list(p.MILESTONES),model=dict(p.MODEL),
            training=copy.deepcopy(p.TRAIN),evaluation=dict(p.EVALUATION),evaluation_inputs=receipts,
            sources={n:p.sha256(self.root/n) for n in (ev.EVALUATOR,ev.ENTRY)},data={'fixture':'synthetic data receipt'})
        run=self.root/'results/fixture_run';location=run/'sra/train';location.mkdir(parents=True)
        train_protocol=training.training_protocol(cfg,'sra');sig=p.signature(train_protocol)
        p.atomic_json(location/'metadata.json',dict(signature=sig,protocol=train_protocol,initialization={'fixture':'commonrandom'}))
        snapshot=location/'checkpoint_0020000.pt';snapshot.write_bytes(b'SYNTHETIC_CHECKPOINT_IDENTITY_NOT_TORCH')
        p.atomic_json(snapshot.with_suffix('.json'),dict(step=20000,condition='sra',signature=sig,
            sha256=p.sha256(snapshot),bytes=snapshot.stat().st_size,checkpoint=snapshot.name))
        p.atomic_json(location/'STEP_0020000_DONE.json',dict(step=20000,condition='sra',signature=sig,
            files={n:p.sha256(location/n) for n in ('metadata.json',snapshot.name,snapshot.with_suffix('.json').name)}))
        return run,cfg

    def test_contract_verifies_actual_sidecar_metadata_and_completed_milestone(self):
        from experiments.cifar10_sra_scratch20k import data
        run,cfg=self.checkpoint_fixture()
        with patch.object(data,'inspect',return_value=(None,None,cfg['data'])):
            checkpoint,options,paths,value=ev.contract(self.root,run,cfg,'sra',20000,'ema')
            self.assertEqual(checkpoint.name,'checkpoint_0020000.pt')
            self.assertEqual(options,p.EVALUATION)
            self.assertEqual(value['weights'],'ema')
            self.assertEqual(value['initialization'],{'fixture':'commonrandom'})
            self.assertEqual(value['input_receipts'],cfg['evaluation_inputs'])
            marker=run/'sra/train/STEP_0020000_DONE.json'
            marker.unlink()
            with self.assertRaises(FileNotFoundError):ev.contract(self.root,run,cfg,'sra',20000,'ema')

    def test_contract_rejects_changed_assets_data_sources_and_snapshot(self):
        from experiments.cifar10_sra_scratch20k import data
        run,cfg=self.checkpoint_fixture()
        with patch.object(data,'inspect',return_value=(None,None,{'different':True})):
            with self.assertRaises(ValueError):ev.contract(self.root,run,cfg,'sra',20000,'model')
        with patch.object(data,'inspect',return_value=(None,None,cfg['data'])):
            altered=copy.deepcopy(cfg);altered['evaluation_inputs']['graph']['sha256']='0'*64
            with self.assertRaises(ValueError):ev.contract(self.root,run,altered,'sra',20000,'model')
            altered=copy.deepcopy(cfg);altered['sources'][ev.ENTRY]='0'*64
            with self.assertRaises(ValueError):ev.contract(self.root,run,altered,'sra',20000,'model')
            (run/'sra/train/checkpoint_0020000.pt').write_bytes(b'CHANGED')
            with self.assertRaises(ValueError):ev.contract(self.root,run,cfg,'sra',20000,'model')

    def test_evaluate_separates_workers_retains_failed_attempt_and_never_reuses_wrong_weights(self):
        run=self.root/'results/run';run.mkdir(parents=True)
        options=dict(p.EVALUATION,samples=2)
        value=dict(evaluation=options,condition='sra',step=20000,weights='ema',fixture='SYNTHETIC ONLY')
        calls=[];fail=[True]
        def fake_call(root,command):
            calls.append(command)
            sample=Path(command[command.index('--sample')+1])
            if '--sample-worker' in command:
                np.savez(sample,np.zeros((2,32,32,3),np.uint8))
            else:
                if fail[0]:raise RuntimeError('synthetic external TF failure')
                out=Path(command[command.index('--out-json')+1])
                p.atomic_json(out,dict(num_samples=2,sample_npz=str(sample),fid=2.,sfid=3.,inception_score=1.,
                    fid_note=None,evaluation_signature=p.signature(value),sample_sha256=p.sha256(sample),fixture='SYNTHETIC ONLY'))
        with patch.object(ev,'contract',return_value=(None,options,None,value)),patch.object(ev,'_call',side_effect=fake_call):
            with self.assertRaises(RuntimeError):ev.evaluate(self.root,run,{},'sra',20000,'ema')
            folder=ev.done_path(run,'sra',20000,'ema').parent
            self.assertFalse((folder/'DONE.json').exists())
            first=list(folder.glob('attempt_*'))[0]
            self.assertTrue((first/'samples.npz').is_file())
            fail[0]=False
            done=ev.evaluate(self.root,run,{},'sra',20000,'ema')
            self.assertEqual(len(list(folder.glob('attempt_*'))),2)
            self.assertEqual(sum('--sample-worker' in c for c in calls),2)
            self.assertEqual(sum('--metrics-worker' in c for c in calls),2)
            ev.evaluate(self.root,run,{},'sra',20000,'ema')
            self.assertEqual(len(calls),4)
            altered=dict(value,weights='model')
            with self.assertRaises(ValueError):ev.verified_done(folder,altered)
            self.assertEqual(done['protocol']['weights'],'ema')

    def test_metrics_smoke_is_isolated_and_not_a_benchmark(self):
        self.asset_fixture()
        with patch.object(ev,'_call') as call:
            result=ev.smoke_metrics(self.root)
        self.assertEqual(result['status'],'PASS')
        self.assertIn('not FID/timing',result['scope'])
        self.assertIn('-c',call.call_args[0][1])
        self.assertIn('compute_activations',call.call_args[0][1][2])


if __name__=='__main__':unittest.main()
