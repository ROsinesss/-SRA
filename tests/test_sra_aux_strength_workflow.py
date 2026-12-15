"""Fixed fixtures, read-only loading and signed per-cell workflow checks."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import random
import tarfile
import tempfile
import unittest
from unittest import mock
import numpy as np
import torch

from experiments.sra_aux_strength import fixtures,inputs,run

ROOT=Path(__file__).resolve().parents[1]


def tiny_result():
    return dict(sanity={k:True for k in ('restored','teacher_unchanged','optimizer_restored','rng_restored')},
        gradients={k:{role:{'fm_norm':.2} for role in ('early_shared','late_backbone','projector','backbone_all')}
                   for k in ('0','0.2','0.5')},
        shadow={k:dict(probe_fm=.7,preclip_grad_norm=.1,updates={}) for k in ('0','0.2','0.5')},
        losses=dict(fm=.8,alignment=.3),scope='synthetic workflow result, not production evidence')


class StrengthWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix='aux_strength_workflow_',dir=ROOT/'tmp')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.folder=self.root/'results'/run.KEY
        self.folder.mkdir(parents=True)
        rng=np.random.default_rng(31)
        self.arrays=dict(latents=rng.standard_normal((2048,4,4,4),dtype=np.float32),
                         labels=np.repeat(np.arange(1024,dtype=np.int64)%3,2))
        self.cfg=dict(inputs={'test':'fixture'},sources={},policy='readonly',probe_scope='training-cache probe',limits='noFID')

    def test_fixture_disjoint_originals_fixed_across_models_and_bins_without_global_rng(self):
        torch.manual_seed(8);random.seed(8);np.random.seed(8)
        ts=torch.get_rng_state().clone();ps=random.getstate();ns=np.random.get_state()
        update,ur=fixtures.make_batches(self.arrays,'mid',0,'update')
        probe,pr=fixtures.make_batches(self.arrays,'mid',0,'probe')
        again,ar=fixtures.make_batches(self.arrays,'mid',0,'update')
        low,lr=fixtures.make_batches(self.arrays,'low',0,'update')
        self.assertEqual(ur,ar)
        self.assertEqual(len(update),32)
        self.assertFalse(set(ur['original_ids'])&set(pr['original_ids']))
        self.assertFalse(set(ur['row_ids'])&set(pr['row_ids']))
        self.assertEqual(ur['row_ids'],lr['row_ids'])
        for a,b,c in zip(update,again,low):
            for name in a:self.assertTrue(torch.equal(a[name],b[name]))
            for name in ('x','y','noise','drop_mask','teacher_u'):self.assertTrue(torch.equal(a[name],c[name]))
            self.assertTrue(bool(((a['sigma']>=.25)&(a['sigma']<.75)).all()))
            self.assertTrue(torch.equal(a['teacher_sigma'],(a['sigma']-.2*a['teacher_u']).clamp(0,1)))
        self.assertTrue(torch.equal(ts,torch.get_rng_state()))
        self.assertEqual(ps,random.getstate())
        after=np.random.get_state();self.assertEqual(ns[0],after[0]);np.testing.assert_array_equal(ns[1],after[1]);self.assertEqual(ns[2:],after[2:])

    def test_fixture_changes_repeat_and_role_and_rejects_bad_requests(self):
        _,a=fixtures.make_batches(self.arrays,'high',0,'update')
        _,b=fixtures.make_batches(self.arrays,'high',1,'update')
        self.assertNotEqual(a['tensors']['noise'],b['tensors']['noise'])
        for args in [('bad',0,'update'),('low',2,'update'),('low',0,'bad')]:
            with self.assertRaises(ValueError):fixtures.make_batches(self.arrays,*args)
        with self.assertRaises(ValueError):fixtures.make_batches(self.arrays,'low',0,'update',batch_size=255)
        bad=dict(self.arrays,labels=self.arrays['labels'][:-1])
        with self.assertRaises(ValueError):fixtures.make_batches(bad,'low',0,'update')

    def test_plan_is_32_serial_cells_and_safe_namespace(self):
        self.assertEqual(len(run.cells()),32)
        self.assertEqual(len(set(run.cells())),32)
        run.validate_run_key(run.KEY);run.validate_run_key(run.KEY+'_retry')
        for name in ('../escape','places365_sra_cosine_ablation_1k_v1',run.KEY+'/bad',run.KEY+'x'):
            with self.assertRaises(ValueError):run.validate_run_key(name)

    def test_result_rejects_missing_lambda_nonfinite_or_failed_restore(self):
        self.assertEqual(run.validate_result(tiny_result()),tiny_result())
        bad=tiny_result();bad['sanity']['restored']=False
        with self.assertRaises(ValueError):run.validate_result(bad)
        bad=tiny_result();del bad['shadow']['0.2']
        with self.assertRaises(ValueError):run.validate_result(bad)
        bad=tiny_result();bad['losses']['fm']=float('nan')
        with self.assertRaises(ValueError):run.validate_result(bad)

    def test_result_rejects_partial_or_empty_gradient_and_shadow_measurements(self):
        for mutation in ('empty_gradients','missing_early','missing_probe','missing_loss'):
            bad=tiny_result()
            if mutation=='empty_gradients':bad['gradients']={}
            elif mutation=='missing_early':del bad['gradients']['0.2']['early_shared']
            elif mutation=='missing_probe':del bad['shadow']['0.5']['probe_fm']
            else:del bad['losses']['alignment']
            with self.assertRaises(ValueError):run.validate_result(bad)

    def test_signed_cell_roundtrip_rejects_changed_fixture_or_result(self):
        protocol={'workflow':'signature','fixture':'A'}
        path=self.folder/'cell.json';result=tiny_result()
        payload=dict(status='COMPLETE',protocol=protocol,signature=run.base.signature(protocol),
                     result=result,result_sha256=run.base.signature(result))
        run.base.atomic_json(path,payload)
        self.assertEqual(run.verify_cell(path,protocol),payload)
        with self.assertRaises(ValueError):run.verify_cell(path,dict(protocol,fixture='B'))
        payload['result']['losses']['fm']=999
        run.base.atomic_json(path,payload)
        with self.assertRaises(ValueError):run.verify_cell(path,protocol)

    def test_serial_execute_restores_and_resumes_only_verified_completed_cells(self):
        selected=[('common50k','uniform',0),('common50k','mid',0),('lambda02','uniform',0)]
        sentinel=object()
        with mock.patch.object(run,'cells',return_value=selected),mock.patch.object(inputs,'load_state',return_value=(sentinel,sentinel,sentinel)) as loader,\
                mock.patch.object(inputs,'verify_unchanged') as verify,mock.patch.object(run.core,'diagnose',side_effect=lambda *a:tiny_result()) as diagnosis:
            run.execute(self.root,self.folder,self.cfg,self.arrays,device='cpu')
            self.assertEqual(loader.call_count,2);self.assertEqual(diagnosis.call_count,3);self.assertEqual(verify.call_count,3)
            run.execute(self.root,self.folder,self.cfg,self.arrays,device='cpu')
            self.assertEqual(loader.call_count,2);self.assertEqual(diagnosis.call_count,3)
            summary=run.summary(self.root,self.folder,self.cfg,self.arrays,'COMPLETE')
            self.assertEqual(summary['completed_cells'],3)

    def test_failed_cell_does_not_write_completed_json_or_mask_exception(self):
        selected=[('common50k','low',0)]
        with mock.patch.object(run,'cells',return_value=selected),mock.patch.object(inputs,'load_state',side_effect=RuntimeError('bad input')):
            with self.assertRaisesRegex(RuntimeError,'bad input'):
                run.execute(self.root,self.folder,self.cfg,self.arrays,device='cpu')
        self.assertEqual(list((self.folder/'cells').glob('*.json')),[])
        with mock.patch.object(run,'cells',return_value=selected):
            with self.assertRaises(ValueError):run.summary(self.root,self.folder,self.cfg,self.arrays,'COMPLETE')

    def test_collector_only_small_files_never_weights_and_preserves_source(self):
        selected=[('common50k','uniform',0)]
        update,probe,ur,pr=run.fixture_pair(self.arrays,'uniform',0)
        protocol=run.cell_protocol(self.cfg,*selected[0],ur,pr)
        path=self.folder/'cells'/run.cell_name(*selected[0]);path.parent.mkdir()
        result=tiny_result()
        run.base.atomic_json(path,dict(status='COMPLETE',protocol=protocol,signature=run.base.signature(protocol),
                            result=result,result_sha256=run.base.signature(result)))
        protected=self.root/'old.pt';protected.write_bytes(b'oldweights')
        unwanted=self.folder/'unexpected.pt';unwanted.write_bytes(b'newweightnotpacked')
        before=protected.read_bytes()
        with mock.patch.object(run,'cells',return_value=selected),mock.patch.object(inputs,'expected',return_value={'files':{}}):
            target=run.collect(self.root,self.folder,self.cfg,self.arrays,'COMPLETE')
        with tarfile.open(target) as tar:
            self.assertTrue(any(n.endswith('/summary.csv') for n in tar.getnames()))
            self.assertFalse(any(n.endswith('.pt') for n in tar.getnames()))
        self.assertEqual(protected.read_bytes(),before)
        latest=json.loads((self.root/'results'/(run.PREFIX+'_LATEST.json')).read_bytes())
        self.assertEqual(latest['status'],'COMPLETE')

    def test_input_stat_and_content_changes_rejected(self):
        path=self.root/'a.json';path.write_bytes(b'{}')
        receipt=dict(files={'a.json':inputs.verify_file(self.root,'a.json',hashlib.sha256(b'{}').hexdigest())})
        inputs.verify_unchanged(self.root,receipt,full=True)
        path.write_bytes(b'{ }')
        with self.assertRaises(ValueError):inputs.verify_unchanged(self.root,receipt)
        with self.assertRaises(ValueError):inputs.verify_file(self.root,'../a','no')

    def test_loader_uses_raw_teacher_and_preserves_complete_adam_without_restoring_training_rng(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.backbone=torch.nn.Linear(2,2);self.ap_head=torch.nn.Linear(2,2)
        def fresh(*args):
            model=Model()
            opt=torch.optim.AdamW([{'params':list(model.backbone.parameters())},
                                   {'params':list(model.ap_head.parameters())}],lr=2e-5,weight_decay=0.)
            for p in model.backbone.parameters():p.grad=torch.ones_like(p)
            opt.step();opt.zero_grad(set_to_none=True)
            for state in opt.state.values():state['step'].fill_(50000)
            return model,copy.deepcopy(model).eval().requires_grad_(False),opt,{'mature':'receipt'}
        model,teacher,opt,_=fresh()
        for p in model.parameters():p.grad=torch.ones_like(p)
        opt.step();opt.zero_grad(set_to_none=True)
        head_ids={id(p) for p in model.ap_head.parameters()}
        for p,state in opt.state.items():state['step'].fill_(999 if id(p) in head_ids else 51000)
        with torch.no_grad():teacher.backbone.weight.fill_(4);model.backbone.weight.fill_(3)
        signature='saved-signature'
        saved=dict(model=model.state_dict(),teacher=teacher.state_dict(),ema={k:torch.zeros_like(v) for k,v in model.state_dict().items()},
            optimizer=opt.state_dict(),rng={'do_not_restore':True},sampler={'unused':True},signature=signature,
            condition='lambda02',step=1000,local_step=1000,global_step=51000,initialization={'mature':'receipt'},
            teacher_ema_decay=.99,eval_ema_decay=.99)
        source=self.root/'source.pt';torch.save(saved,source)
        metadata=self.root/'metadata.json';metadata.write_text(json.dumps({'signature':signature}))
        receipt=dict(source_receipt=dict(source_relative='mature.pt',mature='receipt'),states={'lambda02':dict(
            checkpoint='source.pt',checkpoint_sha256=inputs.base.sha256(source),metadata='metadata.json',condition='lambda02')},
            files={'source.pt':inputs.verify_file(self.root,'source.pt',inputs.base.sha256(source))})
        # Initializer receipt contains the full real source receipt in production.
        def init(*args):
            m,t,o,_=fresh();return m,t,o,copy.deepcopy(receipt['source_receipt'])
        saved['initialization']=receipt['source_receipt'];torch.save(saved,source)
        receipt['states']['lambda02']['checkpoint_sha256']=inputs.base.sha256(source)
        receipt['files']['source.pt']=inputs.verify_file(self.root,'source.pt',inputs.base.sha256(source))
        torch.manual_seed(4);before=torch.get_rng_state().clone()
        with mock.patch.object(inputs.warm,'initialize',side_effect=init):
            m,t,o=inputs.load_state(self.root,'lambda02',receipt,'cpu')
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertTrue(torch.equal(m.backbone.weight,torch.full_like(m.backbone.weight,3)))
        self.assertTrue(torch.equal(t.backbone.weight,torch.full_like(t.backbone.weight,4)))
        self.assertEqual({float(s['step']) for p,s in o.state.items() if p in set(m.backbone.parameters())},{51000.})
        self.assertTrue(t.training is False)

    def test_slurm_is_single_gpu_offline_no_activation_and_no_training_phase(self):
        text=(ROOT/'scripts/places365_official_sit/slurm_sra_aux_strength.sh').read_text()
        self.assertIn('--gres=gpu:a100-sxm4-40gb:1',text)
        self.assertIn('"${MCR2DIFF_ENV}/bin/python"',text)
        self.assertNotIn('source activate',text);self.assertNotIn('local -n',text)
        self.assertIn('precheck|run|collect',text)
        self.assertNotIn('pip install',text)


if __name__=='__main__':unittest.main()
