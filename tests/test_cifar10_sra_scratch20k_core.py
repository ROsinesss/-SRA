"""Real tiny native-SRA RGB tests; these synthetic fixtures are not generation results."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from experiments.cifar10_sra_scratch20k import core,training,protocol as p

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(hidden=16,size=4,classes=10,heads=2,depth=12)


class ScratchCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='cifar_scratch_core_',dir=ROOT/'tmp')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        generator = np.random.default_rng(41)
        self.images = generator.integers(0,256,(25,4,4,3),dtype=np.uint8)
        self.labels = np.arange(25,dtype=np.int64)%10
        self.cfg = dict(seed=0,steps=20000,milestones=[1,3],model=SMALL,
            training=dict(copy.deepcopy(p.TRAIN),global_batch=8,micro_batch=4),data={'fixture':True})

    def equal(self,a,b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a,b),'tensor mismatch')
        elif isinstance(a,np.ndarray):
            np.testing.assert_array_equal(a,b)
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for key in a:self.equal(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.equal(x,y)
        else:self.assertEqual(a,b)

    def fresh(self,condition):
        m,t,e,o,r = core.initialize(condition,model_config=SMALL)
        return m,t,e,o,core.make_statistics(condition,dim=16),r

    def batches(self):
        return core.pixel_batches(self.images,self.labels,np.arange(8),4,'cpu')

    def snapshot(self,state):
        m,t,e,o,stats,_ = state
        return copy.deepcopy(dict(model=m.state_dict(),teacher=t.state_dict(),ema=e.state_dict(),
            optimizer=o.state_dict(),statistics=None if stats is None else stats.state_dict(),
            rng=training.LEGACY.capture_rng_state()))

    def advance(self,state,condition,step):
        m,t,e,o,stats,_ = state
        return core.update(m,t,e,o,self.batches(),condition,step,stats)

    def test_rgb_constructor_uses_matching_decoder_and_no_pretrained(self):
        m,t,e,o,r = core.initialize('baseline',model_config=SMALL)
        self.assertEqual(m.x_embedder.proj.in_channels,3)
        self.assertEqual(m.final_layer.linear.out_features,12)
        x,y = self.batches()[0]
        out,features,labels = m(x,torch.zeros(len(x)),y,ad=3)
        self.assertEqual(tuple(out.shape),(4,3,4,4))
        self.assertEqual(tuple(features.shape),(4,4,16))
        self.assertFalse(r['pretrained_loaded'])
        self.assertEqual(r['class_embedding_shape'],[11,16])
        self.assertFalse(o.state)
        self.assertIsNot(t,e)
        self.assertIsNot(t,m)
        self.equal(m.state_dict(),t.state_dict())
        self.equal(m.state_dict(),e.state_dict())
        self.assertFalse(any(v.requires_grad for net in (t,e) for v in net.parameters()))
        with self.assertRaises(ValueError):core.model_kwargs(dict(in_channels=4))
        with self.assertRaises(ValueError):core.model_kwargs(dict(hidden=16,hidden_size=32))

    def test_all_conditions_have_identical_initial_weights_head_and_rng(self):
        values = []
        for condition in core.CONDITIONS:
            state = self.fresh(condition)
            values.append((state[-1],self.snapshot(state)))
        self.equal(values[0],values[1])
        # Residual matrices are extra state, not a different random backbone.
        for key in ('model','teacher','ema','optimizer','rng'):
            self.equal(values[0][1][key],values[2][1][key])
        self.equal(values[0][0],values[2][0])

    def test_scratch_schedule_and_loss_are_fixed(self):
        for condition in core.CONDITIONS:
            for step in (1,1000,1001,1500,1999,2000,20000):
                want = 0 if condition=='baseline' else .2*min(max((step-1000)/1000,0),1)
                self.assertEqual(core.alignment_weight(condition,step),want)
        self.assertEqual(core.make_loss('sra').loss_type,'cos')
        self.assertEqual(core.make_loss('residual_top64').loss_type,'sml1')
        for bad in (0,20001,True,1.5):
            with self.assertRaises(ValueError):core.alignment_weight('sra',bad)

    def test_rgb_pixels_normalize_without_vae_or_augmentation(self):
        x,y = self.batches()[0]
        expected = torch.from_numpy(self.images[:4].copy()).permute(0,3,1,2).float()/127.5-1
        self.assertTrue(torch.equal(x,expected))
        self.assertEqual(y.dtype,torch.int64)
        np.testing.assert_array_equal(y.numpy(),self.labels[:4])
        with self.assertRaises(ValueError):core.pixel_batches(self.images.astype(np.float32),self.labels,np.arange(4),4,'cpu')

    def test_zero_weight_steps_match_fm_only_across_three_conditions(self):
        snapshots = []
        for condition in core.CONDITIONS:
            state = self.fresh(condition)
            value = self.advance(state,condition,1)
            self.assertEqual(value['alignment_weight'],0)
            self.assertFalse(value['head_has_grad'])
            self.assertTrue(value['teacher_gradients_absent'])
            self.assertTrue(value['evaluation_ema_gradients_absent'])
            self.assertTrue(all(parameter not in state[3].state for parameter in state[0].ap_head.parameters()))
            snapshots.append(self.snapshot(state))
        for key in ('model','teacher','ema','optimizer','rng'):
            self.equal(snapshots[0][key],snapshots[1][key])
            self.equal(snapshots[0][key],snapshots[2][key])

    def manual_update(self,state,condition,step):
        """Independent interpolation, head/teacher features and criterion calculation."""
        model,teacher,evaluation,opt,stats,_ = state
        model.train();teacher.eval();evaluation.eval()
        opt.zero_grad(set_to_none=True)
        if stats is not None:stats.begin_step()
        coefficient = core.alignment_weight(condition,step)
        fm_total = aux_total = 0.
        for images,labels in self.batches():
            sigma = torch.rand((len(images),1,1,1))
            sigma_teacher = torch.clamp(sigma-.2*torch.rand_like(sigma),0,1)
            noise = torch.randn_like(images)
            x = (1-sigma)*images+sigma*noise
            velocity,projected,actual_labels = model(x,1-sigma.flatten(),labels,ad=3)
            xt = (1-sigma_teacher)*images+sigma_teacher*noise
            captured = {}
            handle = teacher.blocks[2].register_forward_hook(lambda _m,_i,out:captured.update(shallow=out.detach())) if stats is not None else None
            try:
                with torch.no_grad():
                    raw = teacher(xt,1-sigma_teacher.flatten(),actual_labels,ad=11 if stats is not None else 8)[1]
                    if stats is not None:
                        cs = captured['shallow']-captured['shallow'].mean(1,keepdim=True)
                        cd = raw-raw.mean(1,keepdim=True)
                        target = (cd-cs@stats._A_device)@stats._W_device
                        stats.observe(cs,cd)
                    else:target = raw
            finally:
                if handle is not None:handle.remove()
            fm = ((-velocity-(noise-images))**2).mean()
            aux = (F.smooth_l1_loss(projected,target,beta=.05) if stats is not None
                   else 1-F.cosine_similarity(projected,target,dim=1).mean())
            loss = fm if coefficient==0 else fm+coefficient*aux
            (loss*.5).backward()
            fm_total += float(fm.detach())*.5;aux_total += float(aux.detach())*.5
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        core.base.upstream()[2](teacher,model,decay=.99)
        core.base.upstream()[2](evaluation,model,decay=.99)
        if stats is not None:stats.end_step(step)
        return fm_total,aux_total,float(norm)

    def test_positive_updates_match_independent_rgb_flow_cosine_and_residual_sl1(self):
        with mock.patch.object(core,'COLD_STEPS',1),mock.patch.object(core,'RAMP_STEPS',1):
            for condition in ('sra','residual_top64'):
                production = self.fresh(condition);self.advance(production,condition,1)
                prior = self.snapshot(production)
                reference = self.fresh(condition)
                for net,key in zip(reference[:3],('model','teacher','ema')):net.load_state_dict(prior[key])
                reference[3].load_state_dict(prior['optimizer'])
                if reference[4] is not None:reference[4].load_state_dict(prior['statistics'])
                training.LEGACY.restore_rng_state(prior['rng'])
                got = self.advance(production,condition,2)
                after = self.snapshot(production)
                training.LEGACY.restore_rng_state(prior['rng'])
                fm,aux,norm = self.manual_update(reference,condition,2)
                self.assertEqual(got['fm'],fm)
                self.assertAlmostEqual(got['alignment'],aux,places=7)
                self.assertAlmostEqual(got['preclip_grad_norm'],norm,places=7)
                # Different mean-association in the explicit formula can differ
                # at FP32 roundoff, so use a tight semantic comparison here.
                other = self.snapshot(reference)
                for key in ('model','teacher','ema'):
                    for name,value in after[key].items():
                        torch.testing.assert_close(value,other[key][name],rtol=1e-6,atol=1e-7)
                self.assertTrue(got['head_has_grad'])
                self.assertTrue(all(p in production[3].state for p in production[0].ap_head.parameters()))

    def test_residual_is_not_cosine_and_collects_every_global_token(self):
        state = self.fresh('residual_top64')
        first = self.advance(state,'residual_top64',1)
        self.assertEqual(first['statistics_after']['total_tokens'],8*4)
        self.assertEqual(first['statistics_after']['updates'],1)
        self.assertEqual(first['statistics_after']['transform_rank'],16)
        self.assertEqual(first['loss_type'],'sml1')
        self.assertEqual(first['smooth_l1_beta'],.05)
        self.assertIsNone(first['cosine_dim'])
        self.assertNotEqual(core.make_loss('residual_top64').loss_type,core.make_loss('sra').loss_type)

    def test_full_interrupted_train_equals_continuous_for_three_conditions(self):
        with mock.patch.object(core,'COLD_STEPS',1),mock.patch.object(core,'RAMP_STEPS',1):
            cfg = copy.deepcopy(self.cfg)
            cfg['training'].update(cold_steps=1,ramp_steps=1)
            for condition in core.CONDITIONS:
                uninterrupted = self.root/('full_'+condition)
                split = self.root/('split_'+condition)
                training.train(uninterrupted,cfg,condition,self.images,self.labels,3,'cpu')
                training.train(split,cfg,condition,self.images,self.labels,1,'cpu')
                training.train(split,cfg,condition,self.images,self.labels,3,'cpu')
                a = torch.load(training.folder(uninterrupted,condition)/'latest.pt',weights_only=False)
                b = torch.load(training.folder(split,condition)/'latest.pt',weights_only=False)
                self.equal(a,b)
                training.verify_checkpoint(split,cfg,condition,1)
                training.verify_checkpoint(split,cfg,condition,3)
                before = core.sha256(training.folder(split,condition)/'latest.pt')
                training.train(split,cfg,condition,self.images,self.labels,3,'cpu')
                self.assertEqual(core.sha256(training.folder(split,condition)/'latest.pt'),before)

    def test_resume_rejects_loss_lr_rng_and_matrix_corruption(self):
        condition = 'residual_top64'
        work = self.root/'resume'
        training.train(work,self.cfg,condition,self.images,self.labels,1,'cpu')
        location = training.folder(work,condition)
        original = torch.load(location/'latest.pt',weights_only=False)
        changes = [lambda x:x.pop('statistics'),lambda x:x.update(loss_type='cos'),
            lambda x:x.update(smooth_l1_beta=.1),lambda x:x.update(condition='sra'),
            lambda x:x['optimizer']['param_groups'][0].update(lr=2e-5),
            lambda x:x['optimizer']['param_groups'][1].update(lr=2e-5),
            lambda x:x['rng'].pop('torch_cpu'),lambda x:x['statistics'].update(updates=99)]
        for mutate in changes:
            value = copy.deepcopy(original);mutate(value)
            bad = self.root/'bad.pt';core.save_torch(bad,value)
            m,t,e,o,stats,receipt = self.fresh(condition)
            sampler = training.LEGACY.ShuffledMemmapSampler(len(self.images),0)
            with self.subTest(mutation=mutate),self.assertRaises((ValueError,KeyError)):
                training._restore(bad,original['training_signature'],receipt,m,t,e,o,sampler,stats,condition,20000)

    def test_checkpoint_sidecar_and_completed_files_detect_tampering(self):
        work = self.root/'checkpoint'
        training.train(work,self.cfg,'baseline',self.images,self.labels,1,'cpu')
        receipt,path = training.verify_checkpoint(work,self.cfg,'baseline',1)
        self.assertEqual(receipt['step'],1)
        payload = torch.load(path,weights_only=False)
        self.assertEqual(payload['condition'],'baseline')
        self.assertIn('ema',payload)
        sidecar = path.with_suffix('.json')
        altered = json.loads(sidecar.read_bytes());altered['step']=2
        core.atomic_json(sidecar,altered)
        with self.assertRaises(ValueError):training.verify_checkpoint(work,self.cfg,'baseline',1)

    def test_latest_at_milestone_finishes_interrupted_export_without_another_update(self):
        with mock.patch.object(core,'COLD_STEPS',1),mock.patch.object(core,'RAMP_STEPS',1):
            cfg = copy.deepcopy(self.cfg)
            cfg['training'].update(cold_steps=1,ramp_steps=1)
            for condition in core.CONDITIONS:
                full = self.root/('export_reference_'+condition)
                recovered = self.root/('export_recovered_'+condition)
                training.train(full,cfg,condition,self.images,self.labels,3,'cpu')
                original = training.folder(full,condition)
                destination = training.folder(recovered,condition)
                destination.mkdir(parents=True)
                # Simulate a preemption after latest.pt was committed but before
                # any milestone exports. Nothing is deleted, even in this fixture.
                for name in ('metadata.json','latest.pt'):
                    shutil.copy2(original/name,destination/name)
                shutil.copytree(original/'records',destination/'records')
                self.assertFalse((destination/'checkpoint_0000003.pt').exists())
                self.assertFalse((destination/'checkpoint_0000003.json').exists())
                self.assertFalse((destination/'STEP_0000003_DONE.json').exists())
                latest_hash = core.sha256(destination/'latest.pt')
                saved = torch.load(destination/'latest.pt',weights_only=False)
                torch.rand(7)  # caller RNG must not leak into restored export
                with mock.patch.object(core,'update',side_effect=AssertionError('must not advance optimizer')):
                    training.train(recovered,cfg,condition,self.images,self.labels,3,'cpu')
                self.assertEqual(core.sha256(destination/'latest.pt'),latest_hash)
                self.equal(saved['rng'],training.LEGACY.capture_rng_state())
                reference = torch.load(original/'checkpoint_0000003.pt',weights_only=False)
                exported = torch.load(destination/'checkpoint_0000003.pt',weights_only=False)
                self.equal(reference,exported)
                self.equal(saved,torch.load(destination/'latest.pt',weights_only=False))
                training.verify_checkpoint(recovered,cfg,condition,3)

    def test_optimizer_and_protocol_reject_changed_configuration(self):
        state = self.fresh('sra')
        state[3].param_groups[1]['lr']=2e-5
        with self.assertRaises(ValueError):self.advance(state,'sra',1)
        for name,value in (('lr',2e-5),('cold_steps',200),('eval_ema_decay',.9999),('micro_batch',3)):
            cfg = copy.deepcopy(self.cfg);cfg['training'][name]=value
            with self.subTest(name=name),self.assertRaises(ValueError):training.training_protocol(cfg,'sra')

    def test_discarded_smoke_checks_cold_updates_and_auxiliary_backward_separately(self):
        for condition in core.CONDITIONS:
            value = core.smoke(condition,self.images,self.labels,'cpu',SMALL)
            self.assertEqual(value['status'],'PASS')
            self.assertEqual(len(value['updates']),2)
            self.assertTrue(all(v['alignment_weight']==0 for v in value['updates']))
            self.assertEqual(value['auxiliary_probe']['head_has_grad'],condition!='baseline')
            self.assertTrue(value['auxiliary_probe']['no_optimizer_step'])
            self.assertTrue(value['auxiliary_probe']['all_model_states_unchanged'])


if __name__=='__main__':
    unittest.main()
