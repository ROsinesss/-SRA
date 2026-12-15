"""Tiny real official-SRA updates, dual EMA arithmetic and exact interruption.

The fixture populates Adam with ONE FM update and relabels counters50000;
it does not pretend to train a mature model or predict FID.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from experiments.sra_cosine_teacher_1k import core

ROOT = Path(__file__).resolve().parents[1]


class CosineTeacherCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='cosine_teacher_', dir=ROOT/'tmp')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        rng = np.random.default_rng(139)
        self.arrays = dict(latents=rng.standard_normal((530,4,4,4), dtype=np.float32),
            labels=np.arange(530, dtype=np.int64)%3)
        self.rows = np.arange(530, dtype=np.int64)
        self.source = self.root/'source/mature.pt'
        self.source.parent.mkdir()
        model, teacher, _, opt = self.new_model()
        core.seed_all(71)
        x = torch.from_numpy(self.arrays['latents'][:4].copy())
        y = torch.from_numpy(self.arrays['labels'][:4].copy())
        core.fast.update(model, teacher, opt, [(x,y)], 'baseline', 1)
        for value in opt.state.values():
            value['step'].fill_(50000)
        self.mature = copy.deepcopy(dict(model=model.state_dict(), optimizer=opt.state_dict()))
        core.save_torch(self.source, self.mature)
        self.receipt = dict(source_sha256=core.sha256(self.source), source_step=50000,
            mode='one tiny FM update; synthetic mature counter only')
        self.cfg = dict(version='tiny_cosine_teacher_fixture', steps=3, origin_step=50000, seed=0,
            initial_checkpoint='source/mature.pt', source_receipt=self.receipt,
            optimizer=dict(lr=2e-5, clip=1., global_batch=256, micro_batch=8),
            alignment=dict(type='cos', coefficient=.5, warmup_updates=200, cosine_dim=1,
                eval_ema_decay=.99, teacher_decays=dict(core.TEACHER_DECAYS)))

    def new_model(self):
        core.seed_all(48)
        model = core.base.make_model('cpu', hidden=16, size=4, classes=3, heads=2, depth=12)
        with torch.no_grad():
            for block in model.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            model.final_layer.linear.weight.normal_(std=.02)
        head = list(model.ap_head.parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        opt = torch.optim.AdamW([{'params':backbone}, {'params':head}],
            lr=2e-5, betas=(.9,.999), eps=1e-8, weight_decay=0., foreach=None)
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        return model, teacher, copy.deepcopy(teacher), opt

    def initialize(self, checkpoint=None, device='cpu'):
        model, teacher, ema, opt = self.new_model()
        for net in (model, teacher, ema):
            net.load_state_dict(self.mature['model'])
        opt.load_state_dict(copy.deepcopy(self.mature['optimizer']))
        return model, teacher, ema, opt, copy.deepcopy(self.receipt)

    def fresh(self):
        model, teacher, ema, opt, _ = self.initialize()
        core.seed_all(0)
        sampler = core.legacy.ShuffledMemmapSampler(len(self.rows), 0)
        return model, teacher, ema, opt, sampler

    def batches(self, sampler):
        ids = self.rows[sampler.next_indices(256)]
        return [(torch.from_numpy(self.arrays['latents'][r].copy()),
                 torch.from_numpy(self.arrays['labels'][r].copy()))
                for r in (ids[o:o+8] for o in range(0,256,8))]

    def advance(self, state, condition, step):
        model, teacher, ema, opt, sampler = state
        return core.update(model, teacher, ema, opt, self.batches(sampler), condition, step)

    def snapshot(self, state):
        model, teacher, ema, opt, sampler = state
        return copy.deepcopy(dict(model=model.state_dict(), teacher=teacher.state_dict(),
            ema=ema.state_dict(), optimizer=opt.state_dict(), sampler=sampler.state_dict(),
            rng=core.legacy.capture_rng_state()))

    def equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a,b), 'tensor mismatch')
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a,b)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(),b.keys())
            for key in a: self.equal(a[key],b[key])
        elif isinstance(a,(tuple,list)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b): self.equal(x,y)
        else:
            self.assertEqual(a,b)

    def test_schedule_and_config_reject_unapproved_changes(self):
        for condition in core.CONDITIONS:
            for step, want in ((1,0.),(199,.5*198/199),(200,.5),(1000,.5)):
                self.assertAlmostEqual(core.alignment_weight(condition,step),want)
            protocol = core.training_protocol(self.cfg,condition)
            self.assertEqual(protocol['global_step'],50003)
            self.assertEqual(protocol['teacher_ema_decay'],core.TEACHER_DECAYS[condition])
            self.assertEqual(protocol['eval_ema_decay'],.99)
        for bad in (0,-1,True,1.5,'1'):
            with self.assertRaises(ValueError): core.alignment_weight(core.CONDITIONS[0],bad)
        with self.assertRaises(ValueError): core.teacher_decay('sra')
        for name,value in (('cosine_dim',-1),('coefficient',.2),('warmup_updates',100),
                           ('eval_ema_decay',.985),('type','sml1')):
            cfg=copy.deepcopy(self.cfg);cfg['alignment'][name]=value
            with self.assertRaises(ValueError): core.training_protocol(cfg,core.CONDITIONS[0])
        for name,value in (('steps',1001),('steps',True),('origin_step',0),('source_receipt',{})):
            cfg=copy.deepcopy(self.cfg);cfg[name]=value
            with self.assertRaises(ValueError): core.training_protocol(cfg,core.CONDITIONS[0])

    def test_official_cosine_dim1_value_and_gradient_not_channel_cosine(self):
        core.seed_all(17)
        a=torch.randn(2,7,16,requires_grad=True)
        b=torch.randn_like(a)
        criterion=core.make_loss()
        got=criterion.criterion(a,b,loss_type=criterion.loss_type)
        expected=1-F.cosine_similarity(a,b,dim=1)
        self.assertEqual(got.shape,(2,16))
        self.assertTrue(torch.equal(got,expected))
        grad=torch.autograd.grad(got.mean(),a,retain_graph=True)[0]
        want=torch.autograd.grad(expected.mean(),a)[0]
        self.assertTrue(torch.equal(grad,want))
        self.assertGreater(abs(float(got.mean())-float((1-F.cosine_similarity(a,b,dim=-1)).mean())),1e-3)
        self.assertEqual((criterion.block_out_s,criterion.block_out_t,criterion.t_max),(3,8,.2))
        self.assertEqual(criterion.path_type,'linear')

    def test_dual_ema_initialized_without_changing_source_receipt(self):
        model,teacher,_,opt,receipt=self.initialize()
        with mock.patch.object(core.warm,'initialize',return_value=(model,teacher,opt,receipt)):
            a,b,c,d,r=core.initialize(self.source,'cpu')
        self.assertIsNot(b,c)
        self.assertIs(r,receipt)
        core.fast.assert_initial_sync(a,b)
        core.fast.assert_initial_sync(a,c)
        self.assertFalse(c.training)
        self.assertTrue(all(not p.requires_grad for p in c.parameters()))

    def test_first_step_identical_raw_and_eval_ema_but_faster_teacher(self):
        snapshots=[]
        for condition in core.CONDITIONS:
            state=self.fresh()
            model,teacher,ema,opt,_=state
            self.assertTrue(all(p.grad is None for p in model.ap_head.parameters()))
            before=copy.deepcopy(teacher.state_dict())
            row=self.advance(state,condition,1)
            self.assertEqual(row['alignment_weight'],0.)
            self.assertFalse(row['head_has_grad'])
            self.assertTrue(all(p not in opt.state for p in model.ap_head.parameters()))
            self.assertTrue(all(p.grad is None for net in (teacher,ema) for p in net.parameters()))
            expected=copy.deepcopy(teacher)
            expected.load_state_dict(before)
            core.base.upstream()[2](expected,model,decay=core.teacher_decay(condition))
            self.equal(expected.state_dict(),teacher.state_dict())
            if condition == 'cos_ema099': self.equal(teacher.state_dict(),ema.state_dict())
            else: self.assertTrue(any(not torch.equal(teacher.state_dict()[k],v) for k,v in ema.state_dict().items()))
            snapshots.append(self.snapshot(state))
        for name in ('model','ema','optimizer','sampler','rng'):
            self.equal(snapshots[0][name],snapshots[1][name])

    def test_first_zero_weight_step_matches_existing_fm_baseline(self):
        model,teacher,_,opt,sampler=self.fresh()
        core.fast.update(model,teacher,opt,self.batches(sampler),'baseline',1)
        expected=copy.deepcopy(dict(model=model.state_dict(),ema=teacher.state_dict(),
            optimizer=opt.state_dict(),sampler=sampler.state_dict(),rng=core.legacy.capture_rng_state()))
        for condition in core.CONDITIONS:
            state=self.fresh()
            self.advance(state,condition,1)
            actual=self.snapshot(state)
            self.equal(expected,{name:actual[name] for name in expected})

    def test_positive_update_matches_independent_official_arithmetic_and_once_per_global_batch(self):
        for condition in core.CONDITIONS:
            state=self.fresh()
            model,teacher,ema,opt,sampler=state
            self.advance(state,condition,1)
            batches=self.batches(sampler)[:2]
            # Unequal microbatches exercise accumulation normalization too.
            batches[1]=(batches[1][0][:3],batches[1][1][:3])
            before=self.snapshot(state)
            model.train();teacher.eval();opt.zero_grad(set_to_none=True)
            loss_cls=core.base.upstream()[0].SRALoss
            criterion=loss_cls(prediction='v',path_type='linear',weighting='uniform',
                block_out_s=3,block_out_t=8,t_max=.2,loss_type='cos')
            for x,y in batches:
                fm,aux=criterion(core.base.ReferenceClock(model),x,core.base.ReferenceClock(teacher),y)
                ((fm.mean()+.5*aux.mean())*(len(x)/11)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            core.base.upstream()[2](teacher,model,decay=core.teacher_decay(condition))
            core.base.upstream()[2](ema,model,decay=.99)
            expected=self.snapshot(state)
            for net,key in ((model,'model'),(teacher,'teacher'),(ema,'ema')):net.load_state_dict(before[key])
            opt.load_state_dict(before['optimizer']);sampler.load_state_dict(before['sampler'])
            core.legacy.restore_rng_state(before['rng'])
            original=core.base.upstream()[2]
            with mock.patch.object(core.base,'upstream',return_value=(*core.base.upstream()[:2],mock.Mock(wraps=original))) as up:
                row=core.update(model,teacher,ema,opt,batches,condition,200)
                self.assertEqual(up.return_value[2].call_count,2)
            self.equal(expected,self.snapshot(state))
            self.assertTrue(row['head_has_grad'])
            self.assertEqual(row['alignment_weight'],.5)

    def test_evaluation_ema_does_not_supply_training_targets(self):
        expected=None
        for poison in (False,True):
            state=self.fresh()
            if poison:
                with torch.no_grad():
                    for p in state[2].parameters():p.add_(3.)
            self.advance(state,'cos_ema0985',200)
            got=self.snapshot(state)
            got.pop('ema')
            if expected is None:expected=got
            else:self.equal(expected,got)

    def test_interrupted_training_restores_both_emas_adam_sampler_and_all_rng_exactly(self):
        source_hash=core.sha256(self.source)
        for condition in core.CONDITIONS:
            state=self.fresh()
            for step in (1,2,3):self.advance(state,condition,step)
            expected=self.snapshot(state)
            run=self.root/'results'/condition
            actual_update=core.update
            def interrupted(*args):
                if args[-1] == 2:raise RuntimeError('intentional interruption')
                return actual_update(*args)
            with mock.patch.object(core,'initialize',side_effect=self.initialize),mock.patch.object(core,'update',side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,'intentional interruption'):
                    core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
            path=run/'train/sra/latest.pt'
            self.assertEqual(torch.load(path,weights_only=False)['local_step'],1)
            core.seed_all(971);torch.randn(11);np.random.normal(size=11)
            with mock.patch.object(core,'initialize',side_effect=self.initialize):
                core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
            saved=torch.load(path,weights_only=False)
            self.equal(expected,{key:saved[key] for key in expected})
            done=core.verified_training(path.parent,core.training_protocol(self.cfg,condition))
            self.assertEqual(done['global_step'],50003)
            final=torch.load(path.parent/'checkpoint_final.pt',weights_only=True)
            for name in ('model','teacher','ema'):self.equal(final[name],saved[name])
            with mock.patch.object(core,'initialize',side_effect=AssertionError('must skip')):
                core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
        self.assertEqual(source_hash,core.sha256(self.source))

    def test_resume_fails_closed_for_missing_teacher_or_different_ema_and_optimizer(self):
        condition='cos_ema0985'
        state=self.fresh();self.advance(state,condition,1)
        original=dict(step=1,local_step=1,global_step=50001,signature='a'*64,
            initialization=self.receipt,condition=condition,teacher_ema_decay=.985,
            eval_ema_decay=.99,**self.snapshot(state))
        path=self.root/'resume.pt'
        for change in ('missing_teacher','missing_ema','bad_decay','bad_eval_decay','missing_rng','bad_adam','bad_global','bad_sampler'):
            saved=copy.deepcopy(original)
            if change.startswith('missing_'):
                name=change[len('missing_'):]
                if name=='rng':del saved['rng']['torch_cpu']
                else:del saved[name]
            elif change=='bad_decay':saved['teacher_ema_decay']=.99
            elif change=='bad_eval_decay':saved['eval_ema_decay']=.985
            elif change=='bad_adam':next(iter(saved['optimizer']['state'].values()))['step'].fill_(17)
            elif change=='bad_global':saved['global_step']=1
            elif change=='bad_sampler':saved['sampler']['perm'].zero_()
            core.save_torch(path,saved)
            with self.subTest(change=change),self.assertRaises((ValueError,KeyError)):
                core._restore(path,'a'*64,self.receipt,*self.fresh(),condition,3)


if __name__ == '__main__':
    unittest.main()
