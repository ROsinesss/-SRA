"""Real tiny official-SRA combination updates and exact full-state resume.

The mature fixture is ONE real FM update with Adam counters relabelled50000,
not a trained50K model and not evidence of FID. Production source is unchanged.
"""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from experiments.sra_cosine_combo_1k import core
from experiments.sra_cosine_ablation_1k import core as controls
from experiments.sra_cosine_teacher_1k import core as previous

ROOT=Path(__file__).resolve().parents[1]
REAL_INITIALIZE=core.initialize
CONTROL_INITIALIZE=controls.initialize


class CosineCombinationCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='cosine_combo_',dir=ROOT/'tmp')
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name).resolve()
        rng=np.random.default_rng(139)
        self.arrays=dict(latents=rng.standard_normal((530,4,4,4),dtype=np.float32),
            labels=np.arange(530,dtype=np.int64)%3)
        self.rows=np.arange(530,dtype=np.int64)
        self.source=self.root/'source/mature.pt'
        self.source.parent.mkdir()
        model,teacher,_,opt=self.new_model()
        core.seed_all(71)
        x=torch.from_numpy(self.arrays['latents'][:4].copy())
        y=torch.from_numpy(self.arrays['labels'][:4].copy())
        core.fast.update(model,teacher,opt,[(x,y)],'baseline',1)
        for value in opt.state.values():value['step'].fill_(50000)
        self.mature=copy.deepcopy(dict(model=model.state_dict(),optimizer=opt.state_dict()))
        core.save_torch(self.source,self.mature)
        self.receipt=dict(source_sha256=core.sha256(self.source),source_step=50000,
            mode='one tiny FM update; synthetic mature counter only')
        self.cfg=dict(version='tiny_cosine_combo_fixture',steps=3,origin_step=50000,seed=0,
            initial_checkpoint='source/mature.pt',source_receipt=self.receipt,
            optimizer=dict(lr=2e-5,clip=1.,global_batch=256,micro_batch=8),
            head_learning_rates=dict(core.HEAD_LRS),
            alignment=dict(type='cos',coefficients=dict(core.MAX_ALIGNMENTS),warmup_updates=200,
                cosine_dim=1,eval_ema_decay=.99,teacher_decays=dict(core.TEACHER_DECAYS)))

    def new_model(self):
        core.seed_all(48)
        model=core.base.make_model('cpu',hidden=16,size=4,classes=3,heads=2,depth=12)
        with torch.no_grad():
            for block in model.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.02)
                block.adaLN_modulation[-1].bias.normal_(std=.02)
            model.final_layer.linear.weight.normal_(std=.02)
        head=list(model.ap_head.parameters())
        head_ids={id(p) for p in head}
        backbone=[p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
        opt=torch.optim.AdamW([{'params':backbone},{'params':head}],lr=2e-5,
            betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=None)
        teacher=copy.deepcopy(model).eval().requires_grad_(False)
        return model,teacher,copy.deepcopy(teacher),opt

    def source_initialize(self,checkpoint=None,device='cpu'):
        model,teacher,_,opt=self.new_model()
        model.load_state_dict(self.mature['model'])
        teacher.load_state_dict(self.mature['model'])
        opt.load_state_dict(copy.deepcopy(self.mature['optimizer']))
        return model,teacher,opt,copy.deepcopy(self.receipt)

    def initialize(self,checkpoint,condition,device='cpu'):
        with mock.patch.object(core.warm,'initialize',side_effect=self.source_initialize):
            return REAL_INITIALIZE(checkpoint,condition,device)

    def fresh(self,condition):
        model,teacher,ema,opt,_=self.initialize(self.source,condition)
        core.seed_all(0)
        return model,teacher,ema,opt,core.legacy.ShuffledMemmapSampler(len(self.rows),0)

    def batches(self,sampler):
        ids=self.rows[sampler.next_indices(256)]
        return [(torch.from_numpy(self.arrays['latents'][r].copy()),torch.from_numpy(self.arrays['labels'][r].copy()))
            for r in (ids[o:o+8] for o in range(0,256,8))]

    def advance(self,state,condition,step):
        model,teacher,ema,opt,sampler=state
        return core.update(model,teacher,ema,opt,self.batches(sampler),condition,step)

    def snapshot(self,state):
        model,teacher,ema,opt,sampler=state
        return copy.deepcopy(dict(model=model.state_dict(),teacher=teacher.state_dict(),ema=ema.state_dict(),
            optimizer=opt.state_dict(),sampler=sampler.state_dict(),rng=core.legacy.capture_rng_state()))

    def equal(self,a,b):
        if torch.is_tensor(a):self.assertTrue(torch.equal(a,b),'tensor mismatch')
        elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for k in a:self.equal(a[k],b[k])
        elif isinstance(a,(tuple,list)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.equal(x,y)
        else:self.assertEqual(a,b)

    def test_protocol_schedule_and_rejection_of_unapproved_changes(self):
        for condition in core.CONDITIONS:
            for k in (1,199,200,1000):
                expected=core.MAX_ALIGNMENTS[condition]*min((k-1)/199,1.)
                self.assertEqual(core.alignment_weight(condition,k),expected)
            p=core.training_protocol(self.cfg,condition)
            self.assertEqual((p['global_step'],p['teacher_ema_decay'],p['eval_ema_decay']),(50003,.99,.99))
            self.assertEqual(p['head_lr'],core.HEAD_LRS[condition])
            self.assertEqual(p['auxiliary_max'],core.MAX_ALIGNMENTS[condition])
            self.assertEqual(p['backbone_lr'],2e-5)
        for name,value in (('coefficient',.8),('dim',-1),('warmup',100),('head_lr',2e-5),('main_lr',1e-4)):
            cfg=copy.deepcopy(self.cfg)
            if name=='coefficient':cfg['alignment']['coefficients']['combo']=value
            elif name=='dim':cfg['alignment']['cosine_dim']=value
            elif name=='warmup':cfg['alignment']['warmup_updates']=value
            elif name=='head_lr':cfg['head_learning_rates']['combo']=value
            else:cfg['optimizer']['lr']=value
            with self.subTest(name=name),self.assertRaises(ValueError):core.training_protocol(cfg,'combo')
        for bad in (0,-1,True,1.5,'1'):
            with self.assertRaises(ValueError):core.alignment_weight('combo',bad)

    def test_initialize_changes_only_head_lr_and_preserves_backbone_adam_and_all_weights(self):
        before=copy.deepcopy(self.mature)
        for condition in core.CONDITIONS:
            model,teacher,ema,opt,receipt=self.initialize(self.source,condition)
            self.equal(receipt,self.receipt)
            for net in (model,teacher,ema):self.equal(net.state_dict(),before['model'])
            self.assertIsNot(teacher,ema)
            self.assertTrue(all(a.data_ptr()!=b.data_ptr() for a,b in zip(teacher.parameters(),ema.parameters())))
            want=copy.deepcopy(before['optimizer'])
            want['param_groups'][1]['lr']=core.HEAD_LRS[condition]
            self.equal(opt.state_dict(),want)
            self.assertEqual(core.effective_lrs(model,opt,condition),dict(backbone=2e-5,head=core.HEAD_LRS[condition]))
            self.assertTrue(all(p not in opt.state for p in model.ap_head.parameters()))

    def test_optimizer_roles_and_runtime_lr_are_fail_closed(self):
        model,_,_,opt,_=self.fresh('combo')
        opt.param_groups[0]['lr']=1e-4
        with self.assertRaises(ValueError):core.effective_lrs(model,opt,'combo')
        opt.param_groups[0]['lr']=2e-5
        opt.param_groups[1]['params'][0],opt.param_groups[0]['params'][0]=opt.param_groups[0]['params'][0],opt.param_groups[1]['params'][0]
        with self.assertRaises(ValueError):core.effective_lrs(model,opt,'combo')

    def test_first_zero_weight_step_matches_existing_cosine_control(self):
        model,teacher,ema,opt,sampler=self.control_state('lambda02')
        previous.update(model,teacher,ema,opt,self.batches(sampler),'cos_ema099',1)
        expected=self.snapshot((model,teacher,ema,opt,sampler))
        for condition in core.CONDITIONS:
            state=self.fresh(condition);row=self.advance(state,condition,1)
            got=self.snapshot(state)
            got['optimizer']['param_groups'][1]['lr']=2e-5
            self.equal(expected,got)
            self.assertFalse(row['head_has_grad'])
            self.assertEqual(row['alignment_weight'],0.)

    def control_state(self,condition):
        with mock.patch.object(core.warm,'initialize',side_effect=self.source_initialize):
            model,teacher,ema,opt,_=CONTROL_INITIALIZE(self.source,condition,'cpu')
        core.seed_all(0)
        return model,teacher,ema,opt,core.legacy.ShuffledMemmapSampler(len(self.rows),0)

    def test_combination_uses_A_strength_and_B_head_lr_without_changing_backbone_or_adam(self):
        old=self.control_state('lambda02')
        model,teacher,ema,opt,sampler=old
        controls.update(model,teacher,ema,opt,self.batches(sampler),'lambda02',1)
        old_row=controls.update(model,teacher,ema,opt,self.batches(sampler),'lambda02',2)
        expected=self.snapshot(old)
        new=self.fresh('combo')
        self.advance(new,'combo',1);row=self.advance(new,'combo',2)
        got=self.snapshot(new)
        self.assertEqual(row['alignment_weight'],old_row['alignment_weight'])
        self.assertEqual(row['fm'],old_row['fm'])
        self.assertEqual(row['alignment'],old_row['alignment'])
        self.assertTrue(any(not torch.equal(got['model'][k],v) for k,v in expected['model'].items() if k.startswith('ap_head.')))
        for name in ('model','teacher','ema'):
            self.equal({k:v for k,v in got[name].items() if not k.startswith('ap_head.')},
                       {k:v for k,v in expected[name].items() if not k.startswith('ap_head.')})
        self.equal(got['optimizer']['state'],expected['optimizer']['state'])
        self.assertEqual(row['optimizer_lrs'],dict(backbone=2e-5,head=1e-4))

    def test_combination_vs_B_keeps_head_lr_and_changes_only_auxiliary_strength(self):
        old=self.control_state('headlr1e4')
        model,teacher,ema,opt,sampler=old
        controls.update(model,teacher,ema,opt,self.batches(sampler),'headlr1e4',1)
        zero=self.snapshot(old)
        old_row=controls.update(model,teacher,ema,opt,self.batches(sampler),'headlr1e4',2)
        expected=self.snapshot(old)
        new=self.fresh('combo')
        self.advance(new,'combo',1)
        self.equal(zero,self.snapshot(new))
        row=self.advance(new,'combo',2)
        got=self.snapshot(new)
        self.assertEqual(row['optimizer_lrs'],old_row['optimizer_lrs'])
        self.assertEqual(row['fm'],old_row['fm'])
        self.assertEqual(row['alignment'],old_row['alignment'])
        self.assertAlmostEqual(old_row['weighted_alignment'],2.5*row['weighted_alignment'],places=14)
        self.assertTrue(any(not torch.equal(got['model'][k],v) for k,v in expected['model'].items()
                            if not k.startswith('ap_head.')))
        self.assertEqual(row['teacher_ema_decay'],old_row['teacher_ema_decay'])
        self.assertEqual(row['eval_ema_decay'],old_row['eval_ema_decay'])

    def test_positive_update_matches_direct_official_reference(self):
        for condition in core.CONDITIONS:
            state=self.fresh(condition)
            model,teacher,ema,opt,sampler=state
            batches=self.batches(sampler)[:2]
            batches[1]=(batches[1][0][:3],batches[1][1][:3])
            before=self.snapshot(state)
            model.train();teacher.eval();opt.zero_grad(set_to_none=True)
            criterion=core.base.upstream()[0].SRALoss(prediction='v',path_type='linear',weighting='uniform',
                block_out_s=3,block_out_t=8,t_max=.2,loss_type='cos')
            for x,y in batches:
                fm,aux=criterion(core.base.ReferenceClock(model),x,core.base.ReferenceClock(teacher),y)
                ((fm.mean()+core.MAX_ALIGNMENTS[condition]*aux.mean())*(len(x)/11)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            core.base.upstream()[2](teacher,model,decay=.99)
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
            self.assertEqual(row['alignment_weight'],core.MAX_ALIGNMENTS[condition])
            self.assertTrue(all(p.grad is None for net in (teacher,ema) for p in net.parameters()))

    def test_exact_full_state_resume_preserves_head_lr_and_local_warmup(self):
        source_hash=core.sha256(self.source)
        for condition in core.CONDITIONS:
            state=self.fresh(condition)
            for k in (1,2,3):self.advance(state,condition,k)
            expected=self.snapshot(state)
            run=self.root/'results'/condition
            actual=core.update
            def interrupted(*args):
                if args[-1]==2:raise RuntimeError('intentional interruption')
                return actual(*args)
            with mock.patch.object(core,'initialize',side_effect=self.initialize),mock.patch.object(core,'update',side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,'intentional interruption'):
                    core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
            path=run/'train/sra/latest.pt'
            self.assertEqual(torch.load(path,weights_only=False)['local_step'],1)
            core.seed_all(971);torch.randn(11);np.random.normal(size=11)
            with mock.patch.object(core,'initialize',side_effect=self.initialize):
                core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
            saved=torch.load(path,weights_only=False)
            self.equal(expected,{k:saved[k] for k in expected})
            done=core.verified_training(path.parent,core.training_protocol(self.cfg,condition))
            self.assertEqual(done['global_step'],50003)
            final=torch.load(path.parent/'checkpoint_final.pt',weights_only=True)
            for key in ('model','teacher','ema'):self.equal(final[key],saved[key])
            self.assertEqual(saved['optimizer']['param_groups'][1]['lr'],core.HEAD_LRS[condition])
            with mock.patch.object(core,'initialize',side_effect=AssertionError('must skip')):
                core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
        self.assertEqual(source_hash,core.sha256(self.source))

    def test_resume_rejects_wrong_head_lr_condition_adam_or_missing_teacher(self):
        condition='combo'
        state=self.fresh(condition);self.advance(state,condition,1)
        original=dict(step=1,local_step=1,global_step=50001,signature='a'*64,initialization=self.receipt,
            condition=condition,teacher_ema_decay=.99,eval_ema_decay=.99,**self.snapshot(state))
        path=self.root/'resume.pt'
        for change in ('head_lr','main_lr','missing_teacher','missing_rng','condition_A','condition_B','adam_step'):
            saved=copy.deepcopy(original)
            if change=='head_lr':saved['optimizer']['param_groups'][1]['lr']=2e-5
            elif change=='main_lr':saved['optimizer']['param_groups'][0]['lr']=1e-4
            elif change=='missing_teacher':del saved['teacher']
            elif change=='missing_rng':del saved['rng']['torch_cpu']
            elif change=='condition_A':saved['condition']='lambda02'
            elif change=='condition_B':saved['condition']='headlr1e4'
            else:next(iter(saved['optimizer']['state'].values()))['step'].fill_(17)
            core.save_torch(path,saved)
            with self.subTest(change=change),self.assertRaises((ValueError,KeyError)):
                core._restore(path,'a'*64,self.receipt,*self.fresh(condition),condition,3)

    def test_final_counter_contract_requires_backbone51000_and_head999(self):
        # Only a serialization/counter boundary fixture. The weights have two
        # tiny real updates, NOT1000 steps of trained Places365 evidence.
        state=self.fresh('combo')
        self.advance(state,'combo',1);self.advance(state,'combo',2)
        saved=dict(step=1000,local_step=1000,global_step=51000,signature='b'*64,
            initialization=self.receipt,condition='combo',teacher_ema_decay=.99,
            eval_ema_decay=.99,**self.snapshot(state))
        head_ids=set(saved['optimizer']['param_groups'][1]['params'])
        for identifier,value in saved['optimizer']['state'].items():
            value['step'].fill_(999 if identifier in head_ids else 51000)
        path=self.root/'final_counter_fixture.pt'
        core.save_torch(path,saved)
        restored=self.fresh('combo')
        self.assertEqual(core._restore(path,'b'*64,self.receipt,*restored,'combo',1000),1000)
        self.equal(self.snapshot(restored),{k:saved[k] for k in self.snapshot(restored)})
        for identifier,value in saved['optimizer']['state'].items():
            if identifier in head_ids:value['step'].fill_(1000)
        core.save_torch(path,saved)
        with self.assertRaises(ValueError):
            core._restore(path,'b'*64,self.receipt,*self.fresh('combo'),'combo',1000)


if __name__=='__main__':unittest.main()


