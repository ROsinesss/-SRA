"""Real tiny official-SRA updates, residual transforms and exact resume.

The mature fixture has one real FM update and synthetic Adam counter50000.
It is not a pretrained50K model or evidence of generation quality.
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

from experiments.sra_backbone_lr_1k import core
from experiments.sra_cosine_combo_1k import core as control

ROOT=Path(__file__).resolve().parents[1]
REAL_INITIALIZE=core.initialize


class BackboneLearningRateCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='backbone_lr_',dir=ROOT/'tmp')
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
            mode='one tiny real FM update; synthetic mature counter only')
        self.cfg=dict(version='tiny_backbone_lr_fixture',steps=3,origin_step=50000,seed=0,
            initial_checkpoint='source/mature.pt',source_receipt=self.receipt,
            optimizer=dict(lr=1e-4,clip=1.,global_batch=256,micro_batch=8),
            head_learning_rates=dict(core.HEAD_LRS),residual_target=copy.deepcopy(core.TARGET_CONFIG),
            alignment=dict(type='per_condition',loss_types=dict(core.LOSS_TYPES),smooth_l1_beta=.05,
                coefficients=dict(core.MAX_ALIGNMENTS),warmup_updates=200,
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
        stats=core.make_statistics(condition,self.cfg,'cpu',dim=16)
        core.seed_all(0)
        return model,teacher,ema,opt,core.legacy.ShuffledMemmapSampler(len(self.rows),0),stats

    def batches(self,sampler):
        ids=self.rows[sampler.next_indices(256)]
        return [(torch.from_numpy(self.arrays['latents'][r].copy()),torch.from_numpy(self.arrays['labels'][r].copy()))
            for r in (ids[o:o+8] for o in range(0,256,8))]

    def advance(self,state,condition,step):
        model,teacher,ema,opt,sampler,stats=state
        return core.update(model,teacher,ema,opt,self.batches(sampler),condition,step,stats=stats)

    def snapshot(self,state):
        model,teacher,ema,opt,sampler,stats=state
        return copy.deepcopy(dict(model=model.state_dict(),teacher=teacher.state_dict(),ema=ema.state_dict(),
            optimizer=opt.state_dict(),sampler=sampler.state_dict(),rng=core.legacy.capture_rng_state(),
            statistics=None if stats is None else stats.state_dict()))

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

    def test_locked_conditions_schedule_and_target_configuration(self):
        self.assertEqual(core.CONDITIONS,('baseline','sra','residual_top64'))
        for condition in core.CONDITIONS:
            for step in (1,2,199,200,1000):
                self.assertEqual(core.alignment_weight(condition,step),
                    core.MAX_ALIGNMENTS[condition]*min((step-1)/199,1.))
            protocol=core.training_protocol(self.cfg,condition)
            self.assertEqual((protocol['global_step'],protocol['backbone_lr']),(50003,1e-4))
            self.assertEqual(protocol['head_lr'],core.HEAD_LRS[condition])
            self.assertEqual(protocol['teacher_ema_decay'],.99)
            self.assertEqual(protocol['eval_ema_decay'],.99)
            self.assertEqual(protocol['loss_type'],core.LOSS_TYPES[condition])
            self.assertEqual(protocol['cosine_dim'],None if condition=='residual_top64' else 1)
            self.assertEqual(protocol['smooth_l1_beta'],.05 if condition=='residual_top64' else None)
        for change in ('loss','loss_map','beta','dim','warmup','lambda','head_lr','backbone_lr','target','epsilon'):
            cfg=copy.deepcopy(self.cfg)
            if change=='loss':cfg['alignment']['type']='sl1'
            elif change=='loss_map':cfg['alignment']['loss_types']['residual_top64']='cos'
            elif change=='beta':cfg['alignment']['smooth_l1_beta']=.1
            elif change=='dim':cfg['alignment']['cosine_dim']=-1
            elif change=='warmup':cfg['alignment']['warmup_updates']=100
            elif change=='lambda':cfg['alignment']['coefficients']['sra']=.5
            elif change=='head_lr':cfg['head_learning_rates']['sra']=2e-5
            elif change=='backbone_lr':cfg['optimizer']['lr']=3e-5
            elif change=='target':cfg['residual_target']['deep_h']=7
            else:cfg['residual_target']['epsilon']=.01
            with self.subTest(change=change),self.assertRaises(ValueError):
                core.training_protocol(cfg,'residual_top64')
        for bad in (0,-1,True,1.5,'1'):
            with self.assertRaises(ValueError):core.alignment_weight('sra',bad)
        with self.assertRaises(ValueError):core.alignment_weight('combo',1)

    def test_initialization_changes_only_both_group_lrs_and_preserves_mature_adam(self):
        for condition in core.CONDITIONS:
            model,teacher,ema,opt,receipt=self.initialize(self.source,condition)
            self.equal(receipt,self.receipt)
            for net in (model,teacher,ema):self.equal(net.state_dict(),self.mature['model'])
            self.assertIsNot(teacher,ema)
            self.assertTrue(all(a.data_ptr()!=b.data_ptr() for a,b in zip(teacher.parameters(),ema.parameters())))
            wanted=copy.deepcopy(self.mature['optimizer'])
            wanted['param_groups'][0]['lr']=1e-4
            wanted['param_groups'][1]['lr']=core.HEAD_LRS[condition]
            self.assertEqual(core.SOURCE_LR,2e-5)
            self.equal(opt.state_dict(),wanted)
            self.assertTrue(all(p not in opt.state for p in model.ap_head.parameters()))

    def test_optimizer_role_and_runtime_lr_validation(self):
        model,_,_,opt,_,_=self.fresh('sra')
        opt.param_groups[0]['lr']=3e-5
        with self.assertRaises(ValueError):core.effective_lrs(model,opt,'sra')
        opt.param_groups[0]['lr']=1e-4
        opt.param_groups[1]['params'][0],opt.param_groups[0]['params'][0]=opt.param_groups[0]['params'][0],opt.param_groups[1]['params'][0]
        with self.assertRaises(ValueError):core.effective_lrs(model,opt,'sra')

    def test_initializer_requires_original_source_lr_and_does_not_accept_a_runtime_checkpoint(self):
        def altered(*args,**kwargs):
            model,teacher,opt,receipt=self.source_initialize(*args,**kwargs)
            opt.param_groups[0]['lr']=1e-4
            return model,teacher,opt,receipt
        with mock.patch.object(core.warm,'initialize',side_effect=altered):
            with self.assertRaisesRegex(ValueError,'Source Adam'):
                REAL_INITIALIZE(self.source,'sra')

    def test_first_zero_weight_step_is_fm_only_and_matches_same_lr_baseline(self):
        state=self.fresh('baseline')
        baseline=self.advance(state,'baseline',1)
        expected=self.snapshot(state)
        for condition in core.CONDITIONS:
            state=self.fresh(condition);row=self.advance(state,condition,1)
            got=self.snapshot(state)
            if condition=='residual_top64':
                self.assertEqual(got['statistics']['updates'],1)
                self.assertTrue(got['statistics']['ready'])
                self.assertEqual(got['statistics']['last_tokens'],256*4)
                got['statistics']=None
            self.equal(expected,got)
            self.assertFalse(row['head_has_grad'])
            self.assertEqual(row['alignment_weight'],0.)
            self.assertEqual(row['fm'],baseline['fm'])
            self.assertEqual(row['optimizer_lrs'],dict(backbone=1e-4,head=1e-4))
            self.assertEqual(row['source_optimizer_lr'],2e-5)
            self.assertTrue(all(p.grad is None for p in state[0].ap_head.parameters()))

    def test_high_lr_first_adam_update_preserves_moments_but_changes_step_size(self):
        # This compares one real same-gradient update; float32 subtraction
        # has a small ULP error, unlike the exact full-Adam reference tests.
        with mock.patch.object(core.warm,'initialize',side_effect=self.source_initialize):
            model,teacher,ema,opt,_=control.initialize(self.source,'combo')
        core.seed_all(0)
        sampler=core.legacy.ShuffledMemmapSampler(len(self.rows),0)
        low_row=control.update(model,teacher,ema,opt,self.batches(sampler),'combo',1)
        low_state=self.snapshot((model,teacher,ema,opt,sampler,None))
        high=self.fresh('baseline');high_row=self.advance(high,'baseline',1)
        high_state=self.snapshot(high)
        self.assertEqual(low_row['fm'],high_row['fm'])
        self.assertEqual(low_row['preclip_grad_norm'],high_row['preclip_grad_norm'])
        self.equal(low_state['optimizer']['state'],high_state['optimizer']['state'])
        name='final_layer.linear.weight'
        start=self.mature['model'][name]
        low_delta=low_state['model'][name]-start
        high_delta=high_state['model'][name]-start
        self.assertGreater(float(low_delta.norm()),0.)
        torch.testing.assert_close(high_delta,5*low_delta,atol=1e-8,rtol=2e-3)
        self.assertGreater(float(high_delta.norm()/low_delta.norm()),4.99)
        self.assertLess(float(high_delta.norm()/low_delta.norm()),5.01)

    def test_baseline_remains_fm_only_and_head_adam_inactive_at_late_schedule_labels(self):
        state=self.fresh('baseline')
        model,teacher,ema,opt,sampler,_=state
        initial_head=copy.deepcopy(model.ap_head.state_dict())
        # Three real updates exercise early/end schedule labels, NOT a
        # fictitious1000-update training run.
        for label in (1,200,1000):
            row=self.advance(state,'baseline',label)
            self.assertEqual(row['alignment_weight'],0.)
            self.assertFalse(row['head_has_grad'])
            self.assertTrue(all(p.grad is None and p not in opt.state for p in model.ap_head.parameters()))
        self.equal(initial_head,model.ap_head.state_dict())

    def test_baseline_update_matches_explicit_fm_only_adam_at_runtime_lr(self):
        state=self.fresh('baseline')
        model,teacher,ema,opt,sampler,_=state
        batches=self.batches(sampler)[:2]
        batches[1]=(batches[1][0][:3],batches[1][1][:3])
        before=self.snapshot(state)
        model.train();teacher.eval();opt.zero_grad(set_to_none=True)
        criterion=core.make_loss()
        for x,y in batches:
            fm,_=criterion(core.base.ReferenceClock(model),x,core.base.ReferenceClock(teacher),y)
            (fm.mean()*(len(x)/11)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        core.base.upstream()[2](teacher,model,decay=.99)
        core.base.upstream()[2](ema,model,decay=.99)
        expected=self.snapshot(state)
        for net,key in ((model,'model'),(teacher,'teacher'),(ema,'ema')):net.load_state_dict(before[key])
        opt.load_state_dict(before['optimizer']);sampler.load_state_dict(before['sampler'])
        core.legacy.restore_rng_state(before['rng'])
        row=core.update(model,teacher,ema,opt,batches,'baseline',200)
        self.equal(expected,self.snapshot(state))
        self.assertEqual(row['optimizer_lrs'],dict(backbone=1e-4,head=1e-4))
        self.assertTrue(all(p not in opt.state for p in model.ap_head.parameters()))

    def test_sra_positive_update_matches_direct_official_cosine_reference_at_new_lr(self):
        state=self.fresh('sra')
        model,teacher,ema,opt,sampler,_=state
        batches=self.batches(sampler)[:2]
        batches[1]=(batches[1][0][:3],batches[1][1][:3])
        before=self.snapshot(state)
        model.train();teacher.eval();opt.zero_grad(set_to_none=True)
        criterion=core.base.upstream()[0].SRALoss(prediction='v',path_type='linear',weighting='uniform',
            block_out_s=3,block_out_t=8,t_max=.2,loss_type='cos')
        for x,y in batches:
            fm,aux=criterion(core.base.ReferenceClock(model),x,core.base.ReferenceClock(teacher),y)
            ((fm.mean()+.2*aux.mean())*(len(x)/11)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        core.base.upstream()[2](teacher,model,decay=.99)
        core.base.upstream()[2](ema,model,decay=.99)
        expected=self.snapshot(state)
        for net,key in ((model,'model'),(teacher,'teacher'),(ema,'ema')):net.load_state_dict(before[key])
        opt.load_state_dict(before['optimizer']);sampler.load_state_dict(before['sampler'])
        core.legacy.restore_rng_state(before['rng'])
        updater=core.base.upstream()[2]
        with mock.patch.object(core.base,'upstream',return_value=(*core.base.upstream()[:2],mock.Mock(wraps=updater))) as up:
            row=core.update(model,teacher,ema,opt,batches,'sra',200)
            self.assertEqual(up.return_value[2].call_count,2)
        self.equal(expected,self.snapshot(state))
        self.assertEqual(row['alignment_weight'],.2)
        self.assertTrue(all(p.grad is None for net in (teacher,ema) for p in net.parameters()))

    def test_residual_update_matches_explicit_h2_h10_target_reference(self):
        state=self.fresh('residual_top64')
        self.advance(state,'residual_top64',1)
        model,teacher,ema,opt,sampler,stats=state
        batches=self.batches(sampler)[:2]
        batches[1]=(batches[1][0][:3],batches[1][1][:3])
        before=self.snapshot(state)
        captured=[]
        class ExplicitTeacher(torch.nn.Module):
            def forward(inner,x,t,y,ad):
                self.assertEqual(ad,8)
                values={}
                hook=teacher.blocks[2].register_forward_hook(lambda _m,_i,out:values.update(shallow=out.detach()))
                try:
                    with torch.no_grad():
                        velocity,deep,labels=teacher(x,1-t,y,ad=11)
                        self.assertTrue(torch.equal(labels,y))
                        cs=values['shallow']-values['shallow'].mean(dim=1,keepdim=True)
                        cd=deep-deep.mean(dim=1,keepdim=True)
                        target=(cd-cs@stats._A_device)@stats._W_device
                        captured.append((cs.detach().clone(),cd.detach().clone()))
                        stats.observe(cs,cd)
                finally:hook.remove()
                return -velocity,target,labels
        class ExplicitSmoothL1(torch.nn.Module):
            def forward(inner,a,b,loss_type):
                self.assertEqual(loss_type,'sml1')
                self.assertEqual(a.shape,b.shape)
                return torch.nn.functional.smooth_l1_loss(a,b,beta=.05,reduction='mean')
        model.train();teacher.eval();opt.zero_grad(set_to_none=True);stats.begin_step()
        criterion=core.base.upstream()[0].SRALoss(prediction='v',path_type='linear',
            weighting='uniform',block_out_s=3,block_out_t=8,t_max=.2,loss_type='sml1')
        criterion.criterion=ExplicitSmoothL1()
        fm_sum=aux_sum=0.
        for x,y in batches:
            fm,aux=criterion(core.base.ReferenceClock(model),x,ExplicitTeacher(),y)
            ((fm.mean()+(.2/199)*aux.mean())*(len(x)/11)).backward()
            fm_sum+=float(fm.mean().detach())*len(x)/11
            aux_sum+=float(aux.mean().detach())*len(x)/11
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();core.base.upstream()[2](teacher,model,decay=.99);core.base.upstream()[2](ema,model,decay=.99)
        stats.end_step(2)
        expected=self.snapshot(state)
        for net,key in ((model,'model'),(teacher,'teacher'),(ema,'ema')):net.load_state_dict(before[key])
        opt.load_state_dict(before['optimizer']);sampler.load_state_dict(before['sampler'])
        stats.load_state_dict(before['statistics']);core.legacy.restore_rng_state(before['rng'])
        calls=[]
        hook=teacher.register_forward_hook(lambda _m,_i,_o:calls.append(1))
        try:row=core.update(model,teacher,ema,opt,batches,'residual_top64',2,stats=stats)
        finally:hook.remove()
        self.assertEqual(len(calls),len(batches))
        self.equal(expected,self.snapshot(state))
        self.assertEqual(row['fm'],fm_sum);self.assertEqual(row['alignment'],aux_sum)
        self.assertEqual(row['loss_type'],'sml1')
        self.assertEqual(row['smooth_l1_beta'],.05)
        self.assertIsNone(row['cosine_dim'])
        self.assertEqual(row['statistics_used']['updates'],1)
        self.assertEqual(row['statistics_after']['updates'],2)
        self.assertEqual(row['statistics_after']['last_tokens'],11*4)
        ss=sum(cs.double().reshape(-1,16).T@cs.double().reshape(-1,16) for cs,_ in captured)/(11*4)
        self.assertTrue(torch.equal(stats.ss,.95*before['statistics']['ss']+(1-.95)*ss))
        self.assertEqual(len(teacher.blocks[2]._forward_hooks),0)

    def test_residual_statistics_config_and_raw_target_reject_unexpected_state(self):
        state=self.fresh('residual_top64');model,teacher,ema,opt,sampler,stats=state
        batches=self.batches(sampler)
        with self.assertRaises(ValueError):core.update(model,teacher,ema,opt,batches,'residual_top64',1)
        stats.refresh=25
        with self.assertRaises(ValueError):core.update(model,teacher,ema,opt,batches,'residual_top64',1,stats=stats)
        raw=self.fresh('sra')
        with self.assertRaises(ValueError):core.update(*raw[:4],self.batches(raw[4]),'sra',1,stats=stats)

    def test_residual_smooth_l1_is_sensitive_to_accidental_cosine_substitution(self):
        condition='residual_top64';state=self.fresh(condition)
        self.advance(state,condition,1)
        model,teacher,ema,opt,sampler,stats=state
        batches=self.batches(sampler)[:2]
        before=self.snapshot(state)
        correct=core.update(model,teacher,ema,opt,batches,condition,2,stats=stats)
        correct_head=copy.deepcopy(model.ap_head.state_dict())
        for net,key in ((model,'model'),(teacher,'teacher'),(ema,'ema')):net.load_state_dict(before[key])
        opt.load_state_dict(before['optimizer']);sampler.load_state_dict(before['sampler'])
        stats.load_state_dict(before['statistics']);core.legacy.restore_rng_state(before['rng'])
        def wrong_criterion(_condition):
            return core.base.upstream()[0].SRALoss(prediction='v',path_type='linear',weighting='uniform',
                block_out_s=3,block_out_t=8,t_max=.2,loss_type='cos')
        with mock.patch.object(core,'make_loss',side_effect=wrong_criterion):
            wrong=core.update(model,teacher,ema,opt,batches,condition,2,stats=stats)
        self.assertEqual(correct['fm'],wrong['fm'])
        self.assertNotEqual(correct['alignment'],wrong['alignment'])
        self.assertTrue(any(not torch.equal(v,model.ap_head.state_dict()[k]) for k,v in correct_head.items()))

    def test_full_train_interrupted_resume_matches_continuous_updates(self):
        source_hash=core.sha256(self.source)
        for condition in core.CONDITIONS:
            state=self.fresh(condition)
            for step in (1,2,3):self.advance(state,condition,step)
            expected=self.snapshot(state)
            run=self.root/'results'/condition
            actual=core.update
            def interrupted(*args,**kwargs):
                if args[6]==2:raise RuntimeError('intentional interruption')
                return actual(*args,**kwargs)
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
            self.assertEqual(final['loss_type'],core.LOSS_TYPES[condition])
            self.assertEqual(saved['loss_type'],core.LOSS_TYPES[condition])
            self.assertEqual(saved['smooth_l1_beta'],.05 if condition=='residual_top64' else None)
            if condition=='residual_top64':
                self.assertIn('statistics.pt',done['files'])
                self.assertIn('statistics_summary.json',done['files'])
                self.equal(torch.load(path.parent/'statistics.pt',weights_only=True)['statistics'],saved['statistics'])
                summary=json.loads((path.parent/'statistics_summary.json').read_bytes())
                self.assertEqual(summary['statistics']['updates'],3)
            with mock.patch.object(core,'initialize',side_effect=AssertionError('must skip')):
                core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
        self.assertEqual(source_hash,core.sha256(self.source))

    def test_resume_rejects_wrong_lrs_condition_adam_rng_or_missing_teacher(self):
        condition='sra'
        state=self.fresh(condition);self.advance(state,condition,1)
        original=dict(step=1,local_step=1,global_step=50001,signature='a'*64,initialization=self.receipt,
            condition=condition,teacher_ema_decay=.99,eval_ema_decay=.99,
            loss_type=core.LOSS_TYPES[condition],smooth_l1_beta=None,**self.snapshot(state))
        path=self.root/'resume.pt'
        for change in ('head_lr','backbone_lr','teacher','rng','condition','adam','statistics'):
            saved=copy.deepcopy(original)
            if change=='head_lr':saved['optimizer']['param_groups'][1]['lr']=2e-5
            elif change=='backbone_lr':saved['optimizer']['param_groups'][0]['lr']=2e-5
            elif change=='teacher':del saved['teacher']
            elif change=='rng':del saved['rng']['torch_cpu']
            elif change=='condition':saved['condition']='combo'
            elif change=='statistics':saved['statistics']={}
            else:next(iter(saved['optimizer']['state'].values()))['step'].fill_(17)
            core.save_torch(path,saved);fresh=self.fresh(condition)
            with self.subTest(change=change),self.assertRaises((ValueError,KeyError)):
                core._restore(path,'a'*64,self.receipt,*fresh[:5],condition,3,stats=fresh[5])

    def test_residual_resume_rejects_missing_or_corrupt_online_transforms(self):
        condition='residual_top64'
        state=self.fresh(condition);self.advance(state,condition,1)
        original=dict(step=1,local_step=1,global_step=50001,signature='a'*64,initialization=self.receipt,
            condition=condition,teacher_ema_decay=.99,eval_ema_decay=.99,
            loss_type='sml1',smooth_l1_beta=.05,**self.snapshot(state))
        path=self.root/'resume.pt'
        for change in ('missing','mode','updates','refresh','version','nan','missing_loss','cos_loss','beta'):
            saved=copy.deepcopy(original)
            if change=='missing':saved['statistics']=None
            elif change=='mode':saved['statistics']['config']['mode']='residual_only'
            elif change=='updates':saved['statistics']['updates']=2
            elif change=='refresh':saved['statistics']['refresh_step']=0
            elif change=='version':saved['statistics']['version']=1
            elif change=='missing_loss':del saved['loss_type']
            elif change=='cos_loss':saved['loss_type']='cos';saved['smooth_l1_beta']=None
            elif change=='beta':saved['smooth_l1_beta']=.1
            else:saved['statistics']['W'][0,0]=float('nan')
            core.save_torch(path,saved);fresh=self.fresh(condition)
            with self.subTest(change=change),self.assertRaises((ValueError,FloatingPointError)):
                core._restore(path,'a'*64,self.receipt,*fresh[:5],condition,3,stats=fresh[5])

    def test_baseline_resume_rejects_spurious_head_adam_state(self):
        condition='baseline'
        state=self.fresh(condition);self.advance(state,condition,1)
        saved=dict(step=1,local_step=1,global_step=50001,signature='a'*64,initialization=self.receipt,
            condition=condition,teacher_ema_decay=.99,eval_ema_decay=.99,
            loss_type='cos',smooth_l1_beta=None,**self.snapshot(state))
        identifier=saved['optimizer']['param_groups'][1]['params'][0]
        parameter=next(state[0].ap_head.parameters())
        saved['optimizer']['state'][identifier]=dict(step=torch.tensor(1.),
            exp_avg=torch.zeros_like(parameter),exp_avg_sq=torch.zeros_like(parameter))
        path=self.root/'bad_baseline.pt';core.save_torch(path,saved)
        fresh=self.fresh(condition)
        with self.assertRaisesRegex(ValueError,'Adam'):
            core._restore(path,'a'*64,self.receipt,*fresh[:5],condition,3,stats=fresh[5])

    def test_top64_is_symmetric_ambient_transform_with_original_refresh_schedule(self):
        stats=core.make_statistics('residual_top64',self.cfg,'cpu',dim=80)
        core.seed_all(28)
        cs=torch.randn(9,12,80);cd=.4*cs+torch.randn_like(cs)
        cs-=cs.mean(dim=1,keepdim=True);cd-=cd.mean(dim=1,keepdim=True)
        stats.begin_step();stats.observe(cs[:3],cd[:3]);stats.observe(cs[3:],cd[3:]);stats.end_step(1)
        W=stats.W.clone();A=stats.A.clone()
        self.assertEqual(stats.VERSION,2)
        self.assertEqual(stats.summary()['transform_rank'],64)
        self.assertTrue(torch.allclose(W,W.T,atol=1e-12,rtol=1e-12))
        self.assertEqual(int(torch.linalg.matrix_rank(W,atol=1e-8)),64)
        target=stats.target(cs,cd)
        self.assertEqual(target.shape,cd.shape)
        self.assertTrue(torch.equal(target,(cd-cs@A.float())@W.float()))
        for step in range(2,50):
            stats.begin_step();stats.observe(cs,cd*1.01);stats.end_step(step)
            self.assertTrue(torch.equal(stats.W,W));self.assertEqual(stats.refresh_step,1)
        stats.begin_step();stats.observe(cs,cd*1.05)
        self.assertTrue(torch.equal(stats.target(cs,cd),target))
        stats.end_step(50)
        self.assertEqual(stats.refresh_step,50)
        self.assertFalse(torch.equal(stats.W,W))
        state=stats.state_dict()
        restored=core.make_statistics('residual_top64',self.cfg,'cpu',dim=80)
        restored.load_state_dict(state)
        self.equal(state,restored.state_dict())


if __name__=='__main__':unittest.main()


