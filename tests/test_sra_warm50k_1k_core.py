"""Real tiny official updates and complete new-fork resume on CPU.

The fixture performs ONE genuine FM update to populate Adam, then relabels
its counters as a mature source. It does not claim to train a 50K model.
Only source construction is substituted; loss, update, optimizer, sampler,
moments, training loop, checkpoint writes and resume are production paths.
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

from experiments.sra_warm50k_1k import core

ROOT = Path(__file__).resolve().parents[1]


class Warm50KCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='warm50k_core_', dir=ROOT/'tmp')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        rng = np.random.default_rng(139)
        self.arrays = dict(latents=rng.standard_normal((530,4,4,4), dtype=np.float32),
                           labels=np.arange(530, dtype=np.int64)%3)
        self.rows = np.arange(530, dtype=np.int64)
        self.source = self.root/'source/mature.pt'
        self.source.parent.mkdir()
        model, teacher, opt = self.new_model()
        core.seed_all(71)
        x = torch.from_numpy(self.arrays['latents'][:4].copy())
        y = torch.from_numpy(self.arrays['labels'][:4].copy())
        core.fast.update(model, teacher, opt, [(x,y)], 'baseline', 1)
        for value in opt.state.values():
            value['step'].fill_(50000)  # Counter-only fixture, not 50K real updates.
        self.mature = copy.deepcopy(dict(model=model.state_dict(), optimizer=opt.state_dict()))
        core.save_torch(self.source, self.mature)
        self.receipt = dict(source_sha256=core.sha256(self.source), source_step=50000,
            initial_state_sha256=core.base.state_digest(model.state_dict()),
            mode='EXPLICIT tiny synthetic-source fixture; one update, relabelled counter')
        self.cfg = dict(version='tiny_warm50k_fixture', steps=3, origin_step=50000, seed=0,
            initial_checkpoint='source/mature.pt', source_receipt=self.receipt,
            optimizer=dict(lr=2e-5, clip=1., global_batch=256, micro_batch=8),
            ablation_mode='top64', target=dict(ablation_mode='top64', top_k=64, epsilon=.05))

    def new_model(self, hidden=16):
        core.seed_all(48)
        model = core.base.make_model('cpu', hidden=hidden, size=4, classes=3, heads=2, depth=12)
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
        return model, teacher, opt

    def initialize(self, checkpoint=None, device='cpu'):
        model, _, opt = self.new_model()
        model.load_state_dict(self.mature['model'])
        opt.load_state_dict(copy.deepcopy(self.mature['optimizer']))
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        return model, teacher, opt, copy.deepcopy(self.receipt)

    def fresh(self, condition):
        model, teacher, opt, _ = self.initialize()
        stats = core.make_statistics(condition, self.cfg, 'cpu', dim=16)
        core.seed_all(0)
        sampler = core.legacy.ShuffledMemmapSampler(len(self.rows), 0)
        return model, teacher, opt, sampler, stats

    def advance(self, state, condition, step):
        model, teacher, opt, sampler, stats = state
        ids = self.rows[sampler.next_indices(256)]
        batches = [(torch.from_numpy(self.arrays['latents'][r].copy()),
                    torch.from_numpy(self.arrays['labels'][r].copy()))
                   for r in (ids[o:o+8] for o in range(0,256,8))]
        return core.update(model, teacher, opt, batches, condition, stats, step)

    def snapshot(self, state):
        model, teacher, opt, sampler, stats = state
        return copy.deepcopy(dict(model=model.state_dict(), ema=teacher.state_dict(),
            optimizer=opt.state_dict(), sampler=sampler.state_dict(),
            statistics=None if stats is None else stats.state_dict(), rng=core.legacy.capture_rng_state()))

    def equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a,b), 'tensor mismatch')
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a,b)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(),b.keys())
            for name in a:
                self.equal(a[name],b[name])
        elif isinstance(a,(tuple,list)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):
                self.equal(x,y)
        else:
            self.assertEqual(a,b)

    def test_local_weight_schedule_and_configuration_fail_closed(self):
        for condition in core.CONDITIONS:
            self.assertEqual(core.alignment_weight(condition,1),0.)
            self.assertEqual(core.alignment_weight(condition,200),0. if condition == 'baseline' else .2)
            self.assertEqual(core.alignment_weight(condition,1000),0. if condition == 'baseline' else .2)
            protocol = core.training_protocol(self.cfg,condition)
            self.assertEqual(protocol['global_step'],50003)
            self.assertEqual(protocol['arm'],'sra')
            self.assertIn('LOCAL',protocol['schedule'])
        for bad in (True,0,-1,1.5,'1'):
            with self.assertRaises(ValueError):
                core.alignment_weight('sra',bad)
        for name,value in (('origin_step',0),('steps',0),('steps',1001),('steps',True),('source_receipt',{})):
            cfg=copy.deepcopy(self.cfg);cfg[name]=value
            with self.assertRaises(ValueError):
                core.training_protocol(cfg,'sra')
        with self.assertRaises(ValueError):
            core.training_protocol(self.cfg,'residual_only')
        wrong=copy.deepcopy(self.cfg);wrong['target']['top_k']=32
        with self.assertRaises(ValueError):
            core.training_protocol(wrong,'top64')

    def test_first_fm_only_update_identical_for_all_branches_and_teacher_sync(self):
        expected = None
        for condition in core.CONDITIONS:
            state=self.fresh(condition)
            model,teacher,opt,_,stats=state
            core.fast.assert_initial_sync(model,teacher)
            row=self.advance(state,condition,1)
            self.assertEqual(row['alignment_weight'],0.)
            self.assertEqual(row['weighted_alignment'],0.)
            self.assertFalse(row['head_has_grad'])
            self.assertEqual(row['global_step'],50001)
            self.assertTrue(all(p.grad is None for p in model.ap_head.parameters()))
            self.assertTrue(all(p not in opt.state for p in model.ap_head.parameters()))
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            snapshot=self.snapshot(state)
            snapshot.pop('statistics')
            if expected is None:
                expected=snapshot
            else:
                self.equal(expected,snapshot)
            if stats is not None:
                self.assertTrue(row['target_cold_start'])
                self.assertEqual(stats.VERSION,2)
                self.assertEqual(stats.updates,1)
                self.assertEqual(stats.total_tokens,1024)
            else:
                self.assertNotIn('statistics_after',row)

    def test_dispatch_preserves_original_positive_weight_updates_with_real_top64_rank(self):
        # D80>K64 catches an accidental student-Q/nullspace-loss substitution.
        for condition in core.CONDITIONS:
            model,teacher,opt=self.new_model(hidden=80)
            stats=core.make_statistics(condition,self.cfg,'cpu',dim=80)
            sampler=core.legacy.ShuffledMemmapSampler(530,0)
            core.seed_all(123)
            ids=self.rows[sampler.next_indices(256)]
            batches=[(torch.from_numpy(self.arrays['latents'][ids].copy()),
                      torch.from_numpy(self.arrays['labels'][ids].copy()))]
            state=(model,teacher,opt,sampler,stats)
            core.update(model,teacher,opt,batches,condition,stats,1)
            before=self.snapshot(state)
            expected_row=(core.ablation.update(model,teacher,opt,batches,stats,2) if condition == 'top64'
                          else core.fast.update(model,teacher,opt,batches,condition,2))
            expected=self.snapshot(state)
            model.load_state_dict(before['model']);teacher.load_state_dict(before['ema'])
            opt.load_state_dict(before['optimizer']);sampler.load_state_dict(before['sampler'])
            if stats is not None:
                stats.load_state_dict(before['statistics'])
            core.legacy.restore_rng_state(before['rng'])
            actual_row=core.update(model,teacher,opt,batches,condition,stats,2)
            self.equal(expected,self.snapshot(state))
            for name,value in expected_row.items():
                self.equal(value,actual_row[name])
            if stats is not None:
                self.assertEqual(stats.summary()['transform_rank'],64)
        with self.assertRaises(ValueError):
            core.update(model,teacher,opt,batches,'sra',stats,3)
        with self.assertRaises(ValueError):
            core.update(model,teacher,opt,batches,'top64',None,3)

    def test_positive_warmup_endpoints_do_not_restart_at_global50000(self):
        for condition in core.CONDITIONS:
            state=self.fresh(condition)
            self.advance(state,condition,1)
            stats=state[-1]
            if stats is not None:
                saved=stats.state_dict()
                saved.update(updates=198,refresh_step=150,total_tokens=198*1024)
                saved['diagnostics']['refresh_step']=150
                stats.load_state_dict(saved)
            for k in (199,200,201):
                row=self.advance(state,condition,k)
                expected=0. if condition == 'baseline' else .2*min((k-1)/199,1.)
                self.assertEqual(row['alignment_weight'],expected)
                self.assertEqual(row['global_step'],50000+k)
                self.assertEqual(row['head_has_grad'],condition != 'baseline')
            opt=state[2]
            self.assertEqual(any(p in opt.state for p in state[0].ap_head.parameters()), condition != 'baseline')

    def test_three_training_paths_and_interruption_exactly_restore_new_fork(self):
        source_hash=core.sha256(self.source)
        for condition in core.CONDITIONS:
            state=self.fresh(condition)
            for step in (1,2,3):
                self.advance(state,condition,step)
            expected=self.snapshot(state)
            run=self.root/'results'/condition
            real_update=core.update
            def interrupted(*args):
                if args[-1] == 2:
                    raise RuntimeError('intentional local interruption')
                return real_update(*args)
            with mock.patch.object(core,'initialize',side_effect=self.initialize), \
                 mock.patch.object(core,'update',side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,'intentional local interruption'):
                    core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
            saved=torch.load(run/'train/sra/latest.pt',weights_only=False)
            self.assertEqual(saved['local_step'],1)
            self.assertEqual(saved['global_step'],50001)
            core.seed_all(971);torch.randn(11);np.random.normal(size=11)
            with mock.patch.object(core,'initialize',side_effect=self.initialize):
                core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
            folder=run/'train/sra'
            saved=torch.load(folder/'latest.pt',weights_only=False)
            self.equal(expected,{key:saved[key] for key in expected})
            protocol=core.training_protocol(self.cfg,condition)
            done=core.verified_training(folder,protocol)
            self.assertEqual(done['step'],3)
            self.assertEqual(done['global_step'],50003)
            final=torch.load(folder/'checkpoint_final.pt',weights_only=True)
            self.assertEqual(final['step'],50003)
            self.assertEqual(final['local_step'],3)
            self.equal(final['model'],saved['model']);self.equal(final['ema'],saved['ema'])
            if condition == 'top64':
                self.equal(saved['statistics'],torch.load(folder/'statistics.pt',weights_only=True)['statistics'])
            else:
                self.assertFalse((folder/'statistics.pt').exists())
            with mock.patch.object(core,'initialize',side_effect=AssertionError('must skip')):
                core.train(self.root,run,self.cfg,condition,self.arrays,self.rows,device='cpu')
        self.assertEqual(source_hash,core.sha256(self.source))

    def test_resume_rejects_missing_or_wrong_condition_stats_rng_steps_and_adam(self):
        for condition in core.CONDITIONS:
            state=self.fresh(condition)
            self.advance(state,condition,1)
            original=dict(step=1,local_step=1,global_step=50001,signature='a'*64,
                initialization=self.receipt,condition=condition,**self.snapshot(state))
            path=self.root/('resume_'+condition+'.pt')
            changes=('missing_rng','missing_optimizer','wrong_global','wrong_condition','bad_lr','bad_adam_step','wrong_statistics')
            for change in changes:
                saved=copy.deepcopy(original)
                if change == 'missing_rng': del saved['rng']['torch_cpu']
                elif change == 'missing_optimizer': saved['optimizer']['state']={}
                elif change == 'wrong_global': saved['global_step']=1
                elif change == 'wrong_condition': saved['condition']='another'
                elif change == 'bad_lr': saved['optimizer']['param_groups'][0]['lr']=1e-4
                elif change == 'bad_adam_step': next(iter(saved['optimizer']['state'].values()))['step'].fill_(17)
                elif condition == 'top64': saved['statistics']['updates']=2
                else: saved['statistics']={'unexpected':'residual state'}
                core.save_torch(path,saved)
                restored=self.fresh(condition)
                with self.subTest(condition=condition,change=change),self.assertRaises((ValueError,KeyError)):
                    core._restore(path,'a'*64,self.receipt,*restored,condition,3)

    def test_receipt_changes_reject_before_training_or_skip(self):
        with self.source.open('ab') as stream:
            stream.write(b' changed fixture source')
        with mock.patch.object(core,'initialize') as initialize:
            with self.assertRaisesRegex(ValueError,'source checkpoint changed'):
                core.train(self.root,self.root/'results/new',self.cfg,'sra',self.arrays,self.rows,device='cpu')
            initialize.assert_not_called()


if __name__ == '__main__':
    unittest.main()
