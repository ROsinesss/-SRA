import copy
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from scripts.places365_official_sit import anchored_self_distill as f
from scripts.places365_official_sit import run_anchored_self_distill as run


class AnchoredTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(7);torch.set_num_threads(1)

    def test_zca_invariant_to_eigenvector_signs(self):
        x=torch.randn(7,7,dtype=torch.float64);cov=x.T@x
        values,vectors=torch.linalg.eigh(cov)
        signs=torch.tensor([1.,-1.,1.,-1.,-1.,1.,-1.],dtype=torch.float64)
        old=(vectors*(values+.05).rsqrt()[None,:])@vectors.T
        flipped=vectors*signs[None,:]
        new=(flipped*(values+.05).rsqrt()[None,:])@flipped.T
        torch.testing.assert_close(old,new,atol=0,rtol=0)

    def test_zca_invariant_to_equal_eigenvalue_basis_rotation(self):
        q,_=torch.linalg.qr(torch.randn(6,6,dtype=torch.float64))
        values=torch.tensor([1.,1.,1.,3.,4.,5.],dtype=torch.float64)
        rotation=torch.eye(6,dtype=torch.float64)
        rotation[:3,:3]=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))[0]
        rotated=q@rotation
        a=(q*(values+.05).rsqrt()[None,:])@q.T
        b=(rotated*(values+.05).rsqrt()[None,:])@rotated.T
        torch.testing.assert_close(a,b,atol=1e-14,rtol=1e-14)

    def test_one_pass_panel_fit_matches_direct_residual_covariance(self):
        s=torch.randn(5,12,8);d=.5*s+torch.randn_like(s)
        stats=run.previous.dynamics.ResidualTarget(8)
        sums=[torch.zeros_like(stats.ss) for _ in range(3)];count=0
        for x,y in zip(s.split(2),d.split(2)):
            values,n=stats.moments(x,y);count+=n
            for total,value in zip(sums,values):total.add_(value)
        state,diag=f.solve_anchor(sums,count)
        cs,cd=run.previous.dynamics.center(s),run.previous.dynamics.center(d)
        r=cd-cs@state['A'];flat=r.flatten(0,1);rr=flat.T@flat/len(flat)
        values,vectors=torch.linalg.eigh(rr)
        torch.testing.assert_close(state['W'],(vectors*(values+.05).rsqrt()[None,:])@vectors.T)
        anchor=f.FrozenAnchor(state);target,w=anchor.target(s,d)
        torch.testing.assert_close(target,(r@state['W']).float())
        torch.testing.assert_close(w,run.previous.dynamics.patch_energy_weights(r))
        self.assertEqual(diag['updates'],1)
        self.assertFalse(any(p.requires_grad for p in anchor.parameters()))

    def test_mature_source_guards(self):
        model=torch.nn.Linear(3,3);opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=0)
        ck=dict(step=50000,model=model.state_dict(),opt=opt.state_dict(),args=SimpleNamespace(loss_type='baseline',num_classes=365))
        self.assertTrue(f.validate_source(ck)['optimizer_restored'])
        with self.assertRaises(ValueError):f.validate_source(dict(ck,step=1000))
        bad=copy.deepcopy(ck);bad['args'].loss_type='mcrr'
        with self.assertRaises(ValueError):f.validate_source(bad)
        with self.assertRaises(ValueError):f.validate_source({k:v for k,v in ck.items() if k!='opt'})

    def test_missing_legacy_rng_uses_matched_fork_seed(self):
        model=torch.nn.Linear(3,3);old=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=0)
        old.zero_grad();model(torch.randn(2,3)).square().mean().backward();old.step()
        ck=dict(opt=copy.deepcopy(old.state_dict()))
        initial=copy.deepcopy(ck['opt'])
        _,a,mode=f.fork_optimizer(model,None,ck,20,0)
        ids=a.next_indices(4);draw=torch.randn(4)
        head=torch.nn.Linear(3,3)
        opt,b,mode2=f.fork_optimizer(model,head,ck,20,0)
        self.assertTrue((b.next_indices(4)==ids).all())
        torch.testing.assert_close(torch.randn(4),draw,atol=0,rtol=0)
        self.assertEqual(mode,mode2);self.assertIn('common fork',mode)
        opt.zero_grad();head(model(torch.randn(2,3))).square().mean().backward();opt.step()
        for key,value in ck['opt']['state'].items():
            for k,v in value.items():torch.testing.assert_close(v,initial['state'][key][k],atol=0,rtol=0)

    def test_three_real_backbone_branches_preserve_frozen_target_and_resume(self):
        from models.dit import DiT
        model=DiT(input_size=4,patch_size=2,in_channels=4,hidden_size=16,depth=12,
                  num_heads=4,num_classes=3,class_dropout_prob=.5,learn_sigma=True)
        original=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=0)
        model.train()
        for _ in range(2):
            original.zero_grad();x=torch.randn(4,4,4,4)
            p,_=run.guide.forward_features(model,x,torch.full((4,),.5),torch.arange(4)%3,(6,))
            F.mse_loss(p,x).backward();original.step()
        source=dict(model=copy.deepcopy(model.state_dict()),opt=copy.deepcopy(original.state_dict()),
                    sampler_state=f.legacy.ShuffledMemmapSampler(20,0).state_dict(),rng_state=f.legacy.capture_rng_state())
        fixed=copy.deepcopy(model).eval().requires_grad_(False)
        with torch.no_grad():_,ht=run.guide.forward_features(fixed,torch.randn(4,4,4,4),torch.full((4,),.95),torch.arange(4)%3,(2,10))
        stats=run.previous.dynamics.ResidualTarget(16);sums,count=stats.moments(ht[2],ht[10])
        state,_=f.solve_anchor(sums,count);first=[]
        for arm,profile in run.ARMS.items():
            with self.subTest(arm=arm):
                student=copy.deepcopy(model);teacher=copy.deepcopy(fixed)
                head=(None if arm=='baseline' else run.previous.SimpleHead(16) if profile['head']=='sra' else
                      run.guide.MultiObjective((6,),dim=16,target_dim=16,hidden=32))
                anchor=f.FrozenAnchor(state)
                teacher_digest=f.tensor_digest(teacher.state_dict());anchor_digest=f.tensor_digest(anchor.state_dict())
                opt,sampler,mode=f.fork_optimizer(student,head,source,20,0)
                self.assertIn('restored',mode)
                source_state=source['opt']['state']
                for source_key,p in zip(source['opt']['param_groups'][0]['params'],student.parameters()):
                    if source_key in source_state:
                        torch.testing.assert_close(opt.state[p]['exp_avg'],source_state[source_key]['exp_avg'])

                def step(number):
                    student.train();opt.zero_grad();sampler.next_indices(4)
                    x=torch.randn(4,4,4,4);noise=torch.randn_like(x);t=torch.tensor([.1,.5,.8,.9]);y=torch.arange(4)%3
                    xt,tx,tt,mask=run.previous.dynamics.paired_inputs(x,noise,t)
                    layer=profile['student_layer'] if arm!='baseline' else 6
                    p,hs,actual=run.previous.student_forward(student,xt,t,y,layer)
                    loss=F.mse_loss(p,x-noise)
                    if number==1:first.append(float(loss.detach()))
                    if head is not None:
                        with torch.no_grad():
                            _,ht=run.guide.forward_features(teacher,tx,tt,actual,(2,10));target,w=anchor.target(ht[2],ht[10])
                        pred=head(hs[layer]) if profile['head']=='sra' else head.heads['6'](hs[layer])
                        loss=loss+profile['coefficient']*run.previous.dynamics.warmup(number,2)*run.previous.dynamics.weighted_alignment(pred,target,w,mask,profile['loss'])
                    loss.backward();opt.step()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(p.grad is None for p in teacher.parameters()))

                step(1);step(2)
                ck=copy.deepcopy(f.pack_training(student,head,opt,sampler,2,'test','anchor'))
                step(3);expected=copy.deepcopy(student.state_dict())
                self.assertEqual(f.restore_training(ck,student,head,opt,sampler,'test','anchor'),2)
                step(3)
                for k,v in student.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=0,atol=0)
                self.assertEqual(f.tensor_digest(teacher.state_dict()),teacher_digest)
                self.assertEqual(f.tensor_digest(anchor.state_dict()),anchor_digest)
                with self.assertRaises(ValueError):f.restore_training(ck,student,head,opt,sampler,'test','different anchor')
        self.assertEqual(first,[first[0]]*3)

    def test_repeated_collection_has_same_members_and_content(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(run,'ROOT',Path(temp)):
            cfg=dict(smoke=False,steps=2000,sources={},source_model_digest='raw')
            shared=run.workflow_folder(cfg);run.own_protocol(shared,cfg)
            state,diag=f.solve_anchor([torch.eye(2,dtype=torch.float64),torch.zeros(2,2,dtype=torch.float64),
                                      torch.eye(2,dtype=torch.float64)],10)
            torch.save(dict(signature=run.signature(cfg),stats=state,source_model_digest='raw'),shared/'anchor.pt')
            run.atomic_json(shared/'calibration.json',diag)
            run.atomic_json(shared/'anchor.DONE.json',dict(signature=run.signature(cfg),
                files={n:run.sha256(shared/n) for n in ('anchor.pt','calibration.json')}))
            for arm in run.ARMS:
                folder=run.run_folder(cfg,arm);run.own_protocol(folder,dict(shared=run.signature(cfg),arm=arm))
                train=folder/'train/full';train.mkdir(parents=True)
                protocol=dict(workflow=run.signature(cfg),arm='full',condition=arm,settings=run.ARMS[arm],
                              steps=2000,origin_step=50000,anchor_signature=run.sha256(shared/'anchor.pt'))
                run.atomic_json(train/'metadata.json',dict(protocol=protocol,signature=run.signature(protocol)))
            def metrics(folder,_arm):
                value={'fid':1.,'sfid':2.,'inception_score':3.,'num_samples':10000}
                return value,dict(samples=10000,sample_seed=42,train_signature=folder.name,checkpoint=folder.name)
            with patch.object(run.previous.prior,'metrics',side_effect=metrics):
                run.collect(cfg)
                archive=Path(temp)/'results'/(run.RUN+'_RESULTS.tar.gz')
                with tarfile.open(archive) as tar:first={n:tar.extractfile(n).read() for n in tar.getnames()}
                run.collect(cfg)
                with tarfile.open(archive) as tar:second={n:tar.extractfile(n).read() for n in tar.getnames()}
            self.assertEqual(first,second)
            self.assertNotIn('shared/SUMMARY.json',second)
            self.assertEqual(json.loads(second['SUMMARY.json'])['metrics']['baseline']['num_samples'],10000)


if __name__=='__main__':unittest.main()
