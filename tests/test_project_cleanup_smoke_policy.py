"""Temporary synthetic metadata fixtures; never touch research payloads."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
loader = importlib.util.spec_from_file_location('smoke_cleanup_policy', ROOT/'scripts/project_cleanup_smoke_policy.py')
policy = importlib.util.module_from_spec(loader)
loader.loader.exec_module(policy)
safety = policy.safety


class SmokePolicyTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='smoke_policy_', dir=ROOT/'tmp')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def put(self, rel, value):
        path = self.root/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        return path

    def signed(self, rel, cfg):
        value = dict(signature=policy.signature(cfg), protocol=cfg)
        self.put(rel, value)
        return value['signature']

    def pins(self, paths, raw=False):
        result = {}
        for path in paths:
            value = safety.identity(self.root/path)
            if raw:
                value = dict(kind='file', logical_bytes=str(value['bytes']), mtime_ns=str(value['mtime_ns']),
                             device='9999999', inode=str(value['inode']), hardlinks=str(value['nlink']))
            result[path] = value
        return result

    def train(self, scope, cfg):
        sig = self.signed(scope+'/metadata.json', cfg)
        names = ['metadata.json', 'checkpoint_final.pt', 'latest.pt', 'projector_final.pt',
                 'statistics_final.pt', 'log_%04d.json' % cfg['steps']]
        for name in names[1:-1]:
            self.put(scope+'/'+name, ('synthetic '+scope+'/'+name).encode())
        self.put(scope+'/'+names[-1], dict(step=cfg['steps']))
        files = {name:safety.sha(self.root/scope/name) for name in names}
        self.put(scope+'/TRAIN_DONE.json', dict(signature=sig, files=files))
        return self.pins([scope+'/'+name for name in names if name.endswith('.pt')])

    def shared(self, mode='anchored'):
        base = ('places365_anchored_mid50k_v1_2k' if mode=='anchored'
                else 'places365_fixed50k_teacher_1k_v1')
        arm = 'residual_h6' if mode=='anchored' else 'top64_h10'
        parent, formal_parent = 'results/'+base+'_smoke', 'results/'+base
        scope, formal = parent[:-6]+'_'+arm+'_smoke/train/full', formal_parent+'_'+arm+'/train/full'
        cfg = dict(workflow=base,smoke=True,steps=4,lr=2e-5,seed=0)
        full = dict(cfg,smoke=False,steps=2000 if mode=='anchored' else 1000)
        psig = self.signed(parent+'/PROTOCOL.json',cfg)
        fsig = self.signed(formal_parent+'/PROTOCOL.json',full)
        self.signed(scope.rsplit('/train/',1)[0]+'/PROTOCOL.json',dict(shared=psig,arm=arm))
        self.signed(formal.rsplit('/train/',1)[0]+'/PROTOCOL.json',dict(shared=fsig,arm=arm))
        pins=self.train(scope,dict(workflow=psig,condition=arm,steps=4))
        self.train(formal,dict(workflow=fsig,condition=arm,steps=full['steps']))
        return dict(mode=mode,scope=scope,formal=formal,parent=parent,formal_parent=formal_parent,audit_files=pins)

    def signed_workflow(self):
        name='places365_whiten_full_v1'
        parent, formal_parent='results/'+name+'_smoke','results/'+name
        scope, formal=parent+'/train/full',formal_parent+'/train/full'
        cfg=dict(workflow=name,smoke=True,steps=2,seed=0,lr=2e-5,layer=8,coefficient=.5)
        psig=self.signed(parent+'/PROTOCOL.json',cfg)
        fsig=self.signed(formal_parent+'/PROTOCOL.json',dict(cfg,smoke=False,steps=1000))
        pins=self.train(scope,dict(workflow=psig,steps=2))
        self.train(formal,dict(workflow=fsig,steps=1000))
        self.put(parent+'/whitening.pt',b'small scientific matrix retained')
        return dict(mode='signed',scope=scope,formal=formal,audit_files=pins)

    def geometry(self):
        scope='results/places365_geometry_pilot_v2/smoke/repa_layer2_seed0'
        formal='results/places365_geometry_pilot_v2/train/repa_layer2_seed0'
        cfg=dict(method='repa',layer=2,seed=0,max_steps=2,grad_accum_steps=1,ckpt_every=1,
                 log_every=1,paired_manifest='same',init_sha256='same',lr=2e-5)
        full=dict(cfg,max_steps=1000,grad_accum_steps=32,ckpt_every=250,log_every=100)
        self.put(scope+'/run_metadata.json',dict(config_signature=policy.signature(cfg),configuration=cfg))
        self.put(formal+'/run_metadata.json',dict(config_signature=policy.signature(full),configuration=full))
        self.put(scope+'/checkpoint_final.pt',b'smoke final')
        self.put(scope+'/checkpoints/0000001.pt',b'smoke intermediate')
        self.put(formal+'/checkpoint_final.pt',b'formal final')
        self.put(scope+'/train.jsonl',b'{"step":1}\n{"step":2}\n')
        evalscope='results/places365_geometry_pilot_v2/eval/repa_layer2_seed0'
        metric=evalscope+'/attempt_fixture/adm_metrics.json'
        self.put(metric,dict(num_samples=10000,fid=2.,sfid=3.,inception_score=4.))
        contract=dict(train_signature=policy.signature(full),checkpoint_sha256='a'*64,samples=10000)
        self.put(evalscope+'/DONE.json',dict(signature=policy.signature(contract),protocol=contract,
                 metrics=(self.root/metric).as_posix(),metrics_sha256=safety.sha(self.root/metric)))
        return dict(mode='geometry',scope=scope,formal=formal,audit_files=self.pins([
            scope+'/checkpoint_final.pt',scope+'/checkpoints/0000001.pt']))

    def legacy(self):
        scope='results/places365_sitB2_ft_mcrr_lam0003_layer2_smoke'
        formal='results/places365_sitB2_ft_mcrr_lam0003_layer2_10ep_cached_hflip'
        init='pretrained/disploss_checkpoints/sit_b2_disploss.pt'
        self.put(init,b'shared source retained')
        args=dict(model_name='SiT-B/2',num_classes=365,lr=2e-5,max_steps=2000,out_dir=scope,
                  resume='',loss_type='mcrr',reg_lambda=.003,feature_layer=2,init_ckpt=init,
                  latent_dir='data/places365_train_latents_official_hflip')
        common=dict(latent_shape=[100,4,32,32],label_shape=[100],cache_metadata=dict(split='train'),
                    model_name='SiT-B/2',model_depth=12)
        self.put(scope+'/run_metadata.json',dict(common,args=args))
        self.put(formal+'/run_metadata.json',dict(common,args=dict(args,max_steps=70440,out_dir=formal)))
        self.put(formal+'/checkpoint_final.pt',b'formal final')
        self.put(formal+'/checkpoints/0050000.pt',b'formal source50k')
        paths=[scope+'/'+n for n in ('checkpoint_final.pt','checkpoints/0001000.pt','checkpoints/0002000.pt')]
        for p in paths:self.put(p,b'disposable smoke')
        return dict(mode='legacy',scope=scope,formal=formal,audit_files=self.pins(paths))

    def discover(self,spec):
        return policy.discover_smoke(self.root,[spec])

    def rejected(self,spec,text=None):
        result=self.discover(spec)
        self.assertEqual(result['groups'],[])
        self.assertEqual(len(result['skipped']),1)
        if text:self.assertIn(text,result['skipped'][0]['reason'])
        return result

    def test_all_five_modes_accept_exact_proven_pairs_and_never_delete(self):
        specs=[self.shared('anchored'),self.shared('fixed'),self.signed_workflow(),self.geometry(),self.legacy()]
        before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        result=policy.discover_smoke(self.root,specs)
        self.assertEqual(result['skipped'],[])
        self.assertEqual(len(result['groups']),5)
        for group in result['groups']:
            self.assertEqual(group['kind'],'exact_files')
            self.assertEqual(group['role'],'proven_smoke_weights')
            self.assertEqual(group['id'],'smoke:'+group['owner_scope'])
            self.assertFalse(set(group['paths']) & set(result['protected_paths']))
        self.assertEqual(before,{p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_matrices_are_not_targets_and_formal_models_are_protected(self):
        spec=self.signed_workflow();result=self.discover(spec)
        paths=result['groups'][0]['paths']
        self.assertEqual(len(paths),3)
        self.assertNotIn(spec['scope']+'/statistics_final.pt',paths)
        self.assertIn(spec['formal']+'/latest.pt',result['protected_paths'])
        self.assertIn(spec['formal']+'/statistics_final.pt',result['protected_paths'])

    def test_target_change_from_audit_is_rejected(self):
        spec=self.shared();self.put(spec['scope']+'/latest.pt',b'changed checkpoint')
        self.rejected(spec,'Audited smoke file changed')

    def test_raw_audit_fields_and_changed_device_id_are_supported(self):
        spec=self.shared();spec['audit_files']=self.pins(spec['audit_files'],raw=True)
        result=self.discover(spec)
        self.assertEqual(len(result['groups']),1);self.assertEqual(result['skipped'],[])

    def test_tampered_signature_and_receipt_rejected(self):
        spec=self.shared()
        p=spec['scope']+'/metadata.json';value=json.loads((self.root/p).read_text());value['protocol']['steps']=8
        self.put(p,value);self.rejected(spec,'signature')

    def test_signed_metadata_hash_must_match_completion(self):
        spec=self.signed_workflow();p=spec['scope']+'/TRAIN_DONE.json'
        value=json.loads((self.root/p).read_text());value['files']['metadata.json']='0'*64;self.put(p,value)
        self.rejected(spec,'metadata digest')

    def test_formal_final_missing_is_retained_not_promoted(self):
        spec=self.shared('fixed');(self.root/spec['formal']/'checkpoint_final.pt').unlink()
        self.rejected(spec)

    def test_branch_must_bind_to_its_shared_parent(self):
        spec=self.shared();run=spec['scope'].rsplit('/train/',1)[0]
        self.signed(run+'/PROTOCOL.json',dict(shared='f'*64,arm='residual_h6'))
        self.rejected(spec,'Branch not bound')

    def test_shared_formal_protocol_does_not_make_a_training_branch_smoke(self):
        spec=self.shared();p=spec['parent']+'/PROTOCOL.json'
        v=json.loads((self.root/p).read_text());v['protocol']['smoke']=False
        self.signed(p,v['protocol']);self.rejected(spec,'known smoke/formal budget')

    def test_signed_workflow_checks_last_update(self):
        spec=self.signed_workflow();self.put(spec['scope']+'/log_0002.json',dict(step=1))
        self.rejected(spec,'final training record')

    def test_unknown_scope_and_imagenet_smoke_cannot_be_injected(self):
        spec=self.legacy();spec['scope']='results/imagenet1k_sitB2_baseline_official80_smoke'
        self.rejected(spec,'Unsupported legacy')
        spec['scope']='results/places365_sitB2_ft_mcrr_lam0003_layer2_10ep_cached_hflip'
        self.rejected(spec,'Unsupported legacy')

    def test_parent_path_traversal_cannot_override_whitelist(self):
        spec=self.shared();spec['parent']='../outside'
        self.rejected(spec,'Unexpected shared smoke parent')

    def test_audit_cannot_inject_formal_model_into_target_list(self):
        spec=self.shared();p=spec['formal']+'/latest.pt'
        spec['audit_files'].update(self.pins([p]));self.rejected(spec,'outside exact smoke scope')

    def test_missing_receipt_for_target_refuses_group(self):
        spec=self.shared();p=spec['scope']+'/TRAIN_DONE.json';value=json.loads((self.root/p).read_text())
        del value['files']['latest.pt'];self.put(p,value)
        self.rejected(spec,'absent from producer receipt')

    def test_geometry_formal_config_and_metrics_are_required(self):
        spec=self.geometry();p='results/places365_geometry_pilot_v2/eval/repa_layer2_seed0/attempt_fixture/adm_metrics.json'
        self.put(p,dict(num_samples=50000,fid=2.,sfid=3.,inception_score=4.))
        self.rejected(spec,'metrics incomplete')

    def test_geometry_requires_exact_two_audited_weights(self):
        spec=self.geometry();spec['audit_files'].pop(spec['scope']+'/checkpoints/0000001.pt')
        self.rejected(spec,'reviewed pair')

    def test_legacy_formal_data_and_hyperparameters_must_match(self):
        spec=self.legacy();p=spec['formal']+'/run_metadata.json';value=json.loads((self.root/p).read_text())
        value['args']['lr']=1e-4;self.put(p,value)
        self.rejected(spec,'formal configuration differs')

    def test_legacy_non_smoke_budget_cannot_be_laundered_by_name(self):
        spec=self.legacy();p=spec['scope']+'/run_metadata.json';value=json.loads((self.root/p).read_text())
        value['args']['max_steps']=50000;self.put(p,value);self.rejected(spec,'budget or resume')

    def test_large_bounded_protocol_uses_shared_64mib_reader(self):
        spec=self.signed_workflow()
        with patch.object(safety,'load_json',wraps=safety.load_json) as read:
            result=self.discover(spec)
        self.assertEqual(len(result['groups']),1)
        self.assertTrue(all(c.kwargs.get('limit')==64*1024**2 for c in read.call_args_list))

    def test_duplicate_specs_do_not_create_duplicate_groups(self):
        spec=self.shared();result=policy.discover_smoke(self.root,[spec,copy.deepcopy(spec)])
        self.assertEqual(len(result['groups']),1)
        self.assertEqual(len(result['skipped']),1)
        self.assertIn('Duplicate',result['skipped'][0]['reason'])


if __name__=='__main__':unittest.main()
