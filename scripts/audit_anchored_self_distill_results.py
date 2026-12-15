"""Read-only audit of the mature-baseline frozen-target experiment."""
import hashlib
import io
import json
import math
from pathlib import Path,PurePosixPath
import sys
import tarfile
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit.anchored_self_distill import tensor_digest

ARMS=('baseline','sra_residual_h2','residual_h6')
KEYS=('fid','sfid','inception_score')


def digest(b):return hashlib.sha256(b).hexdigest()
def sig(x):return digest(json.dumps(x,sort_keys=True).encode())
def common(x):return {k:v for k,v in x.items() if k not in ('checkpoint','train_signature')}


def main():
    torch.set_num_threads(1)
    archive=ROOT/'results/places365_anchored_mid50k_v1_2k_RESULTS.tar.gz'
    with tarfile.open(archive) as tar:
        members=tar.getmembers()
        assert len({m.name for m in members})==len(members)
        assert all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                   and '..' not in PurePosixPath(m.name).parts for m in members)
        data={m.name:tar.extractfile(m).read() for m in members}
    js=lambda n:json.loads(data[n])
    receipt=js('shared/PROTOCOL.json');cfg=receipt['protocol'];assert sig(cfg)==receipt['signature']
    expected=dict(workflow='places365_anchored_mid50k_v1_2k',smoke=False,steps=2000,origin_step=50000,
        cache='data/places365_train_latents_official_hflip',seed=0,lr=2e-5,micro_batch=8,accum=32,
        teacher_layer=10,shallow=2,ridge_relative=.01,epsilon_absolute=.05,
        calibration_batches=100,calibration_batch=32,calibration_seed=9001,warmup=200)
    for k,v in expected.items():assert cfg[k]==v,k
    assert cfg['origin_info']==dict(step=50000,has_rng=False,has_sampler=False,optimizer_restored=True)
    assert cfg['data']['latents.npy']['shape']==[3606920,4,32,32]
    for n,h in cfg['sources'].items():
        assert digest(data['source/'+n])==h,n
        assert digest((ROOT/n).read_bytes())==h,('local source drift',n)
    done=js('shared/anchor.DONE.json');assert done['signature']==receipt['signature']
    for n,h in done['files'].items():assert digest(data['shared/'+n])==h,n
    anchor=torch.load(io.BytesIO(data['shared/anchor.pt']),map_location='cpu',weights_only=True)
    assert anchor['signature']==receipt['signature'] and anchor['source_model_digest']==cfg['source_model_digest']
    state=anchor['stats'];assert int(state['updates'])==1 and bool(state['ready']) and int(state['refresh_step'])==0
    assert all(torch.isfinite(v).all() for v in state.values())
    ss,sd,dd=state['ss'],state['sd'],state['dd'];ss=(ss+ss.T)/2;dd=(dd+dd.T)/2
    ridge=.01*(ss.trace()/len(ss)).clamp_min(1e-12)
    A=torch.linalg.solve(ss+ridge*torch.eye(len(ss),dtype=torch.float64),sd)
    rr=dd-sd.T@A-A.T@sd+A.T@ss@A;rr=(rr+rr.T)/2
    values,vectors=torch.linalg.eigh(rr)
    assert values.min()>-1e-6*(dd.trace()/len(dd))
    values=values.clamp_min(0)
    W=(vectors*(values+.05).rsqrt()[None,:])@vectors.T
    torch.testing.assert_close(A,state['A'],rtol=1e-7,atol=1e-8)
    torch.testing.assert_close(W,state['W'],rtol=1e-7,atol=1e-8)
    torch.testing.assert_close(state['W'],state['W'].T,rtol=1e-7,atol=1e-8)
    cal=js('shared/calibration.json')
    assert cal['signature']==receipt['signature'] and cal['source_step']==50000
    assert cal['images']==len(cal['rows'])==len(set(cal['rows']))==3200
    assert min(cal['rows'])>=0 and max(cal['rows'])<3606920
    assert cal['tokens']==3200*256 and cal['teacher_code_interval']==[.9,.975]
    assert cal['teacher_before']==cal['teacher_after']==cfg['source_model_digest']
    for k,v in dict(ridge=float(ridge),deep_trace=float(dd.trace()),residual_trace=float(values.sum()),
                    residual_fraction=float(values.sum()/dd.trace()),residual_eigen_min=float(values.min()),
                    residual_eigen_max=float(values.max())).items():
        assert math.isclose(cal['diagnostics'][k],v,rel_tol=1e-7,abs_tol=1e-8),k
    anchor_digest=tensor_digest({k:state[k] for k in ('A','W')})
    summary=js('SUMMARY.json');logs_by_arm={};contracts=[];checked=0;diagnostics={}
    for arm in ARMS:
        branch=js(arm+'/PROTOCOL.json')
        assert sig(branch['protocol'])==branch['signature']==sig(dict(shared=receipt['signature'],arm=arm))
        prefix=arm+'/train/full/';meta=js(prefix+'metadata.json');td=js(prefix+'TRAIN_DONE.json')
        assert sig(meta['protocol'])==meta['signature']==td['signature']
        p=meta['protocol']
        assert p['workflow']==receipt['signature'] and p['condition']==arm and p['settings']==cfg['arms'][arm]
        assert p['steps']==2000 and p['origin_step']==50000 and p['anchor_signature']==digest(data['shared/anchor.pt'])
        assert meta['source_sha256']==cfg['source_sha256'] and meta['source']==cfg['source']
        assert meta['origin_rng_mode']=='common fork seed/sampler; source lacks complete trajectory state'
        for n,h in td['files'].items():
            if prefix+n in data:
                assert digest(data[prefix+n])==h,prefix+n
                checked+=1
        freeze=js(prefix+'freeze_verification.json')
        assert freeze['teacher_before']==freeze['teacher_after']==cfg['source_model_digest']
        if arm=='baseline':
            assert freeze['baseline_has_no_teacher'] and freeze['anchor_before'] is None and freeze['anchor_after'] is None
        else:
            assert not freeze['baseline_has_no_teacher']
            assert freeze['anchor_before']==freeze['anchor_after']==anchor_digest
        logs=sorted((js(n) for n in data if n.startswith(prefix+'log_')),key=lambda r:r['step'])
        assert [r['step'] for r in logs]==[1]+list(range(100,2001,100))
        for r in logs:
            assert r['global_step']==50000+r['step'] and all(math.isfinite(v) for v in r.values())
            assert math.isclose(r['coefficient'],cfg['arms'][arm]['coefficient']*min(1.,r['step']/200),abs_tol=1e-12)
            assert 0<r['active_fraction']<1
            if arm=='baseline':assert r['weighted_aux']==r['patch_weight_mean']==r['target_norm_mean']==0
            else:assert r['weighted_aux']>0 and 0<r['patch_weight_mean']<=2 and r['target_norm_mean']>0
        logs_by_arm[arm]=logs
        selected=[]
        for r in logs:
            if r['step'] in (1,200,2000):
                row=dict(r)
                if row['coefficient']>0:
                    row['weighted_error_per_active_image']=r['weighted_aux']/r['coefficient']/r['active_fraction']
                selected.append(row)
        diagnostics[arm]=selected
        ev=js(arm+'/eval/full/DONE.json');contract=ev['protocol']
        assert sig(contract)==ev['signature']
        assert contract['train_signature']==meta['signature'] and contract['checkpoint']==td['files']['checkpoint_final.pt']
        n=arm+'/eval/'+ev['metrics'].split('/eval/',1)[1]
        assert digest(data[n])==ev['metrics_sha256']
        metrics=js(n);assert metrics==summary['metrics'][arm] and metrics['num_samples']==10000
        assert all(math.isfinite(metrics[k]) for k in KEYS)
        ep=next(n for n in data if n.startswith(arm+'/eval/') and n.endswith('/evaluation_protocol.json'))
        assert js(ep)==contract
        for name,h in contract['code'].items():assert digest((ROOT/name).read_bytes())==h,name
        contracts.append(common(contract))
        if arm!='baseline':
            for key in KEYS:
                assert math.isclose(summary['deltas_vs_continued_baseline'][arm][key],
                                    metrics[key]-summary['metrics']['baseline'][key],abs_tol=1e-12)
    assert all(c==contracts[0] for c in contracts)
    assert (contracts[0]['samples'],contracts[0]['sample_seed'],contracts[0]['weights'],contracts[0]['sampler'],
            contracts[0]['steps'],contracts[0]['cfg'],contracts[0]['cfg_channels'])==(10000,42,'model','heun',250,1.5,3)
    for arm in ARMS:
        assert [r['active_fraction'] for r in logs_by_arm[arm]]==[r['active_fraction'] for r in logs_by_arm['baseline']]
        assert logs_by_arm[arm][0]['flow']==logs_by_arm['baseline'][0]['flow']
    for a,b in zip(logs_by_arm['sra_residual_h2'],logs_by_arm['residual_h6']):
        assert a['patch_weight_mean']==b['patch_weight_mean'] and a['target_norm_mean']==b['target_norm_mean']
    print(json.dumps(dict(status='CONSISTENT',members=len(data),sources=len(cfg['sources']),
        included_training_records_verified=checked,calibration=dict(rows=cal['images'],tokens=cal['tokens'],
        fits=int(state['updates']),residual_fraction=cal['diagnostics']['residual_fraction'],
        whitening_max_gain=float((values+.05).rsqrt().max()),matrices='A/W independently reconstructed and frozen digest matches'),
        metrics={a:{k:v[k] for k in KEYS} for a,v in summary['metrics'].items()},
        deltas=summary['deltas_vs_continued_baseline'],training_diagnostics=diagnostics,
        limitations='No local retraining, sampling, teacher/student checkpoint inspection or independent metric recomputation.'),indent=2))


if __name__=='__main__':main()
