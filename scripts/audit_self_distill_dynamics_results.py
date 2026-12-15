"""Read-only consistency and matrix audit of the three downloaded v2 arms."""
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import tarfile
import torch

ROOT=Path(__file__).resolve().parents[1]
ARMS=('sra_h2','residual_h8','residual_h6')
KEYS=('fid','sfid','inception_score')


def digest(value):return hashlib.sha256(value).hexdigest()
def signature(value):return digest(json.dumps(value,sort_keys=True).encode())
def common(value):return {k:v for k,v in value.items() if k not in ('checkpoint','train_signature')}


def main():
    torch.set_num_threads(1)
    path=ROOT/'results/places365_self_dynamics_v2_RESULTS.tar.gz'
    with tarfile.open(path) as tar:
        members=tar.getmembers()
        assert len({m.name for m in members})==len(members)
        assert all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                   and '..' not in PurePosixPath(m.name).parts for m in members)
        data={m.name:tar.extractfile(m).read() for m in members}
    js=lambda n:json.loads(data[n])
    summary=js('SUMMARY.json');contracts=[];diagnostics={};training_files=0;source_names=set();logs_by_arm={}
    identities=[]
    for arm in ARMS:
        receipt=js(arm+'/PROTOCOL.json');cfg=receipt['protocol']
        assert signature(cfg)==receipt['signature']
        expected=dict(workflow='places365_self_dynamics_v2',arm=arm,smoke=False,steps=1000,accum=32,
                      micro_batch=8,seed=0,lr=2e-5,teacher_layer=10,shallow=2,epsilon_absolute=.05,
                      warmup=200,refresh=50,teacher_noise_ratio=.1,noise_gate=.25)
        for k,v in expected.items():assert cfg[k]==v,(arm,k)
        identities.append({k:cfg[k] for k in ('init','paired','reference_signature')})
        layer,loss,coef=(2,'smooth_l1',.2) if arm=='sra_h2' else (int(arm[-1]),'cosine',.5)
        assert (cfg['student_layer'],cfg['loss'],cfg['coefficient'])==(layer,loss,coef)
        for n,h in cfg['sources'].items():
            assert digest(data['source/'+n])==h,(arm,n)
            assert digest((ROOT/n).read_bytes())==h,('local drift',n)
            source_names.add(n)
        meta=js(arm+'/train/full/metadata.json');done=js(arm+'/train/full/TRAIN_DONE.json')
        assert signature(meta['protocol'])==meta['signature']==done['signature']
        assert meta['protocol']['workflow']==receipt['signature'] and meta['protocol']['steps']==1000
        for n,h in done['files'].items():
            member=arm+'/train/full/'+n
            if n=='statistics_final.pt':member=arm+'/'+n
            if member in data:
                assert digest(data[member])==h,member
                training_files+=1
        ev=js(arm+'/eval/full/DONE.json');p=ev['protocol'];contracts.append(common(p))
        assert signature(p)==ev['signature']
        assert p['train_signature']==meta['signature']
        assert p['checkpoint']==done['files']['checkpoint_final.pt']
        metric_path=arm+'/eval/'+ev['metrics'].split('/eval/',1)[1]
        assert digest(data[metric_path])==ev['metrics_sha256']
        metrics=js(metric_path)
        assert metrics==summary['metrics'][arm] and metrics['num_samples']==10000
        assert all(math.isfinite(metrics[k]) for k in KEYS)
        ep=next(n for n in data if n.startswith(arm+'/eval/') and n.endswith('/evaluation_protocol.json'))
        assert js(ep)==p
        local=js(arm+'/SUMMARY.json')
        assert local['metrics'][arm]==metrics
        for ref in ('baseline','full'):
            assert local['metrics'][ref]==summary['metrics'][ref]
            for k in KEYS:
                assert math.isclose(local['deltas'][ref][k],metrics[k]-summary['metrics'][ref][k],abs_tol=1e-12)
        for k in KEYS:
            assert math.isclose(summary['deltas_vs_baseline'][arm][k],metrics[k]-summary['metrics']['baseline'][k],abs_tol=1e-12)
        logs=sorted((js(n) for n in data if n.startswith(arm+'/train/full/log_')),key=lambda r:r['step'])
        logs_by_arm[arm]=logs
        assert [r['step'] for r in logs]==[1]+list(range(100,1001,100))
        for r in logs:
            step=r['step'];scheduled=coef*min(1.,step/200)
            assert math.isclose(r['scheduled_coefficient'],scheduled,abs_tol=1e-12)
            assert math.isclose(r['coefficient'],0. if step==1 else scheduled,abs_tol=1e-12)
            assert math.isclose(r['teacher_beta'],min(.999,(1+step)/(10+step)),abs_tol=1e-12)
            assert r['stats_refresh_used']==(0 if step==1 else step-50)
            assert r['stats_refresh_after_step']==step and r['batch_images']==256
            assert 0<r['active_fraction']<1 and all(math.isfinite(v) for v in r.values())
            if step==1:assert r['weighted_aux']==0
            else:assert r['weighted_aux']>0 and 0<r['patch_weight_mean']<=2 and r['target_norm_mean']>0
        refreshes=sorted((js(n) for n in data if n.startswith(arm+'/train/full/stats_')),key=lambda r:r['step'])
        assert [r['step'] for r in refreshes]==[1]+list(range(50,1001,50))
        assert all(r['step']==r['updates'] and r['epsilon']==.05 and all(math.isfinite(v) for v in r.values()) for r in refreshes)
        state=torch.load(io.BytesIO(data[arm+'/statistics_final.pt']),map_location='cpu',weights_only=True)
        assert state['signature']==meta['signature']
        st=state['stats'];assert int(st['updates'])==1000 and bool(st['ready']) and int(st['refresh_step'])==1000
        assert all(torch.isfinite(v).all() for v in st.values())
        ss,sd,dd=st['ss'],st['sd'],st['dd'];ss=(ss+ss.T)/2;dd=(dd+dd.T)/2
        eye=torch.eye(len(ss),dtype=torch.float64);ridge=.01*(ss.trace()/len(ss)).clamp_min(1e-12)
        A=torch.linalg.solve(ss+ridge*eye,sd)
        rr=dd-sd.T@A-A.T@sd+A.T@ss@A;rr=(rr+rr.T)/2
        values,u=torch.linalg.eigh(rr)
        assert float(values.min())>=-1e-6*float(dd.trace()/len(dd))
        values=values.clamp_min(0);W=(u*(values+.05).rsqrt()[None,:])@u.T
        torch.testing.assert_close(A,st['A'],rtol=1e-7,atol=1e-8)
        torch.testing.assert_close(W,st['W'],rtol=1e-7,atol=1e-8)
        final=refreshes[-1]
        for k,v in dict(ridge=float(ridge),deep_trace=float(dd.trace()),residual_trace=float(values.sum()),
                        residual_fraction=float(values.sum()/dd.trace()),residual_eigen_min=float(values.min()),
                        residual_eigen_max=float(values.max())).items():
            assert math.isclose(final[k],v,rel_tol=1e-7,abs_tol=1e-8),(arm,k)
        sampled=[]
        for r in logs:
            if r['step'] in (1,100,200,1000):
                item=dict(r)
                if r['coefficient']>0:
                    item['weighted_error_per_active_image']=r['weighted_aux']/r['coefficient']/r['active_fraction']
                sampled.append(item)
        diagnostics[arm]=dict(final_statistics=final,selected_logs=sampled,
                              matrix_check='A and W independently recomputed; all finite, not zero',
                              maximum_whitening_gain=float((values+.05).rsqrt().max()))
    for ref in ('baseline','full'):
        prefix='reference/'+ref+'/'
        meta=js(prefix+'metadata.json');td=js(prefix+'TRAIN_DONE.json');ev=js(prefix+'eval_DONE.json')
        assert signature(meta['protocol'])==meta['signature']==td['signature']==ev['protocol']['train_signature']
        assert digest(data[prefix+'metadata.json'])==td['files']['metadata.json']
        assert signature(ev['protocol'])==ev['signature']
        assert ev['protocol']['checkpoint']==td['files']['checkpoint_final.pt']
        assert digest(data[prefix+'metrics.json'])==ev['metrics_sha256']
        assert js(prefix+'metrics.json')==summary['metrics'][ref]
        contracts.append(common(ev['protocol']))
    assert all(c==contracts[0] for c in contracts)
    assert (contracts[0]['samples'],contracts[0]['sample_seed'],contracts[0]['weights'],contracts[0]['steps'],contracts[0]['cfg'])==(10000,42,'model',250,1.5)
    assert all([r['active_fraction'] for r in logs_by_arm[a]]==[r['active_fraction'] for r in logs_by_arm[ARMS[0]]] for a in ARMS)
    previous={}
    for name,key in (('places365_sra_pilot_v1','sra'),('places365_self_residual_v1','self_residual'),
                     ('places365_self_residual_h6_cap_v1','self_residual_h6_cap'),('places365_whiten_full_v1','whiten_full')):
        with tarfile.open(ROOT/'results'/(name+'_RESULTS.tar.gz')) as tar:
            prior=json.load(tar.extractfile('SUMMARY.json'))
            if key=='sra':
                parent=json.load(tar.extractfile('PROTOCOL.json'))
                assert signature(parent['protocol'])==parent['signature']
                expected_identity={k:parent['protocol'][k] for k in ('init','paired','reference_signature')}
                assert all(value==expected_identity for value in identities)
            for ref in ('baseline','full'):assert prior['metrics'][ref]==summary['metrics'][ref]
            ev=json.load(tar.extractfile('eval/full/DONE.json'));assert common(ev['protocol'])==contracts[0]
            previous[key]={k:prior['metrics'][key][k] for k in KEYS}
    vs_old={arm:{k:summary['metrics'][arm][k]-previous[key][k] for k in KEYS}
            for arm,key in zip(ARMS,('sra','self_residual','self_residual_h6_cap'))}
    print(json.dumps(dict(status='CONSISTENT',members=len(data),source_files=len(source_names),
        included_training_files_checked=training_files,statistics_refreshes_per_arm=21,
        metrics={a:{k:v[k] for k in KEYS} for a,v in summary['metrics'].items()},
        deltas_vs_baseline=summary['deltas_vs_baseline'],previous=previous,deltas_vs_previous=vs_old,
        diagnostics=diagnostics,limitations='No local training, sampling, heldout feature/gradient audit or independent FID recomputation; weights/samples absent.'),indent=2))


if __name__=='__main__':main()
