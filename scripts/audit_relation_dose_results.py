"""Read-only validation of relation-dose archive, per-image bootstrap and controls."""
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    with tarfile.open(ROOT/'results/places365_relation_dose_v1_RESULTS.tar.gz') as t:
        names=t.getnames(); assert len(names)==len(set(names))
        for m in t.getmembers(): assert m.isfile() and not PurePosixPath(m.name).is_absolute() and '..' not in PurePosixPath(m.name).parts
        raw={m.name:t.extractfile(m).read() for m in t.getmembers()}
    read=lambda n:json.loads(raw[n]); h=lambda b:hashlib.sha256(b).hexdigest()
    p=read('PROTOCOL.json'); cfg=p['protocol']; sig=p['signature']
    assert h(json.dumps(cfg,sort_keys=True).encode())==sig
    assert not cfg['smoke'] and cfg['times']==[.5,.9] and cfg['doses']==[0.,.1,.25,.5,1.]
    sets=[set(np.asarray(cfg['panel'][k])//2) for k in ('direction','observer','test')]
    assert list(map(len,sets))==[2920,2920,1460]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    for name,digest in cfg['sources'].items():
        assert h(raw['source/'+name.replace('\\','/')])==digest
        assert h((ROOT/name).read_bytes())==digest,name
    n=1460; rng=np.random.default_rng(1717); ix=rng.integers(n,size=(1000,n)); checks=0
    def check(a,s):
        nonlocal checks
        a=np.asarray(a); assert a.shape==(n,) and np.isfinite(a).all()
        values=[a.mean(),*np.quantile(a[ix].mean(1),[.025,.975])]
        assert s['n']==n and np.allclose(values,[s['mean'],*s['ci95']],rtol=1e-8,atol=1e-12)
        checks+=1
    summary=read('SUMMARY.json'); assert summary['signature']==sig
    for arm in cfg['arms']:
        for tau in cfg['times']:
            for condition in cfg['conditions']:
                name=f'{arm}_t{tau:.1f}_{condition}'; path='cells/'+name+'.json'
                cell=read(path); done=read(path.replace('.json','.DONE.json'))
                assert done['signature']==sig and done['digest']==h(raw[path]) and cell['signature']==sig
                assert cell['rows']==cfg['panel']['test'] and cell['summary']==summary['cells'][name]
                base=cell['baseline']; inter=cell['interventions']
                for v in list(base.values())+list(cell['observer_template_mse'].values()): assert len(v)==n and np.isfinite(v).all()
                print('CELL',name,'baseMSE',np.mean(base['flow_mse']),'observer_ratio',*[round(np.mean(base[l+'_relation_s0'])/np.mean(cell['observer_template_mse'][l+'_relation_s0']),4) for l in ('8','11')])
                for dose in cfg['doses']:
                    target=inter[f'target_a{dose}']; s=cell['summary'][str(dose)]
                    for k,v in target.items(): check(v,s[k])
                    for k in base: check(np.array(target[k])-base[k],s[k+'_minus_unperturbed'])
                    if dose==0:
                        assert np.max(np.abs(target['velocity_change_mse']))==0
                        assert np.max(np.abs(target['flow_mse_delta']))==0
                        continue
                    for seed in cfg['random_seeds']:
                        random=inter[f'random_{seed}_a{dose}']
                        assert np.allclose(target['hidden_delta_norm'],random['hidden_delta_norm'],rtol=1e-4,atol=1e-6)
                        assert np.allclose(np.array(random['flow_mse'])-base['flow_mse'],random['flow_mse_delta'],rtol=1e-8,atol=1e-12)
                    for k in target:
                        avg=np.mean([inter[f'random_{seed}_a{dose}'][k] for seed in cfg['random_seeds']],axis=0)
                        check(avg,s[k+'_random_average']); check(np.array(target[k])-avg,s[k+'_target_minus_random'])
                    print(' dose',dose,'hidden%',round(s['hidden_relative_norm']['mean']*100,3),
                          'rel8/11%',*[round(s[l+'_relation_s0_minus_unperturbed']['mean']/np.mean(base[l+'_relation_s0'])*100,3) for l in ('8','11')],
                          'MSE_delta',s['flow_mse_delta']['mean'],'random',s['flow_mse_delta_random_average']['mean'],
                          'excessCI',s['flow_mse_delta_target_minus_random']['ci95'],
                          'class_pp',*[round(s[l+'_class_correct_minus_unperturbed']['mean']*100,2) for l in ('8','11')])
    print('PASS',dict(members=len(names),sources=len(cfg['sources']),cells=8,summary_checks=checks))
if __name__=='__main__': main()
