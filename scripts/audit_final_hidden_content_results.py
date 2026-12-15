"""Audit archived last-hidden experiment receipts and recompute numeric summaries."""
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def digest(b): return hashlib.sha256(b).hexdigest()
def sig(x): return digest(json.dumps(x,sort_keys=True).encode())
def read_archive(path):
    with tarfile.open(path) as tar:
        members=tar.getmembers()
        assert len({m.name for m in members})==len(members)
        assert all(m.isfile() and not PurePosixPath(m.name).is_absolute() and '..' not in PurePosixPath(m.name).parts for m in members)
        return {m.name:tar.extractfile(m).read() for m in members}
def near(a,b): assert np.allclose(a,b,rtol=1e-7,atol=1e-12),(a,b)
def check_summary(record,values):
    values=np.asarray(values); assert len(values)==record['n']==365 and np.isfinite(values).all()
    near(record['mean'],values.mean())
    means=values[np.random.default_rng(817).integers(0,len(values),(1000,len(values)))].mean(1)
    near(record['ci95'],np.quantile(means,[.025,.975]))


def main():
    data=read_archive(ROOT/'results/places365_final_hidden_content_v1_RESULTS.tar.gz')
    old=read_archive(ROOT/'results/places365_teacher_mechanism_serial_v1_RESULTS.tar.gz')
    js=lambda n:json.loads(data[n]); prior=json.loads(old['PROTOCOL.json'])
    receipt=js('PROTOCOL.json'); cfg=receipt['protocol']; assert sig(cfg)==receipt['signature']
    assert cfg['smoke'] is False and cfg['prior_signature']==prior['signature']
    assert cfg['rank']==16 and cfg['doses']==[.1,.25] and cfg['intervene']==11
    for n,h in cfg['sources'].items():
        assert digest(data['source/'+n])==h,n
        assert digest((ROOT/n).read_bytes())==h,('local drift',n)
    for arm,record in cfg['provenance'].items():
        assert record['metadata']==json.loads(old[f'train/{arm}/metadata.json'])
        assert record['digest']==json.loads(old[f'train/{arm}/TRAIN_DONE.json'])['files']['checkpoint_final.pt']
    rows=np.asarray(cfg['panel']['test']); fit=np.asarray(cfg['panel']['fit'])
    assert len(rows)==365 and len(fit)==5840 and not set(rows//2)&set(fit//2)
    assert rows.tolist()==np.array(prior['protocol']['panel']['test']).reshape(365,4)[:,0].tolist()
    summaries=js('SUMMARY.json')['cells']; records=[]; gains=[]; cross=[]
    for arm in cfg['arms']:
        for t in cfg['times']:
            for condition in cfg['conditions']:
                key=f'{arm}_t{t:.1f}_{condition}'; name='cells/'+key+'.json'
                d=js(name); done=js(name.replace('.json','.DONE.json'))
                assert d['signature']==done['signature']==receipt['signature']
                assert digest(data[name])==done['digest'] and d['summary']==summaries[key]
                assert d['rows']==rows.tolist() and (d['arm'],d['t'],d['condition'])==(arm,t,condition)
                assert d['sham_max_abs']<=1e-6
                qs={k:np.array(v) for k,v in d['basis'].items()}
                for q in qs.values(): assert q.shape==(768,16) and np.allclose(q.T@q,np.eye(16),atol=2e-5)
                s=np.linalg.svd(qs['image_mean'].T@qs['patch_residual'],compute_uv=False).clip(0,1)
                near(d['component_direction_overlap']['mean_squared_cosine'],np.mean(s*s))
                near(d['component_direction_overlap']['principal_angles_degrees'],np.arccos(s)*180/np.pi)
                for layer,x in d['readout'].items():
                    for component,r in x.items():
                        for v in r.values(): assert len(v)==365 and np.isfinite(v).all()
                        g=100*(1-np.mean(r['fit'])/np.mean(r['class_mean']))
                        gains.append((arm,t,condition,layer,component,g))
                        assert np.mean(r['fit'])<np.mean(r['nullfit']) # Explicit test, not assumed.
                for component in qs:
                    for dose in cfg['doses']:
                        k=f'{component}_a{dose}'; target=d['interventions'][k+'_target']; out=d['summary'][k]
                        randoms=[d['interventions'][k+'_'+str(s)] for s in cfg['random_seeds']]
                        for item in [target,*randoms]:
                            for v in item.values(): assert len(v)==365 and np.isfinite(v).all()
                            near(item['flow_delta'],np.array(item['error_cross_term'])+item['velocity_change_mse'])
                        for r in randoms: assert np.allclose(target['delta_norm'],r['delta_norm'],rtol=1e-5,atol=1e-6)
                        for metric in ('flow_delta','velocity_change_mse','error_cross_term','relative_hidden_norm','post_modulation_relative_norm'):
                            check_summary(out[metric],target[metric])
                        check_summary(out['target_minus_random_flow'],np.array(target['flow_delta'])-np.mean([r['flow_delta'] for r in randoms],0))
                        for other in qs:
                            base=np.array(d['readout']['11'][other]['fit'])
                            check_summary(out['readout_delta_'+other],np.array(target['readout_'+other])-base)
                            check_summary(out['readout_target_minus_random_'+other],np.array(target['readout_'+other])-np.mean([r['readout_'+other] for r in randoms],0))
                        gain=np.mean(d['readout']['11'][component]['class_mean'])-np.mean(d['readout']['11'][component]['fit'])
                        if gain>1e-12: near(out['fraction_readout_gain_lost'],out['readout_delta_'+component]['mean']/gain)
                        else: assert out['fraction_readout_gain_lost'] is None
                        records.append(dict(arm=arm,t=t,condition=condition,component=component,dose=dose,
                            flow=out['flow_delta']['mean'],excess=out['target_minus_random_flow']['mean'],ci=out['target_minus_random_flow']['ci95'],
                            lost=out['fraction_readout_gain_lost'],hidden=out['relative_hidden_norm']['mean'],post=out['post_modulation_relative_norm']['mean'],
                            cross=out['error_cross_term']['mean'],square=out['velocity_change_mse']['mean'],overlap=float(np.mean(s*s))))
                        cross.append(out['error_cross_term']['ci95'])
    print('PASS: 30 cells / 120 target-dose summaries; all per-image summaries and bootstrap intervals recomputed; source/provenance/receipts consistent.')
    print('GAIN percentages: arm time condition layer component gain')
    for row in gains:
        if row[2]=='conditional' and row[3]=='11': print(*row[:-1],round(row[-1],4))
    print('FUNCTION dose .25 conditional: arm t content flow_delta excess_random CI lost_gain% hidden% post% cross quadratic overlap')
    for r in records:
        if r['condition']=='conditional' and r['dose']==.25:
            print(r['arm'],r['t'],r['component'],*[round(r[k],9) for k in ('flow','excess')],r['ci'],round(100*r['lost'],2) if r['lost'] is not None else None,
                  round(100*r['hidden'],3),round(100*r['post'],3),r['cross'],r['square'],round(r['overlap'],3))
    for component in qs:
        for dose in cfg['doses']:
            rr=[r for r in records if r['component']==component and r['dose']==dose]
            print('EXCESS SIGNS',component,dose,'positiveCI',sum(r['ci'][0]>0 for r in rr),'negativeCI',sum(r['ci'][1]<0 for r in rr),'total',len(rr))
    print('CROSS CI including zero',sum(lo<=0<=hi for lo,hi in cross),'/',len(cross))


if __name__=='__main__': main()
