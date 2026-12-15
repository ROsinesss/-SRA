"""Read-only numeric/integrity audit of the A+B1 result archive (no model execution)."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def sig(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def main():
    archive=ROOT/'results/places365_noise_content_v1_RESULTS.tar.gz'
    with tarfile.open(archive) as tar:
        members=tar.getmembers(); names=[m.name for m in members]
        assert len(names)==len(set(names))
        assert all(m.isfile() and not PurePosixPath(m.name).is_absolute() and '..' not in PurePosixPath(m.name).parts for m in members)
        raw={m.name:tar.extractfile(m).read() for m in members}
    data={k:json.loads(v) for k,v in raw.items() if k.endswith('.json') and not k.startswith('source/')}
    p=data['PROTOCOL.json']; cfg=p['protocol']; signature=p['signature']
    assert sig(cfg)==signature and cfg['smoke'] is False
    assert cfg['arms']==['baseline','full'] and cfg['times']==[.1,.5,.9]
    assert cfg['layers']==[8,11] and cfg['noise_streams']==[0,1,2]
    assert cfg['cfg_channels']==3 and cfg['cfg_scale']==1.5 and cfg['cleanup'] is False
    for name,h in cfg['sources'].items():
        assert hashlib.sha256(raw['source/'+name.replace('\\','/')]).hexdigest()==h
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h, name
    fit,test=[np.array(cfg['panel'][k]) for k in ('fit','test')]
    assert len(fit)==5840 and len(test)==1460
    assert len(set(fit//2))==len(fit) and len(set(test//2))==len(test)
    assert not set(fit//2)&set(test//2)
    n=len(test); rng=np.random.default_rng(1717)
    bootstrap=np.stack([rng.integers(n,size=n) for _ in range(1000)])
    count=0
    def check(values,reported):
        nonlocal count
        a=np.asarray(values,dtype=float)
        assert a.shape==(n,) and np.isfinite(a).all()
        np.testing.assert_allclose(a.mean(),reported['mean'],rtol=1e-10,atol=1e-13)
        np.testing.assert_allclose(np.quantile(a[bootstrap].mean(1),[.025,.975]),reported['ci95'],rtol=1e-10,atol=1e-13)
        assert reported['n']==n
        count+=1
    summary=data['SUMMARY.json']; assert summary['signature']==signature
    for name,row in data.items():
        if not name.startswith('cells/') or name.endswith('.DONE.json'): continue
        assert row['signature']==signature and row['rows']==test.tolist()
        done=data[name.replace('.json','.DONE.json')]
        assert done['signature']==signature and done['digest']==hashlib.sha256(raw[name]).hexdigest()
        stem=PurePosixPath(name).stem
        assert summary['cells'][stem]==row['summary']
        if stem.startswith('A_'):
            for layer,groups in row['scores'].items():
                for group,values in groups.items():
                    reported=row['summary'][layer][group]
                    for key,v in values.items(): check(v,reported[key])
                    for dest,key in [('mismatch_minus_matched','mismatched_fit'),('wrong_target_minus_matched','wrong_image_target')]:
                        check(np.array(values[key])-values['matched'],reported[dest])
        else:
            assert row['noise_streams']==[0,1,2]
            for condition,values in row['per_stream'].items():
                v={k:np.asarray(x) for k,x in values.items()}
                assert all(x.shape==(3,n) for x in v.values())
                np.testing.assert_allclose(v['benefit'],v['baseline_mse']-v['full_mse'],atol=1e-12)
                np.testing.assert_allclose(v['benefit'],v['directional_benefit']-v['change_energy'],atol=1e-12)
                for key,x in v.items(): check(x.mean(0),row['summary'][condition][key])
                assert row['summary'][condition]['fraction_images_benefit_positive']==float((v['benefit'].mean(0)>0).mean())
                assert row['summary'][condition]['fraction_images_positive_all_streams']==float((v['benefit']>0).all(0).mean())
            assert row['cfg']['channels']==3 and row['cfg']['scale']==1.5
            check(np.mean(row['cfg']['change_energy_per_stream'],axis=0),row['cfg']['summary'])
    for tau in cfg['times']:
        b=data[f'cells/B_t{tau:.1f}.json']
        for c in cfg['conditions']:
            a=[data[f'cells/A_{arm}_t{tau:.1f}_{c}.json'] for arm in cfg['arms']]
            benefit=np.mean(b['per_stream'][c]['benefit'],axis=0)
            for l in ('8','11','latent'):
                for g in ('spatial','global_mean'):
                    gain=np.array(a[0]['scores'][l][g]['matched'])-a[1]['scores'][l][g]['matched']
                    report=summary['paired_comparisons'][f't{tau:.1f}_{c}'][l][g]
                    check(gain,report['baseline_minus_full_readout_mse'])
                    corr=report['correlation_with_velocity_benefit_exploratory']
                    if np.std(gain)>1e-15: np.testing.assert_allclose(corr,np.corrcoef(gain,benefit)[0,1],atol=1e-12)
                    else: assert corr is None
            assert a[0]['scores']['latent']==a[1]['scores']['latent']
    assert len(summary['cells'])==15
    print(json.dumps(dict(status='PASS',members=len(members),cells=15,summary_checks=count,
                          fit_images=len(fit),test_images=n,sources=len(cfg['sources']),
                          scope='archive consistency; not independent model/feature recomputation'),indent=2))


if __name__=='__main__': main()
