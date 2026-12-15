"""Consistency audit of returned core-content evidence, without executing its code."""
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def digest(b):return hashlib.sha256(b).hexdigest()
def sig(v):return digest(json.dumps(v,sort_keys=True).encode())
def readtar(path):
    with tarfile.open(path) as t:
        members=t.getmembers();assert all(m.isfile() for m in members)
        raw={m.name:t.extractfile(m).read() for m in members}
        assert len(raw)==len(members)
        return raw
def main():
    raw=readtar(ROOT/'results/places365_core_content_v1_RESULTS.tar.gz');assert len(raw)==56
    p=json.loads(raw['PROTOCOL.json']);cfg=p['protocol'];assert sig(cfg)==p['signature']
    old=json.loads(readtar(ROOT/'results/places365_core_observation_v1_RESULTS.tar.gz')['PROTOCOL.json'])
    assert cfg['previous_protocol']==old
    assert digest(raw['source/core_content_followup.py'])==cfg['code']
    assert raw['source/core_content_followup.py']==(ROOT/'scripts/places365_official_sit/core_content_followup.py').read_bytes()
    fit=cfg['panel']['fit'];test=cfg['panel']['test'];assert (len(fit),len(test))==(5840,1460)
    assert len(set(fit))==len(fit) and len(set(test))==len(test)
    assert all(x%2==0 for x in fit+test) and not set(x//2 for x in fit)&set(x//2 for x in test)
    records={}
    for arm in ('baseline','repa','repa_linear'):
        e=json.loads(raw[f'eval/{arm}/DONE.json']);c=e['protocol'];assert c==cfg['evaluation'][arm]
        assert sig(c)==e['signature'] and digest(raw[f'eval/{arm}/adm_metrics.json'])==e['metrics_sha256']
        assert c['checkpoint']==old['protocol']['weights'][arm+'/checkpoint_final.pt']
        for k,v in dict(samples=10000,sample_seed=42,weights='model',sampler='heun',steps=250,cfg=1.5,cfg_channels=3,label_mode='cycle',batch=8).items():assert c[k]==v
        for n,h in c['code'].items():assert digest((ROOT/n).read_bytes())==h
        metrics=json.loads(raw[f'eval/{arm}/adm_metrics.json']);assert metrics['num_samples']==10000
        assert all(np.isfinite(metrics[k]) for k in ('fid','sfid','inception_score'))
        print('GEN',arm,{k:metrics[k] for k in ('fid','sfid','inception_score')})
        for tau in (0.,.1,.5,.9):
            for cond in ('conditional','unconditional'):
                name=f'{arm}_t{tau:.1f}_{cond}';d=json.loads(raw[name+'.json']);done=json.loads(raw[name+'.DONE.json'])
                assert d['signature']==done['signature']==p['signature'] and digest(raw[name+'.json'])==done['digest']
                assert (d['arm'],d['t'],d['condition'])==(arm,tau,cond) and set(d['layers'])=={'2','5','8','11'}
                for l in d['layers'].values():
                    assert set(l)=={'matched','shuffled_same_class_fit','class_mean_only','ridge'}
                    for name2 in ('matched','shuffled_same_class_fit','class_mean_only'):
                        r=l[name2]
                        for avg,values,n in [('mse','mse_per_image',1460),('residual_cosine','residual_cosine_per_image',1460),('same_class_retrieval','retrieval_per_class',365),('pair_difference_mse','pair_mse_per_class',365),('pair_difference_zero_null','pair_null_per_class',365),('pair_difference_cosine','pair_cosine_per_class',365)]:
                            a=np.array(r[values]);assert len(a)==n and np.isfinite(a).all()
                            assert np.isclose(r[avg],a.mean(),rtol=1e-6,atol=1e-9)
                    assert np.isclose(l['class_mean_only']['same_class_retrieval'],.25)
                records[arm,tau,cond]=d
    print('PASS 24 readout cells, 96 layers, 3 evaluations, identities, source, per-image/per-class aggregates')
    for cond in ('unconditional','conditional'):
        print('\n',cond)
        for tau in (0.,.1,.5,.9):
            for arm in ('baseline','repa','repa_linear'):
                print(arm,tau)
                for k,l in records[arm,tau,cond]['layers'].items():
                    a=l['matched'];s=l['shuffled_same_class_fit']
                    print(k,'paircos',round(a['pair_difference_cosine'],4),'shuffle',round(s['pair_difference_cosine'],4),'pairERRratio',round(a['pair_difference_mse']/a['pair_difference_zero_null'],4),'retrieval',round(a['same_class_retrieval']*100,2),'shuffleRET',round(s['same_class_retrieval']*100,2))
    rng=np.random.default_rng(42);ix=rng.integers(0,365,(5000,365))
    for tau in (.5,.9):
        for k in ('2','11'):
            base=records['baseline',tau,'unconditional']['layers'][k]['matched']
            for arm in ('repa','repa_linear'):
                a=records[arm,tau,'unconditional']['layers'][k]['matched']
                delta=np.array(a['pair_cosine_per_class'])-base['pair_cosine_per_class']
                print('exploratory paired class CI',tau,k,arm,float(delta.mean()),np.quantile(delta[ix].mean(1),[.025,.975]).tolist())

if __name__=='__main__':main()
