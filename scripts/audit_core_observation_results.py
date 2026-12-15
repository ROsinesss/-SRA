"""Read-only audit of returned observation archive; emits checked compact metrics."""
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
    with tarfile.open(ROOT/'results/places365_core_observation_v1_RESULTS.tar.gz') as t:
        members=t.getmembers()
        assert all(m.isfile() for m in members)
        raw={m.name:t.extractfile(m).read() for m in members}
        assert len(raw)==len(members)==51
    p=json.loads(raw['PROTOCOL.json']);cfg=p['protocol'];sig=p['signature']
    assert digest(json.dumps(cfg,sort_keys=True).encode())==sig
    assert digest(raw['source/observe_core_models.py'])==cfg['code']
    assert raw['source/observe_core_models.py']==(ROOT/'scripts/places365_official_sit/observe_core_models.py').read_bytes()
    for n,h in cfg['dependencies'].items():assert digest((ROOT/n).read_bytes())==h
    panel=cfg['panel'];assert len(panel['fit'])==1460 and len(panel['test'])==730 and len(panel['spatial'])==64
    assert not set(i//2 for i in panel['fit'])&set(i//2 for i in panel['test'])
    records={};elapsed=0
    with tarfile.open(ROOT/'results/places365_core_weights_v1_REPORT.tar.gz') as old:
        for arm in ('baseline','repa','repa_linear'):
            assert json.load(old.extractfile(arm+'_COMPLETE.json'))==cfg['provenance'][arm]['receipt']
            assert json.load(old.extractfile('train/'+arm+'/metadata.json'))==cfg['provenance'][arm]['metadata']
    for arm in ('baseline','repa','repa_linear'):
        provenance=cfg['provenance'][arm]
        for n,h in provenance['receipt']['weights'].items():
            if arm+'/'+n in cfg['weights']:assert h==cfg['weights'][arm+'/'+n]
        for tau in (0.,.1,.5,.9):
            for cond in ('conditional','unconditional'):
                name=f'{arm}_t{tau:.1f}_{cond}'
                d=json.loads(raw[name+'.json']);done=json.loads(raw[name+'.DONE.json'])
                assert d['signature']==done['signature']==sig and digest(raw[name+'.json'])==done['digest']
                assert (d['arm'],d['t'],d['condition'])==(arm,tau,cond)
                assert set(d['layers'])=={'2','5','8','11'}
                assert len(d['flow_mse_per_image'])==730
                assert np.isclose(d['flow_mse'],np.mean(d['flow_mse_per_image']),atol=1e-10)
                for layer in d['layers'].values():
                    for score in layer['classification'].values():
                        if isinstance(score,dict):
                            assert len(score['top1_per_image'])==730
                            assert np.isclose(score['top1'],np.mean(score['top1_per_image']),atol=1e-7)
                    r=layer['teacher_readout']
                    for key in ('cosine','mse','residual_cosine'):
                        assert len(r[key+'_per_image'])==730
                        assert np.isclose(r[key],np.mean(r[key+'_per_image']),atol=1e-7)
                records[arm,tau,cond]=d;elapsed+=d['elapsed_seconds']
    teacher=json.loads(raw['teacher.json']);assert teacher['signature']==sig
    print('PASS: 24 cells, 96 layer records, byte digests, source/dependencies, panel split, per-image aggregates')
    print('Cell elapsed hours:',elapsed/3600)
    print('Teacher top1:',teacher['classification']['true_labels']['top1'])
    for cond in ('unconditional','conditional'):
        print('\nCONDITION',cond)
        for tau in (0.,.1,.5,.9):
            for arm in ('baseline','repa','repa_linear'):
                d=records[arm,tau,cond];b=records['baseline',tau,cond]
                print(arm,tau,'flow',round(d['flow_mse'],6),'delta%',round(100*(d['flow_mse']/b['flow_mse']-1),3),'head',d['native_head_cosine'])
                for k,l in d['layers'].items():
                    r=l['teacher_readout'];s=d['spatial']['independent_noise'][k]
                    print(k,'class',round(100*l['classification']['true_labels']['top1'],2),'rescos',round(r['residual_cosine'],4),'mse/null',round(r['mse']/r['positional_mean_null']['mse'],4),'erank',round(l['geometry']['centered_pooled_erank'],2),'spatial',round(s['match_top1'],4),'cka',round(l['teacher_pooled_cka'],4))
    print('VAE flip MSE',next(iter(records.values()))['cached_vae_flip_mse'])
    rng=np.random.default_rng(42);ix=rng.integers(0,365,(5000,365))
    print('Exploratory paired class-bootstrap 95% intervals: conditional flow difference, not training-seed uncertainty')
    for tau in (0.,.1,.5,.9):
        base=np.array(records['baseline',tau,'conditional']['flow_mse_per_image'])
        for arm in ('repa','repa_linear'):
            diff=(np.array(records[arm,tau,'conditional']['flow_mse_per_image'])-base).reshape(365,2).mean(1)
            print(arm,tau,float(diff.mean()),np.quantile(diff[ix].mean(1),[.025,.975]).tolist())

if __name__=='__main__':main()
