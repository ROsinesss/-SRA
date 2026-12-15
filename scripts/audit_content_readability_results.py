"""Read-only archive consistency audit; no extraction or model execution."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def main():
    with tarfile.open(ROOT/'results/places365_content_readability_v1_RESULTS.tar.gz') as tar:
        names=tar.getnames()
        assert len(names)==len(set(names))
        for m in tar.getmembers():
            assert m.isfile() and not PurePosixPath(m.name).is_absolute() and '..' not in PurePosixPath(m.name).parts
        raw={m.name:tar.extractfile(m).read() for m in tar.getmembers()}
    read=lambda n:json.loads(raw[n])
    p=read('PROTOCOL.json'); cfg=p['protocol']; sig=p['signature']
    h=lambda b:hashlib.sha256(b).hexdigest()
    assert h(json.dumps(cfg,sort_keys=True).encode())==sig
    assert not cfg['smoke'] and cfg['times']==[.1,.5,.9] and cfg['classes']==365
    fit,test=map(np.asarray,(cfg['panel']['fit'],cfg['panel']['test']))
    assert len(fit)==5840 and len(test)==1460
    assert len(set(fit//2))==len(fit) and len(set(test//2))==len(test) and not set(fit//2)&set(test//2)
    for name,digest in cfg['sources'].items():
        assert h(raw['source/'+name.replace('\\','/')])==digest
        assert h((ROOT/name).read_bytes())==digest, name
    n=len(test); rng=np.random.default_rng(1717)
    indices=rng.integers(n,size=(1000,n)); checks=0
    def ci(a):
        a=np.asarray(a,dtype=float); assert a.shape==(n,) and np.isfinite(a).all()
        return dict(mean=float(a.mean()),ci95=np.quantile(a[indices].mean(1),[.025,.975]).tolist(),n=n)
    def check(a,s):
        nonlocal checks
        actual=ci(a)
        assert s['n']==n and np.allclose([s['mean'],*s['ci95']],[actual['mean'],*actual['ci95']],atol=1e-12,rtol=1e-9)
        checks+=1
    cells={}
    for name in names:
        if not name.endswith('.DONE.json'): continue
        done=read(name); target=name.replace('.DONE.json','.json')
        assert done['signature']==sig and done['digest']==h(raw[target])
        value=read(target); assert value['signature']==sig and value['rows']==test.tolist()
        if target.startswith('cells/'): cells[target[6:-5]]=value
    assert len(cells)==12
    for cell in cells.values():
        for layer,groups in cell['scores'].items():
            for name,v in groups.items():
                if name=='classification':
                    for k in ('true_labels','shuffled_fit_labels'):
                        a=np.array(v[k]['top1_per_image']); assert a.shape==(n,) and np.isin(a,[0,1]).all()
                        assert abs(a.mean()-v[k]['top1'])<1e-7
                    continue
                for k,a in v['errors'].items(): check(a,v['summary'][k])
                check(np.array(v['errors']['class_position'])-v['errors']['matched'],v['excess_over_class_template'])
                assert np.isclose(np.mean(v['errors']['matched'])/np.mean(v['errors']['class_position']),v['class_template_relative_mse'],rtol=1e-6)
    summary=read('SUMMARY.json'); assert summary['signature']==sig
    for tau in cfg['times']:
        for condition in cfg['conditions']:
            a,b=(cells[f'{arm}_t{tau:.1f}_{condition}']['scores'] for arm in ('baseline','full'))
            for layer in ('8','11'):
                for name,v in a[layer].items():
                    if name=='classification': continue
                    check(np.array(v['errors']['matched'])-b[layer][name]['errors']['matched'],summary['paired_baseline_minus_full_mse'][f't{tau:.1f}_{condition}'][layer][name])
            print('CELL',tau,condition)
            for layer in ('8','11'):
                print(' LAYER',layer,'class_top1',[round(x[layer]['classification']['true_labels']['top1']*100,2) for x in (a,b)])
                for name in ('relation_s0','relation_s2','relation_s4','patch_s0','blur_change_s2','blur_change_s4'):
                    base,full=a[layer][name],b[layer][name]
                    gain=ci(np.array(base['errors']['matched'])-full['errors']['matched'])
                    print(' ',name,'ratio_to_template',*[round(x['class_template_relative_mse'],4) for x in (base,full)],
                          'full_vs_base_pct',round(100*(1-full['summary']['matched']['mean']/base['summary']['matched']['mean']),2),
                          'gainCI',gain['ci95'])
    teacher=read('teacher.json')['scores']
    print('TEACHER', {k: v['true_labels']['top1'] for k,v in teacher.items() if k.startswith('class')})
    print('PASS',dict(members=len(names),sources=len(cfg['sources']),cells=len(cells),recomputed_summaries=checks))

if __name__=='__main__': main()
