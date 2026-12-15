"""Non-extracting evidence and cross-round protocol audit; no heavy computation."""
import json
import math
from pathlib import Path
import statistics as s
from audit_mechanism_results import readtar, digest, ROOT

def pick(d,name):
    found=[b for n,b in d.items() if n.endswith('/'+name)]
    assert len(found)==1,name
    return json.loads(found[0])

def main():
    old=readtar((ROOT/'results/places365_mechanism_pilot_v1_ALL_RESULTS.tar.gz').read_bytes())
    oldarm=readtar(old['repa_linear_evidence.tar.gz'])
    oldp=pick(oldarm,'metadata.json')['protocol']; olde=pick(oldarm,'DONE.json')['protocol']
    outer=readtar((ROOT/'results/places365_gradient_pilot_v1_ALL_RESULTS.tar.gz').read_bytes())
    result={}
    for name,b in outer.items():
        if name.startswith('source/'):
            assert b==(ROOT/'scripts/places365_official_sit'/Path(name).name).read_bytes()
    for arm in ('linear_weak','linear_conflict'):
        receipt=json.loads(outer[arm+'_COMPLETE.json']);assert receipt['status']=='COMPLETE_FINAL_WEIGHTS_RETAINED'
        assert digest(outer[receipt['archive']])==receipt['archive_digest']
        d=readtar(outer[receipt['archive']]);assert set(d)==set(receipt['files'])
        for name,b in d.items():assert digest(b)==receipt['files'][name]
        meta=pick(d,'metadata.json');p=meta['protocol'];sig=meta['signature']
        td=pick(d,'TRAIN_DONE.json');assert td['signature']==sig
        for name,h in td['files'].items():
            b=[b for n,b in d.items() if n.endswith('/train/'+arm+'/'+name)]
            assert len(b)==1 and digest(b[0])==h
        for name,h in p['sources'].items():assert digest((ROOT/name).read_bytes())==h
        ignore={'schema','arm','coefficient','gradient_rule','sources'}
        assert {k:v for k,v in p.items() if k not in ignore}=={k:v for k,v in oldp.items() if k not in ignore}
        for name,h in oldp['sources'].items():
            if not name.endswith('/mechanism_pilot.py'):assert p['sources'][name]==h
        assert p['coefficient']==(.1 if arm=='linear_weak' else .5)
        assert p['gradient_rule']==('unmodified_sum' if arm=='linear_weak' else 'global_prefix_projection_after_accum_before_adam')
        done=pick(d,'DONE.json');assert done['protocol']['train_signature']==sig
        e=done['protocol'];ignore_eval={'checkpoint','train_signature','code'}
        assert {k:v for k,v in e.items() if k not in ignore_eval}=={k:v for k,v in olde.items() if k not in ignore_eval}
        for name,h in olde['code'].items():
            if not name.endswith('/run_mechanism_pilot.py'):assert e['code'][name]==h
        metricb=[b for n,b in d.items() if n.endswith('/adm_metrics.json')][0]
        assert digest(metricb)==done['metrics_sha256'];metrics=json.loads(metricb);assert metrics['num_samples']==10000
        gs=sorted([json.loads(b) for n,b in d.items() if '/gradient_' in n],key=lambda x:x['step'])
        assert [g['step'] for g in gs]==list(range(1,1001))
        for g in gs:
            assert g['signature']==sig
            assert g['project_enabled']==(arm=='linear_conflict')
            assert g['conflict']==(g['dot_before']<0)
            assert g['projected']==(arm=='linear_conflict' and g['conflict'])
            if g['projected']:
                assert abs(g['dot_after'])<=1e-6*max(g['flow_norm']*g['aux_norm_before'],1e-6)
                expected=g['aux_norm_before']**2-g['dot_before']**2/g['flow_norm']**2
                assert math.isclose(g['aux_norm_after']**2,expected,rel_tol=1e-5,abs_tol=1e-10)
            else:assert math.isclose(g['dot_after'],g['dot_before'],abs_tol=1e-12)
        diagnostics={}
        for step in (0,500,1000):
            diag=pick(d,f'diagnostics_{step:04d}.json');assert diag['signature']==sig
            if step==0:
                od=pick(oldarm,'diagnostics_0000.json');assert diag['rows']==od['rows']
                for a,b in zip(diag['records'],od['records']):
                    for k in ('flow','auxiliary','normalized_pooled_erank','raw_flat_distance'):assert a[k]==b[k]
            diagnostics[step]={str(t):{k:s.mean(x[k] for x in diag['records'] if x['t']==t) for k in ('flow','auxiliary')} for t in (.1,.5,.9)}
        result[arm]=dict(metrics=metrics,probe=pick(d,'probe.json')['records'],diagnostics=diagnostics,
            gradient_steps=len(gs),conflicts=sum(g['conflict'] for g in gs),projected=sum(g['projected'] for g in gs),
            mean_gradient={k:s.mean(g[k] for g in gs) for k in ('cosine_before','cosine_after','ratio_before','ratio_after','removed_fraction')},
            retained_manifest=pick(d,'retained_weights.json'))
    print(json.dumps(dict(status='CONSISTENT_NOT_INDEPENDENTLY_REPRODUCED',results=result),indent=2))

if __name__=='__main__':main()
