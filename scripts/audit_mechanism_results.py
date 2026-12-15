"""Read-only archive audit; emits a compact JSON summary to stdout."""
import hashlib
import io
import json
from pathlib import Path
import statistics
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('baseline','repa','repa_linear','head_only','mcrr','disperse')
def digest(b): return hashlib.sha256(b).hexdigest()
def readtar(source):
    with tarfile.open(fileobj=io.BytesIO(source),mode='r:gz') as t:
        members=t.getmembers()
        assert len({m.name for m in members})==len(members)
        assert all(m.isfile() and '..' not in Path(m.name).parts for m in members)
        return {m.name:t.extractfile(m).read() for m in members}
def main():
    outer=readtar((ROOT/'results/places365_mechanism_pilot_v1_ALL_RESULTS.tar.gz').read_bytes())
    output={}; protocols=[]; evals=[]; initial=[]
    for arm in ARMS:
        receipt=json.loads(outer[arm+'_COMPLETE.json'])
        assert receipt['status']=='RESULTS_ONLY'
        assert digest(outer[receipt['archive']])==receipt['archive_digest']
        inner=readtar(outer[receipt['archive']])
        assert set(inner)==set(receipt['files'])
        for name,b in inner.items(): assert digest(b)==receipt['files'][name],name
        def get(suffix):
            matches=[b for n,b in inner.items() if n.endswith('/'+suffix)]
            assert len(matches)==1,suffix
            return json.loads(matches[0])
        meta=get('metadata.json'); p=meta['protocol']; protocols.append(p)
        td=get('TRAIN_DONE.json'); assert td['signature']==meta['signature']
        for name,h in td['files'].items():
            matches=[b for n,b in inner.items() if n.endswith('/train/'+arm+'/'+name)]
            assert len(matches)==1 and digest(matches[0])==h
        for n,h in p['sources'].items(): assert digest((ROOT/n).read_bytes())==h,n
        split=p['split']; assert not set(i//2 for i in split['train'])&set(i//2 for i in split['valid'])
        assert p['steps']==1000 and p['seed']==0
        metrics=None
        if arm!='head_only':
            done=get('DONE.json'); ep=done['protocol']; evals.append(ep)
            assert ep['train_signature']==meta['signature']
            b=[b for n,b in inner.items() if n.endswith('/adm_metrics.json')][0]
            assert digest(b)==done['metrics_sha256']
            metrics=json.loads(b); assert metrics['num_samples']==10000
        diags={}
        for step in (0,500,1000):
            d=get(f'diagnostics_{step:04d}.json'); assert d['signature']==meta['signature']
            if step==0:initial.append(d)
            groups={}
            for t in (.1,.5,.9):
                r=[x for x in d['records'] if x['t']==t]; assert len(r)==4
                groups[t]={k:statistics.mean(x[k] for x in r) for k in (
                    'flow','auxiliary','mean_pooled_norm','normalized_pooled_erank','raw_flat_distance')}
                gs=[x.get('shared_prefix_gradients') for x in r]
                if all(gs):
                    groups[t]['gradient']={k:statistics.mean(g[k] for g in gs) for k in ('cosine','ratio')}
                    groups[t]['negative_gradient_batches']=sum(g['cosine']<0 for g in gs)
            diags[step]=groups
        output[arm]=dict(metrics=metrics,diagnostics=diags,probe=get('probe.json')['records'],
            elapsed_training_seconds=get('log_1000.json')['elapsed'],environment=meta['environment'])
    for p in protocols[1:]:
        assert {k:v for k,v in p.items() if k not in ('arm','coefficient')}=={k:v for k,v in protocols[0].items() if k not in ('arm','coefficient')}
    for e in evals[1:]:
        assert {k:v for k,v in e.items() if k not in ('train_signature','checkpoint')}=={k:v for k,v in evals[0].items() if k not in ('train_signature','checkpoint')}
    for d in initial[1:]:
        assert d['rows']==initial[0]['rows']
        for a,b in zip(d['records'],initial[0]['records']):
            for k in ('flow','normalized_pooled_erank','raw_flat_distance'):assert a[k]==b[k],k
    for n,b in outer.items():
        if n.startswith('source/'):assert b==(ROOT/'scripts/places365_official_sit'/Path(n).name).read_bytes()
    print(json.dumps(dict(status='CONSISTENT_NOT_INDEPENDENTLY_REPRODUCED',arms=output),indent=2))
if __name__=='__main__':main()
