"""Audit local restore report against the original evidence, without loading weights."""
import json
from audit_mechanism_results import ROOT,readtar,digest

def main():
    pack=readtar((ROOT/'results/places365_core_weights_v1_REPORT.tar.gz').read_bytes())
    old=readtar((ROOT/'results/places365_mechanism_pilot_v1_ALL_RESULTS.tar.gz').read_bytes())
    ref=json.loads(pack['core_weights_reference.json']);wf=json.loads(pack['WORKFLOW.json'])
    assert digest(pack['core_weights_reference.json'])==wf['reference']
    assert digest(pack['source/restore_core_weights.py'])==wf['wrapper']
    assert pack['source/restore_core_weights.py']==(ROOT/'scripts/places365_official_sit/restore_core_weights.py').read_bytes()
    assert wf['cleanup'] is False
    assert ref['source_digest']==digest((ROOT/'results/places365_mechanism_pilot_v1_ALL_RESULTS.tar.gz').read_bytes())
    results={}
    for arm in ('baseline','repa','repa_linear'):
        oldarm=readtar(old[arm+'_evidence.tar.gz'])
        def previous(n):
            hits=[b for k,b in oldarm.items() if k.endswith('/'+n)]
            assert len(hits)==1
            return json.loads(hits[0])
        def current(n):return json.loads(pack['train/'+arm+'/'+n])
        r=ref['arms'][arm];receipt=json.loads(pack[arm+'_COMPLETE.json'])
        assert receipt['status']=='COMPLETE_ALL_WEIGHTS_RETAINED'
        assert r['metadata']==previous('metadata.json')
        meta=current('metadata.json');assert meta['protocol']==r['metadata']['protocol']
        assert meta['signature']==r['metadata']['signature']
        td=current('TRAIN_DONE.json');assert td['signature']==meta['signature']
        for n,h in td['files'].items():assert digest(pack['train/'+arm+'/'+n])==h,n
        assert set(receipt['weights'])=={'checkpoint_final.pt','projector_final.pt','latest.pt'}
        assert r['checkpoint_digest']==previous('DONE.json')['protocol']['checkpoint']
        match=receipt['weights']['checkpoint_final.pt']==r['checkpoint_digest']
        assert match==receipt['checkpoint_byte_match_to_original']
        assert not match and receipt['generation_evaluation']=='NOT_REEVALUATED_DO_NOT_ASSIGN_OLD_FID'
        differences={}
        for step in (0,500,1000):
            name=f'diagnostics_{step:04d}.json';a=current(name);b=previous(name)
            assert b==r['diagnostics'][name]
            assert a['rows']==b['rows'] and len(a['records'])==len(b['records'])==12
            bymetric={k:max(abs(x[k]-y[k]) for x,y in zip(a['records'],b['records'])) for k in
                      ('flow','auxiliary','normalized_pooled_erank','raw_flat_distance')}
            assert max(bymetric.values())==receipt['comparison'][name]['max_abs_difference']
            assert (a['records']==b['records'])==receipt['comparison'][name]['exact_records']
            differences[step]=bymetric
        a=current('probe.json')['records'];b=previous('probe.json')['records']
        assert previous('probe.json')==r['probe']
        pd=max(abs(x[s][k]-y[s][k]) for x,y in zip(a,b) for s in ('train','heldout') for k in ('cosine','mse'))
        assert pd==receipt['comparison']['probe.json']['max_abs_difference']
        results[arm]=dict(checkpoint_bytes_match=match,probe_max_abs_difference=pd,
            diagnostics=differences,old_environment=r['metadata']['environment'],new_environment=meta['environment'])
    print(json.dumps(dict(status='CONSISTENT_REPORT_WEIGHTS_NOT_LOCALLY_INSPECTED',results=results),indent=2))

if __name__=='__main__':main()
