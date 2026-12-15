"""Read-only archive audit; recompute matched subsets and image-bootstrap CIs."""
import json
import numpy as np
from audit_final_hidden_content_results import ROOT, read_archive, digest, sig, near


def estimate(x):
    x = np.asarray(x)
    means = x[np.random.default_rng(817).integers(0, len(x), (1000, len(x)))].mean(1)
    return dict(mean=float(x.mean()), ci95=np.quantile(means, [.025, .975]).tolist(), n=len(x))


def check(record, values):
    expected = estimate(values)
    assert record['n'] == expected['n']
    near(record['mean'], expected['mean'])
    near(record['ci95'], expected['ci95'])


def main():
    data = read_archive(ROOT/'results/places365_output_matched_content_v1_RESULTS.tar.gz')
    old = read_archive(ROOT/'results/places365_final_hidden_content_v1_RESULTS.tar.gz')
    js = lambda n: json.loads(data[n])
    receipt = js('PROTOCOL.json'); cfg = receipt['protocol']; parent = cfg['parent']
    assert sig(cfg) == receipt['signature'] and not cfg['smoke']
    assert sig(parent) == cfg['previous_signature'] == json.loads(old['PROTOCOL.json'])['signature']
    sources = dict(parent['sources'])
    sources['scripts/places365_official_sit/output_matched_content_audit.py'] = cfg['source']
    for name, h in sources.items():
        assert digest(data['source/'+name]) == digest((ROOT/name).read_bytes()) == h, name
    summary = js('SUMMARY.json'); assert summary['signature'] == receipt['signature']
    records = []; paired = {}; maxerr = 0.; counts = {}
    for key, summary_cell in summary['cells'].items():
        name = 'cells/'+key+'.json'; cell = js(name); done = js(name.replace('.json', '.DONE.json'))
        assert cell['signature'] == done['signature'] == receipt['signature']
        assert digest(data[name]) == done['digest'] and cell['summary'] == summary_cell
        prior = json.loads(old[name]); assert cell['rows'] == parent['panel']['test'] == prior['rows']
        assert len(cell['rows']) == 365 and cell['sham_max_abs'] <= 1e-6
        near(cell['baseline_flow_mse'], prior['baseline_flow_mse'])
        for component, q in cell['basis'].items():
            q = np.asarray(q); assert q.shape == (768,16)
            assert np.allclose(q.T@q, np.eye(16), atol=2e-5)
            near(q, prior['basis'][component])
            for field, vals in cell['readout'][component].items():
                near(vals, prior['readout']['11'][component][field])
        for k, row in summary_cell.items():
            component = k.rsplit('_a',1)[0]
            target = {n:np.asarray(v) for n,v in cell['interventions'][k+'_target'].items()}
            randoms = [{n:np.asarray(v) for n,v in cell['interventions'][k+'_'+str(seed)].items()} for seed in parent['random_seeds']]
            for item in [target,*randoms]:
                for v in item.values(): assert len(v)==365 and np.isfinite(v).all()
                near(item['flow_delta'], item['error_cross_term']+item['velocity_change_mse'])
            near(target['target_rms']**2, target['velocity_change_mse'])
            m = cfg['matching']
            valid = (target['relative_hidden_norm']<=m['max_hidden_relative']) & (target['target_rms']>=m['min_rms'])
            assert np.array_equal(valid,target['valid'])
            mask = valid.copy()
            for seed,r in zip(parent['random_seeds'],randoms):
                near(r['target_rms'],target['target_rms'])
                near(r['achieved_rms']**2,r['velocity_change_mse'])
                err = abs(r['achieved_rms']-r['target_rms'])
                success = r['bracket_found'].astype(bool) & (r['target_rms']>=m['min_rms']) & (err<=m['atol']+m['rtol']*r['target_rms'])
                assert np.array_equal(success,r['success'])
                assert np.array_equal(r['reason']==0,success)
                assert np.all(r['scale']<=r['scale_cap']+1e-7) and np.all(r['scale']>=0)
                assert np.max(r['relative_hidden_norm'])<=m['max_hidden_relative']+1e-6
                near(r['relative_rms_error'],err/np.maximum(r['target_rms'],m['min_rms']))
                assert row['failure_counts'][str(seed)] == {str(i):int((r['reason']==i).sum()) for i in range(4)}
                for i in range(4): counts[i]=counts.get(i,0)+int((r['reason']==i).sum())
                mask &= success
            assert row['n_matched']==mask.sum() and row['n_target_valid']==valid.sum()
            near(row['coverage'],mask.mean())
            assert row['matched_rows']==np.asarray(cell['rows'])[mask].tolist()
            assert row['status']==('MATCHED' if mask.mean()>=.95 else 'LOW_COVERAGE_DO_NOT_GENERALIZE')
            if not mask.any(): assert row['comparison'] is None; continue
            rand = lambda f: np.mean([r[f] for r in randoms],0)
            difference = lambda f: target[f]-rand(f)
            values = {f:difference(f) for f in ('flow_delta','error_cross_term','velocity_change_mse')}
            values['energy_corrected_flow_delta']=values['flow_delta']-values['velocity_change_mse']
            near(values['energy_corrected_flow_delta'],values['error_cross_term'])
            for c in cell['basis']:
                base=np.asarray(cell['readout'][c]['fit'])
                values['readout_'+c]=difference('readout_'+c)
                values['target_readout_delta_'+c]=target['readout_'+c]-base
                values['random_readout_delta_'+c]=rand('readout_'+c)-base
            for f,vals in values.items(): check(row['comparison'][f],vals[mask])
            for f,vals in {'target_flow_delta':target['flow_delta'],'random_flow_delta':rand('flow_delta'),
                           'target_hidden_relative':target['relative_hidden_norm'],'random_hidden_relative':rand('relative_hidden_norm')}.items(): check(row[f],vals[mask])
            e=max(r['relative_rms_error'][mask].max() for r in randoms)
            near(e,row['max_relative_rms_error']); maxerr=max(maxerr,e)
            records.append(dict(cell=key,component=component,dose=float(k.rsplit('_a',1)[1]),coverage=row['coverage'],
                flow=row['comparison']['flow_delta'],corrected=row['comparison']['energy_corrected_flow_delta'],
                target=row['target_flow_delta']['mean'],random=row['random_flow_delta']['mean'],
                teacher_damage=row['comparison']['target_readout_delta_'+component]['mean'],
                random_damage=row['comparison']['random_readout_delta_'+component]['mean']))
            paired[key,k]=(mask,values['energy_corrected_flow_delta'])
    assert len(summary['cells'])==30 and len(records)==120
    print('PASS: source hashes, protocol ancestry, 30 cells, 120 subsets, all means/CIs, energy identities, RMS constraints.')
    print('coverage range',min(r['coverage'] for r in records),max(r['coverage'] for r in records),'low coverage',sum(r['coverage']<.95 for r in records),'max relative RMS error',maxerr,'reason counts',counts)
    print('positive/negative/zero-containing CIs',sum(r['flow']['ci95'][0]>0 for r in records),sum(r['flow']['ci95'][1]<0 for r in records),sum(r['flow']['ci95'][0]<=0<=r['flow']['ci95'][1] for r in records))
    for r in records:
        if r['dose']==.25 and r['cell'].endswith('conditional') and not r['cell'].endswith('unconditional'):
            print(json.dumps(r))
    print('FULL minus BASELINE paired difference-of-differences:')
    for t in parent['times']:
        for c in parent['conditions']:
            for component in ('image_mean','patch_residual'):
                k=component+'_a0.25'; a,x=paired[f'full_t{t:.1f}_{c}',k]; b,y=paired[f'baseline_t{t:.1f}_{c}',k]
                print(t,c,component,json.dumps(estimate((x-y)[a&b])))


if __name__=='__main__': main()
