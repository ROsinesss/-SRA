"""Read-only archive consistency checks; no model execution or extraction."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'results/places365_teacher_mechanism_serial_v1_RESULTS.tar.gz'


def digest(b): return hashlib.sha256(b).hexdigest()
def sig(x): return digest(json.dumps(x,sort_keys=True).encode())


def main():
    with tarfile.open(ARCHIVE) as tar:
        members=tar.getmembers()
        assert len({m.name for m in members})==len(members)
        assert all(m.isfile() and not PurePosixPath(m.name).is_absolute() and '..' not in PurePosixPath(m.name).parts for m in members)
        data={m.name:tar.extractfile(m).read() for m in members}
    js=lambda n:json.loads(data[n])
    receipt=js('PROTOCOL.json'); cfg=receipt['protocol']; assert sig(cfg)==receipt['signature']
    assert cfg['smoke'] is False and cfg['steps']==1000 and cfg['fork_step']==500
    for n,h in cfg['sources'].items():
        assert digest(data['source/'+n])==h,n
        assert digest((ROOT/n).read_bytes())==h,('local source drift',n)
    arms=('baseline','full','stop','mean','shuffle')
    for arm in arms:
        prefix='train/'+arm+'/'
        meta=js(prefix+'metadata.json'); done=js(prefix+'TRAIN_DONE.json')
        assert sig(meta['protocol'])==meta['signature']==done['signature']
        assert meta['protocol']['workflow']==receipt['signature']
        for n,h in done['files'].items():
            if n.endswith('.json'): assert digest(data[prefix+n])==h
        assert js(prefix+'log_1000.json')['step']==1000
    stop=js('train/stop/metadata.json')['protocol']
    assert stop['fork_digest']==js('train/full/TRAIN_DONE.json')['files']['fork.pt']
    assert stop['parent_signature']==js('train/full/metadata.json')['signature']
    metrics=js('SUMMARY.json')['metrics']
    for arm in arms:
        done=js(f'eval/{arm}/DONE.json'); p=done['protocol']
        assert sig(p)==done['signature']
        assert p['train_signature']==js(f'train/{arm}/metadata.json')['signature']
        assert p['checkpoint']==js(f'train/{arm}/TRAIN_DONE.json')['files']['checkpoint_final.pt']
        assert (p['samples'],p['sample_seed'],p['weights'],p['steps'],p['cfg'])==(10000,42,'model',250,1.5)
        name='eval/'+done['metrics'].split('/eval/',1)[1]
        assert digest(data[name])==done['metrics_sha256']
        assert metrics[arm]==js(name)
    print('METRICS',json.dumps(metrics,indent=2))
    panel=cfg['panel']; assert not(set(np.array(panel['fit'])//2)&set(np.array(panel['test'])//2))
    print('READOUT arm t condition velocityMSE h8_gain% h11_gain%')
    for arm in (*arms,'baseline_mid','full_mid'):
        source=arm.removesuffix('_mid'); key='fork.pt' if arm.endswith('_mid') else 'checkpoint_final.pt'
        rsig=sig(dict(workflow=receipt['signature'],checkpoint=js(f'train/{source}/TRAIN_DONE.json')['files'][key]))
        for t in (.1,.5,.9):
            for cond in ('conditional','unconditional'):
                name=f'readout/{arm}/t{t:.1f}_{cond}.json'; r=js(name); done=js(name.replace('.json','.DONE.json'))
                assert done['digest']==digest(data[name]) and done['signature']==r['signature']==rsig
                assert r['test_rows']==panel['test']
                assert len(r['velocity_mse_per_image'])==1460
                assert np.isclose(np.mean(r['velocity_mse_per_image']),r['velocity_mse'],rtol=1e-12)
                gains=[]
                for k in ('8','11'):
                    z=r['layers'][k]['matched']
                    assert np.isclose(np.mean(z['mse_per_image']),z['mse'],rtol=1e-6)
                    gains.append(100*(1-z['mse']/z['class_mean_null_mse']))
                print(arm,t,cond,round(r['velocity_mse'],8),*[round(g,4) for g in gains])
    print('HEAD arm t condition full16 head16 final16 overlap16 head_basis_full_energy16 trace_ratio')
    for arm in ('baseline','late'):
        for t in (.5,.9):
            for cond in ('conditional','unconditional'):
                name=f'head_control/{arm}_t{t:.1f}_{cond}.json'; r=js(name); done=js(name.replace('.json','.DONE.json'))
                assert done['digest']==digest(data[name]) and done['signature']==r['signature']==receipt['signature']
                npz=name.replace('.json','.npz'); assert digest(data[npz])==r['covariance_digest']
                z=r['results']
                with np.load(io.BytesIO(data[npz]),allow_pickle=False) as matrices:
                    for mode in ('actual_h8','actual_h11','head_only_at_h8'):
                        fit,test,basis=[matrices[mode+'_'+k] for k in ('fit','test','basis')]
                        assert np.isfinite(fit).all() and np.isfinite(test).all()
                        assert np.allclose(basis.T@basis,np.eye(768),atol=1e-8)
                        eig=np.linalg.eigvalsh(fit)[::-1].clip(0)
                        assert np.allclose(eig,z[mode]['spectrum'],rtol=1e-6,atol=1e-12)
                        for rank in (16,32,64):
                            q=basis[:,:rank]; energy=np.trace(q.T@test@q)/np.trace(test)
                            assert np.isclose(energy,z[mode]['top_energy'][str(rank)],rtol=1e-8)
                    for rank in (16,32,64):
                        q=matrices['actual_h8_basis'][:,:rank]; u=matrices['head_only_at_h8_basis'][:,:rank]
                        overlap=np.sum((q.T@u)**2)/rank
                        assert np.isclose(overlap,z['same_h8_comparison'][str(rank)]['overlap']['mean_squared_cosine'],rtol=1e-8)
                p=z['same_h8_comparison']['16']
                print(arm,t,cond,*[round(z[m]['top_energy']['16'],5) for m in ('actual_h8','head_only_at_h8','actual_h11')],round(p['overlap']['mean_squared_cosine'],5),round(p['direct_basis_full_heldout_energy'],5),round(z['head_only_at_h8']['trace']/z['actual_h8']['trace'],4))
    print('PASS: 5 endpoints, 42 readout cells, 8 head cells; archived sources and receipts consistent. Weights/samples not independently recomputed.')


if __name__=='__main__':
    with threadpool_limits(limits=1): main()
