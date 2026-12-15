"""Verify archived C receipts and metrics; never reload checkpoints or resample."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

ROOT=Path(__file__).resolve().parents[1]


def read_archive(path):
    with tarfile.open(path) as tar:
        members=tar.getmembers()
        assert len({m.name for m in members})==len(members)
        assert all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                   and '..' not in PurePosixPath(m.name).parts for m in members)
        return {m.name:tar.extractfile(m).read() for m in members}


def sig(value): return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def main():
    raw=read_archive(ROOT/'results/places365_window_sampling_v1_RESULTS.tar.gz')
    data={n:json.loads(b) for n,b in raw.items() if n.endswith('.json') and not n.startswith('source/')}
    receipt=data['PROTOCOL.json']; cfg=receipt['protocol']; signature=receipt['signature']
    assert sig(cfg)==signature
    for k,v in dict(smoke=False,samples=10000,steps=250,seed=42,batch_size=8,weights='model',
                    sampler='heun',cfg=1.5,cfg_channels=3,forward_time=True,
                    high_window=[0.,.3],switch_step=75,cleanup=False).items(): assert cfg[k]==v,k
    for n,h in cfg['sources'].items():
        assert hashlib.sha256(raw['source/'+n.replace('\\','/')]).hexdigest()==h,n
        assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
    prior=read_archive(ROOT/'results/places365_teacher_mechanism_serial_v1_RESULTS.tar.gz')
    assert json.loads(prior['PROTOCOL.json'])['signature']==cfg['prior_signature']
    for arm in ('baseline','full'):
        assert cfg['provenance'][arm]['done']==json.loads(prior[f'train/{arm}/TRAIN_DONE.json'])
        assert cfg['provenance'][arm]['metadata']==json.loads(prior[f'train/{arm}/metadata.json'])
    summary=data['SUMMARY.json']; assert summary['signature']==signature and summary['smoke'] is False
    assert cfg['arms']==['baseline','full','full_high','full_rest']
    reference_noise=None; metrics={}; missing_large=[]; checked=0
    for arm in cfg['arms']:
        done=data[arm+'/DONE.json']; assert done['signature']==signature and done['num_samples']==10000
        for rel,h in done['files'].items():
            name=arm+'/'+rel.replace('\\','/')
            if name.endswith('.npz'):
                assert name not in raw; missing_large.append(name); continue
            assert hashlib.sha256(raw[name]).hexdigest()==h,name
            checked+=1
        prefix=next(arm+'/'+r.rsplit('/',1)[0]+'/' for r in done['files'] if r.endswith('/routing.json'))
        routing=data[prefix+'routing.json']
        assert routing['arm']==arm and routing['weights']=='model' and routing['high_fraction']==.3
        assert routing['boundary']=='interval-held'
        for key in ('baseline','full'):
            assert routing[key+'_checkpoint'].endswith('/train/'+key+'/checkpoint_final.pt')
        noise=routing['initial_noise']; assert len(noise)==1250
        for batch,item in enumerate(noise):
            assert item['shape']==[8,4,32,32]
            assert item['labels']==[(batch*8+i)%365 for i in range(8)]
            assert len(item['digest'])==64
        if reference_noise is None: reference_noise=noise
        else: assert reference_noise==noise
        metric=data[prefix+'adm_metrics.json']; assert metric==done['metrics']==summary['metrics'][arm]
        assert metric['num_samples']==10000 and metric['fid_note'] is None
        assert all(math.isfinite(metric[k]) for k in ('fid','sfid','inception_score'))
        ss=data[prefix+'summary_window_'+arm+'.json']
        assert ss['window_arm']==arm and ss['weights']=='model'
        assert ss['num_samples']==10000 and ss['num_steps']==250 and ss['cfg_scale']==1.5
        assert ss==data[prefix+'results.json']['window_'+arm]
        metrics[arm]={k:metric[k] for k in ('fid','sfid','inception_score')}
    old=json.loads(prior['SUMMARY.json'])['metrics']
    differences={a:{k:metrics[a][k]-old[a][k] for k in metrics[a]} for a in ('baseline','full')}
    print(json.dumps(dict(status='PASS',members=len(raw),sources=len(cfg['sources']),
        receipt_files_checked=checked,paired_noise_batches=1250,arms=4,metrics=metrics,
        old_endpoint_differences=differences,unavailable_sample_archives=len(missing_large),
        scope='receipt/source/metric consistency; no independent FID or sample digest recomputation'),indent=2))


if __name__=='__main__': main()
