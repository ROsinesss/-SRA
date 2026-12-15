"""Restore three original pilot models without cleanup, sampling or protocol changes."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
from scripts.places365_official_sit import mechanism_pilot as training
from scripts.places365_official_sit.geometry_pilot import atomic_json, load_paired, sha256, signature

ARMS=('baseline','repa','repa_linear')
RUN_KEY='places365_core_weights_v1'


def checked_file(root,path):
    path=Path(path)
    path.resolve().relative_to(root.resolve())
    for p in (path,*path.parents):
        if p==root.parent:break
        if p.is_symlink():raise ValueError('Symlink not supported: '+str(path))
    if not path.is_file():raise ValueError('Missing file: '+str(path))
    return path


def validate_training(folder,reference):
    reject_links(folder)
    meta=json.loads((folder/'metadata.json').read_text())
    if meta['protocol']!=reference['metadata']['protocol'] or meta['signature']!=reference['metadata']['signature']:
        raise ValueError('Training protocol differs from original evidence')
    done=json.loads((folder/'TRAIN_DONE.json').read_text())
    if done['signature']!=meta['signature']:raise ValueError('TRAIN_DONE signature mismatch')
    for name,h in done['files'].items():
        if Path(name).name!=name:raise ValueError('Unsafe training evidence name')
        checked_file(folder,folder/name)
        if sha256(folder/name)!=h:raise ValueError('Training evidence changed: '+name)
    return meta


def reject_links(folder):
    folder=Path(folder)
    if folder.is_symlink():raise ValueError('Symlink output forbidden')
    if folder.exists():
        for p in folder.rglob('*'):
            if p.is_symlink():raise ValueError('Symlink file/directory forbidden: '+str(p))


def load_final_pair(folder,reference):
    validate_training(folder,reference)
    final=checked_file(folder,folder/'checkpoint_final.pt')
    latest=checked_file(folder,folder/'latest.pt')
    # Locally generated trusted project checkpoints; never load arbitrary downloaded weights.
    ck=torch.load(latest,map_location='cpu',weights_only=False)
    if ck['signature']!=reference['metadata']['signature'] or ck['step']!=1000:
        raise ValueError('Resume checkpoint is not the expected final step')
    model=torch.load(final,map_location='cpu',weights_only=False)['model']
    if set(model)!=set(ck['model']):raise ValueError('Model state keys differ')
    for k,v in model.items():
        if not torch.isfinite(v).all() or not torch.equal(v,ck['model'][k]):
            raise ValueError('Final/resume model differs or is nonfinite: '+k)
    with torch.random.fork_rng(devices=[]):
        expected=training.Objective(reference['metadata']['protocol']['arm'])
    expected.load_state_dict(ck['objective'],strict=True)
    for k,v in ck['objective'].items():
        if not torch.isfinite(v).all():raise ValueError('Nonfinite projector: '+k)
    return ck['objective']


def reuse_status(folder,reference):
    if not (folder/'checkpoint_final.pt').is_file() or not (folder/'latest.pt').is_file():
        return False,'final or matching final-step resume/projector absent'
    try:
        checked_file(folder,folder/'checkpoint_final.pt')
        if sha256(folder/'checkpoint_final.pt')!=reference['checkpoint_digest']:
            return False,'old checkpoint differs from evaluated checkpoint'
        load_final_pair(folder,reference)
    except Exception as e:  # Invalid old files request a fresh run; never swallow interrupts.
        return False,'old files not reusable: '+str(e)
    return True,'verified original evaluated weights and matching projector'


def copy_original(source,target):
    target.mkdir(parents=True,exist_ok=True)
    if any(target.iterdir()):raise ValueError('Refusing to import into nonempty directory')
    # Metadata first permits controlled resumption if interrupted; TRAIN_DONE copied last.
    files=[source/'metadata.json',source/'latest.pt',source/'checkpoint_final.pt']
    files += sorted(p for p in source.glob('*.json') if p.name not in ('metadata.json','TRAIN_DONE.json'))
    files += [source/'TRAIN_DONE.json']
    for path in files:
        checked_file(source,path)
        temp=target/(path.name+'.copying')
        shutil.copyfile(path,temp);temp.replace(target/path.name)


def compare_evidence(folder,reference):
    result={}
    for name,old in reference['diagnostics'].items():
        new=json.loads((folder/name).read_text())
        if new['rows']!=old['rows']:raise ValueError('Diagnostic panel changed')
        if len(new['records'])!=len(old['records']):raise ValueError('Diagnostic record count changed')
        diffs=[]
        for a,b in zip(new['records'],old['records']):
            for k in ('flow','auxiliary','normalized_pooled_erank','raw_flat_distance'):
                diffs.append(abs(a[k]-b[k]))
        result[name]=dict(max_abs_difference=max(diffs),exact_records=new['records']==old['records'])
    new=json.loads((folder/'probe.json').read_text())['records']
    old=reference['probe']['records']
    if len(new)!=len(old):raise ValueError('Probe record count changed')
    result['probe.json']=dict(max_abs_difference=max(abs(a[split][k]-b[split][k])
        for a,b in zip(new,old) for split in ('train','heldout') for k in ('cosine','mse')),exact_records=new==old)
    return result


def finalize(folder,reference):
    objective=load_final_pair(folder,reference)
    head=folder/'projector_final.pt'
    if not head.exists():training.save(head,dict(objective=objective,signature=reference['metadata']['signature']))
    else:
        saved=torch.load(head,map_location='cpu',weights_only=False)
        if saved['signature']!=reference['metadata']['signature'] or set(saved['objective'])!=set(objective):
            raise ValueError('Existing projector has wrong provenance')
        for k,v in objective.items():
            if not torch.equal(saved['objective'][k],v):raise ValueError('Existing projector changed')
    exact=sha256(folder/'checkpoint_final.pt')==reference['checkpoint_digest']
    return dict(status='COMPLETE_ALL_WEIGHTS_RETAINED',
        checkpoint_byte_match_to_original=exact,
        generation_evaluation='original evaluated checkpoint bytes match' if exact else 'NOT_REEVALUATED_DO_NOT_ASSIGN_OLD_FID',
        comparison=compare_evidence(folder,reference),
        weights={n:sha256(folder/n) for n in ('checkpoint_final.pt','projector_final.pt','latest.pt')})


def make_archive(target,files):
    tmp=target.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as t:
        for name,path in files.items():t.add(path,arcname=name,recursive=False)
    with tarfile.open(tmp,'r:gz') as t:
        if len(t.getmembers())!=len(files) or set(t.getnames())!=set(files):raise ValueError('Archive member mismatch')
        for name,path in files.items():
            if t.extractfile(name).read()!=path.read_bytes():raise ValueError('Archive content mismatch')
    tmp.replace(target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('precheck','all'),default='all')
    a=p.parse_args()
    os.chdir(ROOT)
    refpath=ROOT/'scripts/places365_official_sit/core_weights_reference.json'
    ref=json.loads(refpath.read_text())
    if set(ref['arms'])!=set(ARMS):raise ValueError('Reference arm mismatch')
    paired=ROOT/'data/places365_geometry_pilot_spc64'
    arrays,meta=load_paired(paired,verify_hashes=True)
    split=training.split_rows(arrays,meta['variants'])
    for arm in ARMS:
        args=SimpleNamespace(arm=arm,steps=1000,accum=32,
            init=ROOT/'pretrained/disploss_checkpoints/sit_b2_disploss.pt',
            teacher_repo=ROOT/'pretrained/dinov2',teacher_weights=ROOT/'pretrained/dinov2_vitb14_pretrain.pth')
        current=training.protocol(args,meta,split)
        if current!=ref['arms'][arm]['metadata']['protocol']:
            raise ValueError('Inputs/code/protocol differ from original pilot: '+arm)
        print('[precheck] exact original protocol:',arm,flush=True)
    del arrays
    run=ROOT/'results'/RUN_KEY
    for parent in (run,run.parent):
        if parent.is_symlink():raise ValueError('Symlink output forbidden')
    run.mkdir(parents=True,exist_ok=True)
    reject_links(run)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        workflow=dict(reference=sha256(refpath),wrapper=sha256(Path(__file__)),cleanup=False)
        wf=run/'WORKFLOW.json'
        if wf.exists():
            if json.loads(wf.read_text())!=workflow:raise ValueError('Restore workflow changed')
        elif any(x.name!='LOCK' for x in run.iterdir()):raise ValueError('Unowned restore directory')
        atomic_json(wf,workflow)
        if a.stage=='precheck':
            for arm in ARMS:print('[old weights]',arm,reuse_status(ROOT/'results/places365_mechanism_pilot_v1/train'/arm,ref['arms'][arm]),flush=True)
            print('[ready] no training or cleanup performed');return
        for arm in ARMS:
            r=ref['arms'][arm];out=run/'train'/arm
            if out.is_symlink() or out.parent.is_symlink():raise ValueError('Symlink training folder forbidden')
            reject_links(out)
            receipt=run/(arm+'_COMPLETE.json')
            if receipt.exists():
                old=json.loads(receipt.read_text())
                for name,h in old['weights'].items():
                    checked_file(out,out/name)
                    if sha256(out/name)!=h:raise ValueError('Retained file missing/changed: '+name)
                validate_training(out,r)
                print('[skip] retained weights verified:',arm,flush=True);continue
            source=ROOT/'results/places365_mechanism_pilot_v1/train'/arm
            if not out.exists() or not any(out.iterdir()):
                reusable,why=reuse_status(source,r);print('[reuse]',arm,reusable,why,flush=True)
                if reusable:copy_original(source,out)
            cmd=[sys.executable,'-u',str(ROOT/'scripts/places365_official_sit/mechanism_pilot.py'),
                '--arm',arm,'--out',str(out),'--steps','1000','--accum','32']
            env=os.environ.copy();env['PYTHONPATH']=str(ROOT)+os.pathsep+env.get('PYTHONPATH','')
            subprocess.run(cmd,cwd=ROOT,env=env,check=True)
            record=finalize(out,r)
            record['folder']=str(out);record['arm']=arm
            atomic_json(receipt,record)
            print('[retained]',arm,record['generation_evaluation'],flush=True)
        files={'WORKFLOW.json':wf,'core_weights_reference.json':refpath,'source/restore_core_weights.py':Path(__file__)}
        for arm in ARMS:
            files[arm+'_COMPLETE.json']=run/(arm+'_COMPLETE.json')
            files.update({str(x.relative_to(run)).replace('\\','/'):x for x in (run/'train'/arm).glob('*.json')})
        target=ROOT/'results'/f'{RUN_KEY}_REPORT.tar.gz'
        make_archive(target,files)
        print('[download]',target,flush=True)
        print('[done] NO CLEANUP. Final, projector and latest checkpoints remain on server.',flush=True)


if __name__=='__main__':main()
