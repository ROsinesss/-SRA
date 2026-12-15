"""Last-hidden teacher attenuation versus random attenuation at matched output RMS."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from scripts.places365_official_sit import final_hidden_content_audit as previous
from scripts.places365_official_sit.geometry_pilot import atomic_json,signature,sha256,DinoTeacher
from scripts.places365_official_sit.restore_core_weights import reject_links,make_archive

RUN='places365_output_matched_content_v1'
MATCH=dict(rtol=1e-3,atol=1e-7,min_rms=1e-6,iterations=24,
           grid=[0.,.015625,.03125,.0625,.125,.25,.5,1.],max_hidden_relative=.05)


def rms(delta): return delta.double().flatten(1).square().mean(1).sqrt()


@torch.no_grad()
def match_rms(response,target,max_scale,rtol=1e-3,atol=1e-7,min_rms=1e-6,
              iterations=24,grid=(0.,.015625,.03125,.0625,.125,.25,.5,1.)):
    """First sampled crossing, then bracket bisection; never receives truth/error.

    Continuity, not global monotonicity, suffices for a sign bracket. If the grid
    misses an interior crossing, return unmatched, never claim no root exists.
    """
    if not torch.isfinite(target).all() or (target<0).any(): raise ValueError('Invalid target RMS')
    if not torch.isfinite(max_scale).all() or (max_scale<0).any(): raise ValueError('Invalid scale cap')
    lo=torch.zeros_like(max_scale); hi=max_scale.clone(); found=torch.zeros_like(target,dtype=torch.bool)
    lower=torch.zeros_like(max_scale)
    def measure(scale):
        value=response(scale)
        if value.shape!=target.shape or not torch.isfinite(value).all() or (value<0).any():
            raise ValueError('Invalid response')
        return value
    zero=measure(lo)
    if (zero>atol).any(): raise ValueError('Nonzero sham RMS')
    usable=target>=min_rms
    for fraction in grid[1:]:
        current=max_scale*fraction; value=measure(current)
        crossed=(~found)&usable&(value>=target)
        lo=torch.where(crossed,lower,lo); hi=torch.where(crossed,current,hi); found|=crossed
        lower=current
        if (found|~usable).all(): break
    scale=(lo+hi)/2
    for _ in range(iterations):
        scale=(lo+hi)/2; value=measure(scale)
        below=value<target
        lo=torch.where(found&below,scale,lo); hi=torch.where(found&~below,scale,hi)
    # A failed bracket uses cap for diagnosis only, not as a valid comparison.
    scale=torch.where(found,scale,torch.where(usable,max_scale,torch.zeros_like(max_scale)))
    achieved=measure(scale); error=(achieved-target).abs()
    success=found&usable&(error<=atol+rtol*target)
    reason=torch.where(~usable,torch.ones_like(scale,dtype=torch.long),
        torch.where(~found,torch.full_like(scale,2,dtype=torch.long),
        torch.where(~success,torch.full_like(scale,3,dtype=torch.long),torch.zeros_like(scale,dtype=torch.long))))
    return dict(scale=scale,achieved_rms=achieved,target_rms=target,success=success,
                relative_rms_error=error/target.clamp_min(min_rms),reason=reason,bracket_found=found)


def append_values(target,values):
    for key,value in values.items(): target.setdefault(key,[]).extend(value.detach().cpu().tolist())


def summary(result,doses=previous.DOSES,seeds=previous.RANDOM_SEEDS):
    out={}
    for component in previous.COMPONENTS:
        for dose in doses:
            key=f'{component}_a{dose}'; target=result['interventions'][key+'_target']
            randoms=[result['interventions'][key+'_'+str(seed)] for seed in seeds]
            mask=np.asarray(target['valid'],dtype=bool)
            for r in randoms: mask &= np.asarray(r['success'],dtype=bool)
            row=dict(n_total=len(mask),n_matched=int(mask.sum()),coverage=float(mask.mean()),
                n_target_valid=int(np.sum(target['valid'])),
                matched_rows=np.asarray(result['rows'])[mask].tolist(),
                status='MATCHED' if mask.mean()>=.95 else 'LOW_COVERAGE_DO_NOT_GENERALIZE',
                failure_counts={str(seed):{str(code):int(np.sum(np.asarray(r['reason'])==code)) for code in range(4)} for seed,r in zip(seeds,randoms)})
            if not mask.any():
                row['comparison']=None; out[key]=row; continue
            rand=lambda field:np.mean([r[field] for r in randoms],axis=0)[mask]
            selected=lambda field:np.asarray(target[field])[mask]
            comparisons={}
            for field in ('flow_delta','error_cross_term','velocity_change_mse'):
                comparisons[field]=previous.audit.mean_ci(selected(field)-rand(field))
            # Removing the small residual energy mismatch must recover the cross-term difference.
            corrected=selected('flow_delta')-rand('flow_delta')-(selected('velocity_change_mse')-rand('velocity_change_mse'))
            if not np.allclose(corrected,selected('error_cross_term')-rand('error_cross_term'),rtol=1e-6,atol=1e-9):
                raise ValueError('Energy-corrected identity failed')
            comparisons['energy_corrected_flow_delta']=previous.audit.mean_ci(corrected)
            for name in previous.COMPONENTS:
                baseline=np.asarray(result['readout'][name]['fit'])[mask]
                comparisons['readout_'+name]=previous.audit.mean_ci(selected('readout_'+name)-rand('readout_'+name))
                comparisons['target_readout_delta_'+name]=previous.audit.mean_ci(selected('readout_'+name)-baseline)
                comparisons['random_readout_delta_'+name]=previous.audit.mean_ci(rand('readout_'+name)-baseline)
            row.update(comparison=comparisons,
                target_flow_delta=previous.audit.mean_ci(selected('flow_delta')),
                random_flow_delta=previous.audit.mean_ci(rand('flow_delta')),
                target_hidden_relative=previous.audit.mean_ci(selected('relative_hidden_norm')),
                random_hidden_relative=previous.audit.mean_ci(rand('relative_hidden_norm')),
                max_relative_rms_error=float(max(np.asarray(r['relative_rms_error'])[mask].max() for r in randoms)))
            out[key]=row
    return out


@torch.no_grad()
def evaluate(model,arrays,rows,targets,probes,templates,tau,condition,device,
             doses=previous.DOSES,seeds=previous.RANDOM_SEEDS,settings=MATCH):
    result=dict(rows=rows.tolist(),baseline_flow_mse=[],readout={},interventions={},sham_max_abs=0.)
    for name in previous.COMPONENTS: result['readout'][name]={k:[] for k in ('fit','nullfit','class_mean')}
    for start in range(0,len(rows),8):
        ids=rows[start:start+8]; x,y,_=previous.serial.base.batch(arrays,ids,device); yc=y.cpu()
        noise=previous.obs.noise_for(x,ids); yy=y if condition=='conditional' else torch.full_like(y,365)
        pred,hs,c,z=previous.capture(model,(1-tau)*noise+tau*x,torch.full((len(x),),tau,device=device),yy)
        h=hs[11]; template=templates[yc].to(device); residual=h-template
        sham,_=previous.head_forward(model,h,c,x)
        result['sham_max_abs']=max(result['sham_max_abs'],float((sham-pred).abs().max()))
        if result['sham_max_abs']>1e-6: raise ValueError('Head replay/sham changed output')
        truth=x-noise; batch_targets={k:v[start:start+len(x)] for k,v in targets.items()}
        result['baseline_flow_mse'].extend((pred-truth).square().mean((1,2,3)).cpu().tolist())
        for name in previous.COMPONENTS:
            append_values(result['readout'][name],previous.probe_errors(h,probes[11][name],yc,batch_targets[name]))
        hn=h.flatten(1).norm(dim=1).clamp_min(1e-12)
        for name in previous.COMPONENTS:
            q=probes[11][name]['q'].to(device)
            for dose in doses:
                changed_h,stats=previous.fn.perturb(h,template,q,q,dose,False)
                teacher_pred,_=previous.head_forward(model,changed_h,c,x)
                target_rms=rms(teacher_pred.double()-pred.double())
                record=previous.error_decomposition(pred,teacher_pred,truth)
                record.update(stats,target_rms=target_rms,
                    valid=(stats['relative_hidden_norm']<=settings['max_hidden_relative'])&(target_rms>=settings['min_rms']))
                for other in previous.COMPONENTS:
                    record['readout_'+other]=previous.probe_errors(changed_h,probes[11][other],yc,batch_targets[other])['fit']
                append_values(result['interventions'].setdefault(f'{name}_a{dose}_target',{}),record)
                for seed in seeds:
                    random_q=previous.fn.random_basis(q.shape[0],q.shape[1],seed).to(device)
                    direction=(residual@random_q)@random_q.T
                    dn=direction.flatten(1).norm(dim=1)
                    cap=(settings['max_hidden_relative']*hn/dn.clamp_min(1e-12)).clamp(max=1.)
                    def response(scale):
                        p,_=previous.head_forward(model,h-scale[:,None,None]*direction,c,x)
                        return rms(p.double()-pred.double())
                    matched=match_rms(response,target_rms,cap,**{k:settings[k] for k in ('rtol','atol','min_rms','iterations','grid')})
                    random_h=h-matched['scale'][:,None,None]*direction
                    random_pred,_=previous.head_forward(model,random_h,c,x)
                    actual=rms(random_pred.double()-pred.double())
                    if not torch.allclose(actual,matched['achieved_rms'],rtol=1e-6,atol=1e-9): raise ValueError('Calibration replay changed')
                    value=previous.error_decomposition(pred,random_pred,truth)
                    value.update(matched,scale_cap=cap,relative_hidden_norm=(random_h-h).flatten(1).norm(dim=1)/hn)
                    if (value['relative_hidden_norm']>settings['max_hidden_relative']+1e-6).any(): raise ValueError('Hidden cap exceeded')
                    for other in previous.COMPONENTS:
                        value['readout_'+other]=previous.probe_errors(random_h,probes[11][other],yc,batch_targets[other])['fit']
                    append_values(result['interventions'].setdefault(f'{name}_a{dose}_{seed}',{}),value)
    result['basis']={name:probes[11][name]['q'].tolist() for name in previous.COMPONENTS}
    result['summary']=summary(result,doses,seeds)
    json.dumps(result,allow_nan=False)
    return result


def prepare(smoke=False):
    path=ROOT/'results'/previous.RUN/'PROTOCOL.json'
    old=json.loads(path.read_text())
    if signature(old['protocol'])!=old['signature'] or old['protocol']['smoke']: raise ValueError('Need formal last-hidden run')
    for name,h in old['protocol']['sources'].items():
        if sha256(ROOT/name)!=h: raise ValueError('Previous source changed: '+name)
    arrays,panel,repo,weights,checkpoints,parent=previous.prepare(smoke)
    if not smoke and signature(parent)!=old['signature']: raise ValueError('Inputs differ from previous final-hidden run')
    cfg=dict(parent=parent,previous_signature=old['signature'],matching=MATCH,smoke=smoke,
        source=sha256(Path(__file__)),scope='output-RMS-matched frozen last-hidden interventions, not sampling/FID',
        primary='paired loss difference on target-valid and all-random-success common subset; report energy-corrected difference',
        failure_codes={'0':'matched','1':'target_too_small','2':'no_grid_bracket_within_cap','3':'precision_tolerance_failed'})
    return arrays,panel,repo,weights,checkpoints,cfg


def collect(run,cfg,sig):
    summaries={}; parent=cfg['parent']
    for arm in parent['arms']:
        for tau in parent['times']:
            for condition in parent['conditions']:
                key=f'{arm}_t{tau:.1f}_{condition}'; path=run/'cells'/(key+'.json')
                if not previous.obs.completed(path,sig): raise ValueError('Missing/changed cell: '+key)
                cell=json.loads(path.read_text()); summaries[key]=cell['summary']
    atomic_json(run/'SUMMARY.json',dict(signature=sig,cells=summaries,
        note='Check coverage first. Matching does not use truth/error. Image bootstrap conditional on checkpoints; not training uncertainty.'))
    files={str(p.relative_to(run)).replace('\\','/'):p for p in run.rglob('*.json')}
    for name in parent['sources']: files['source/'+name]=ROOT/name
    files['source/'+str(Path(__file__).relative_to(ROOT)).replace('\\','/')]=Path(__file__)
    target=run.parent/(run.name+'_RESULTS.tar.gz'); make_archive(target,files); print('[download]',target,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','precheck','smoke','collect'),default='all'); a=parser.parse_args()
    arrays,panel,repo,weights,checkpoints,cfg=prepare(a.stage=='smoke'); sig=signature(cfg); parent=cfg['parent']
    if a.stage=='precheck': print('[ready] five frozen models; actual output RMS calibration'); return
    run=ROOT/'results'/(RUN+('_smoke' if cfg['smoke'] else '')); reject_links(run); run.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=run/'PROTOCOL.json'
        if path.exists():
            old=json.loads(path.read_text())
            if old['signature']!=sig or signature(old['protocol'])!=sig: raise ValueError('Changed input/code')
        elif any(p.name!='LOCK' for p in run.iterdir()): raise ValueError('Unowned run')
        atomic_json(path,dict(signature=sig,protocol=cfg))
        if a.stage=='collect': collect(run,cfg,sig); return
        if not torch.cuda.is_available(): raise RuntimeError('Submit to GPU node')
        device=torch.device('cuda'); torch.manual_seed(0); np.random.seed(0)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        atomic_json(run/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
            numpy=np.__version__,gpu=torch.cuda.get_device_name(0),tf32=False))
        teacher=DinoTeacher(repo,weights,device); td=previous.collect_teacher(teacher,arrays,panel,device)
        del teacher; torch.cuda.empty_cache(); (run/'cells').mkdir(exist_ok=True)
        for arm in parent['arms']:
            model=previous.serial.build_model(device); ck=torch.load(checkpoints[arm],map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model'],strict=True); del ck; model.eval().requires_grad_(False)
            for tau in parent['times']:
                for condition in parent['conditions']:
                    path=run/'cells'/f'{arm}_t{tau:.1f}_{condition}.json'
                    if previous.obs.completed(path,sig): continue
                    print('[fit and match]',arm,tau,condition,flush=True)
                    probes,templates=previous.fit_panel(model,arrays,panel['fit'],td['fit'],tau,condition,device,parent['classes'],parent['rank'])
                    value=evaluate(model,arrays,panel['test'],td['test'],probes,templates,tau,condition,device)
                    atomic_json(path,dict(signature=sig,arm=arm,t=tau,condition=condition,**value))
                    atomic_json(path.with_suffix('.DONE.json'),dict(signature=sig,digest=sha256(path)))
                    print('[coverage]',{k:r['coverage'] for k,r in value['summary'].items()},flush=True)
                    del probes,templates,value
            del model; torch.cuda.empty_cache()
        collect(run,cfg,sig)


if __name__=='__main__': main()
