"""Two sequential follow-up arms; retain final model/head, clean only resume/samples."""
from __future__ import annotations
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.places365_official_sit.geometry_pilot import atomic_json, load_paired, sha256, signature
from scripts.places365_official_sit.gradient_pilot import ARMS
from scripts.places365_official_sit import run_places365_geometry_pilot as evaluation


def training_cmd(root, run, arm, smoke=False):
    return [sys.executable, '-u', root/'scripts/places365_official_sit/gradient_pilot.py',
            '--arm', arm, '--out', run/'train'/arm,
            '--steps', 2 if smoke else 1000, '--accum', 1 if smoke else 32]


def contract(a, arm):
    training = a.root/'results'/a.run_key/'train'/arm
    checkpoint = training/'checkpoint_final.pt'
    config = a.root/'scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml'
    ref = a.root/'data/adm/places365_val256_adm_reference.npz'
    graph = a.root/'data/adm/classify_image_graph_def.pb'
    vae = Path(evaluation.yaml.safe_load(config.read_text())['vae']['pretrained'])
    if not vae.is_absolute():
        vae = a.root/vae
    meta = json.loads((training/'metadata.json').read_text())
    value = dict(train_signature=meta['signature'], checkpoint=sha256(checkpoint),
                 samples=a.samples, sample_seed=42, weights='model', sampler='heun', steps=250,
                 cfg=1.5, cfg_channels=3, label_mode='cycle', time='noise_to_data', batch=8,
                 config=sha256(config), reference=sha256(ref), graph=sha256(graph),
                 vae={str(p.relative_to(vae)):sha256(p) for p in sorted(vae.rglob('*')) if p.is_file()},
                 code={str(p.relative_to(a.root)):sha256(p) for p in [Path(__file__),
                     a.root/'scripts/places365_official_sit/run_places365_geometry_pilot.py',
                     a.root/'scripts/disploss_official_sit/sample_official_sit_npz.py',
                     a.root/'scripts/disploss_paper_repro/sample_adm_npz.py',
                     a.root/'scripts/disploss_official_sit/eval_adm_fid_official.py']})
    return training, checkpoint, config, ref, graph, value


def evidence_files(run, arm):
    files = list((run/'train'/arm).glob('*.json'))
    if not (run/'train'/arm/'TRAIN_DONE.json').is_file():
        raise ValueError('Training/probe incomplete')
    if arm != 'head_only':
        done = run/'eval'/arm/'DONE.json'
        item = json.loads(done.read_text())
        metric = Path(item['metrics']).resolve()
        metric.relative_to((run/'eval'/arm).resolve())
        if sha256(metric) != item['metrics_sha256']:
            raise ValueError('Metrics changed')
        files += [done, metric]
        files += list((run/'eval'/arm).rglob('evaluation_protocol.json'))
    return sorted(files)


def check_archive(archive, expected):
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        if len(members) != len(expected) or set(m.name for m in members) != set(expected):
            raise ValueError('Evidence member mismatch')
        for member in members:
            if not member.isfile() or tar.extractfile(member).read() != expected[member.name].read_bytes():
                raise ValueError('Evidence bytes mismatch')


def safe_file(run, path):
    path = Path(path)
    path.resolve().relative_to(run.resolve())
    for part in [path, *path.parents]:
        if part == run.parent:
            break
        if part.is_symlink():
            raise ValueError('Refusing symlink cleanup')
    if not path.is_file():
        raise ValueError('Cleanup requires regular file')
    return path


def finish_arm(root, run, arm):
    verify_retained(run, arm)
    pending = run/(arm+'_CLEANUP_PENDING.json')
    if pending.exists():
        r = json.loads(pending.read_text())
        expected = {name:root/name for name in r['files']}
        archive = run/r['archive']
        if sha256(archive) != r['archive_digest']:
            raise ValueError('Pending archive changed: retaining files')
        for name,path in expected.items():
            if sha256(path) != r['files'][name]:
                raise ValueError('Pending evidence changed: retaining files')
        check_archive(archive, expected)
        targets = []
        for record in r['cleanup']:
            path = root/record['path']
            rel = path.relative_to(run)
            if not ((rel.parts[:2] == ('train',arm) and path.name == 'latest.pt')
                    or (rel.parts[:2] == ('eval',arm) and path.suffix in ('.pt','.npz','.png'))):
                raise ValueError('Receipt contains non-disposable path')
            if path.exists():
                safe_file(run, path)
                stat = path.stat()
                if stat.st_size != record['bytes'] or stat.st_mtime_ns != record['mtime_ns']:
                    raise ValueError('Cleanup candidate changed: retaining files')
                targets.append(path)
        for path in targets:
            path.unlink()
        r['status'] = 'COMPLETE_FINAL_WEIGHTS_RETAINED'
        atomic_json(run/(arm+'_COMPLETE.json'), r)
        return
    files = evidence_files(run, arm)
    expected = {str(p.relative_to(root)).replace('\\','/'):p for p in files}
    archive = run/(arm+'_evidence.tar.gz')
    temp = archive.with_suffix('.tmp')
    with tarfile.open(temp, 'w:gz') as tar:
        for name, path in expected.items():
            tar.add(path, arcname=name, recursive=False)
    check_archive(temp, expected)
    temp.replace(archive)
    targets = [p for p in (run/'train'/arm).glob('*.pt') if p.name == 'latest.pt']
    targets += [p for p in (run/'eval'/arm).rglob('*') if p.is_file() and p.suffix in ('.pt','.npz','.png')]
    targets = [safe_file(run, p) for p in targets]
    # Write recovery receipt BEFORE deleting anything; interruption is safely resumable.
    atomic_json(pending, dict(arm=arm, archive=archive.name,
        files={name:sha256(p) for name,p in expected.items()}, archive_digest=sha256(archive),
        status='CLEANUP_PENDING', cleanup=[dict(path=str(p.relative_to(root)), bytes=p.stat().st_size,
                                             mtime_ns=p.stat().st_mtime_ns) for p in targets]))
    finish_arm(root, run, arm)


def verify_retained(run, arm):
    tr = run/'train'/arm
    hashes = json.loads((tr/'retained_weights.json').read_text())
    if set(hashes) != {'checkpoint_final.pt','projector_final.pt'}:
        raise ValueError('Retained weight manifest mismatch')
    for name,h in hashes.items():
        safe_file(run,tr/name)
        if sha256(tr/name)!=h:
            raise ValueError('Retained weights missing/changed; cleanup stopped')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--run-key', default='places365_gradient_pilot_v1')
    p.add_argument('--stage', choices=('precheck','smoke','all'), default='all')
    a = p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+', a.run_key):
        p.error('Unsafe run key')
    a.root = a.root.resolve()
    if a.root != ROOT:
        p.error('Run from the uploaded project root')
    run = a.root/'results'/(a.run_key+('_smoke' if a.stage == 'smoke' else ''))
    run.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (run/'LOCK').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        paired = a.root/'data/places365_geometry_pilot_spc64'
        load_paired(paired, verify_hashes=True)  # Internal provenance, no manual hash procedure.
        manifest = dict(schema=1, stage='smoke' if a.stage=='smoke' else 'full',
            sources={str(p.relative_to(a.root)):sha256(p) for p in [Path(__file__),
                a.root/'scripts/places365_official_sit/gradient_pilot.py',
                a.root/'scripts/places365_official_sit/run_places365_geometry_pilot.py',
                a.root/'scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml',
                a.root/'scripts/disploss_official_sit/sample_official_sit_npz.py',
                a.root/'scripts/disploss_paper_repro/sample_adm_npz.py',
                a.root/'scripts/disploss_official_sit/eval_adm_fid_official.py']})
        config = a.root/'scripts/places365_official_sit/configs/places365_sitB2_official_eval.yaml'
        vae = Path(evaluation.yaml.safe_load(config.read_text())['vae']['pretrained'])
        if not vae.is_absolute():
            vae = a.root/vae
        manifest['evaluation_inputs'] = {str(p.relative_to(a.root)):sha256(p) for p in [
            a.root/'data/adm/places365_val256_adm_reference.npz',
            a.root/'data/adm/classify_image_graph_def.pb']}
        manifest['vae'] = {str(p.relative_to(vae)):sha256(p) for p in sorted(vae.rglob('*')) if p.is_file()}
        manifest_path = run/'WORKFLOW.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Workflow changed; use a new --run-key')
        atomic_json(manifest_path,manifest)
        evaluation.preflight_evaluation(a.root)
        for arm in ARMS:
            evaluation.call(training_cmd(a.root,run,arm,a.stage=='smoke')+['--precheck'], a.root)
        if a.stage == 'precheck':
            print('[ready] both arms; no training started')
            return
        for arm in ARMS:
            receipt = run/(arm+'_COMPLETE.json')
            if receipt.exists():
                verify_retained(run,arm)
                r = json.loads(receipt.read_text())
                archive = run/r['archive']
                if sha256(archive) != r['archive_digest']:
                    raise ValueError('Completed archive changed')
                expected = {name:a.root/name for name in r['files']}
                for name,path in expected.items():
                    if sha256(path) != r['files'][name]:
                        raise ValueError('Completed evidence changed')
                check_archive(archive, expected)
                print('[skip]', arm, flush=True)
                continue
            if (run/(arm+'_CLEANUP_PENDING.json')).exists():
                finish_arm(a.root, run, arm)
                continue
            evaluation.call(training_cmd(a.root,run,arm,a.stage=='smoke'), a.root)
            if a.stage == 'smoke':
                print('[smoke] real training + diagnostics + probe complete:', arm, flush=True)
                continue
            if arm != 'head_only':
                opts = SimpleNamespace(root=a.root, run_key=run.name, samples=10000, sample_seed=42, eval_weights='model')
                # Reuse the established sampler/evaluator, with this pilot's explicit contract.
                old = evaluation.evaluation_contract
                try:
                    evaluation.evaluation_contract = contract
                    evaluation.evaluate(opts, [arm])
                finally:
                    evaluation.evaluation_contract = old
            finish_arm(a.root, run, arm)
        if a.stage == 'smoke':
            print('[done] smoke only; no FID. Smoke weights retained for inspection.')
            return
        target = a.root/'results'/(a.run_key+'_ALL_RESULTS.tar.gz')
        tmp = target.with_suffix('.tmp')
        expected = {p.name:p for p in run.glob('*_evidence.tar.gz')}
        expected.update({p.name:p for p in run.glob('*_COMPLETE.json')})
        expected['paired_cache_manifest.json'] = paired/'DONE.json'
        expected['WORKFLOW.json'] = run/'WORKFLOW.json'
        for name in ('gradient_pilot.py','run_gradient_pilot.py','slurm_gradient_pilot.sh'):
            expected['source/'+name] = a.root/'scripts/places365_official_sit'/name
        with tarfile.open(tmp,'w:gz') as tar:
            for name,path in expected.items():
                tar.add(path,arcname=name,recursive=False)
        check_archive(tmp, expected)
        tmp.replace(target)
        print('[download]', target, flush=True)


if __name__ == '__main__':
    main()
