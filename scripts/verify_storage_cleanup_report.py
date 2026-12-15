"""Read downloaded post-cleanup inventory against the explicit cleanup plan."""
import collections
import csv
import gzip
import io
import json
from pathlib import Path
import tarfile


def main():
    archive = Path('results/server_storage_audit_2026-10-06_173153_701900.tar.gz')
    report = json.loads(Path('results/report.json').read_text(encoding='utf-8'))
    with gzip.open('storage_plans/2026-10-05/cleanup_plan.json.gz', 'rt', encoding='utf-8') as f:
        plan = json.load(f)
    with tarfile.open(archive, 'r:gz') as t:
        members = {Path(m.name).name: m for m in t.getmembers()}
        summary = json.load(t.extractfile(members['summary.json']))
        with gzip.GzipFile(fileobj=t.extractfile(members['inventory.csv.gz'])) as g:
            inventory = {r['path']: r for r in csv.DictReader(io.TextIOWrapper(g, encoding='utf-8'))}
    remaining = [r['path'] for r in plan['delete'] if r['path'] in inventory]
    missing = [r['path'] for r in plan['preserve'] if r['path'] not in inventory]
    changed_payloads = [r['path'] for r in plan['preserve'] if r['path'] in inventory and r['strict_size']
                        and int(inventory[r['path']]['logical_bytes']) != r['logical_bytes']]
    counters = collections.Counter(r['decision'] for r in inventory.values())
    counts = collections.Counter()
    sizes = collections.Counter()
    for r in inventory.values():
        counts[r['decision']] += 1
        sizes[r['decision']] += int(r['logical_bytes'])
    assert all(counts[k] == v['files'] and sizes[k] == v['logical_bytes'] for k,v in summary['categories'].items())
    assert len(inventory) == summary['files']
    assert sum(int(r['logical_bytes']) for r in inventory.values()) == summary['logical_bytes']
    assert report['status'] == 'CLEANUP_VERIFIED_BACKUP_RETAINED'
    assert report['deleted_count'] == len(plan['delete']) == 800035
    assert report['pixel_matches'] == 800000
    assert report['protected_files'] == len(plan['preserve']) == 336433
    assert report['removed_logical_bytes'] == sum(r['logical_bytes'] for r in plan['delete'])
    assert report['archive']['files'] == len(plan['backup_files'])
    assert report['archive']['bytes'] == sum(r['logical_bytes'] for r in plan['backup_files'])
    assert summary['root'] == plan['server_root']
    assert not remaining and not missing and not changed_payloads and not summary['scan_errors']
    backup = report['backup']
    volumes = report['backup_volume_snapshot']
    assert all(backup+'/'+name in inventory and int(inventory[backup+'/'+name]['logical_bytes']) == fp[0]
               for name,fp in volumes.items())
    report_paths = sorted(p for p in inventory if p.startswith('storage_cleanup_reports/') and p.endswith('/report.json'))
    result = dict(status='DOWNLOADED_REPORTS_VERIFIED', cleanup_report=report['status'],
        deleted_files=report['deleted_count'], removed_GiB=report['removed_logical_bytes']/1024**3,
        protected_files=len(plan['preserve']), missing_protected=missing, changed_payload_sizes=changed_payloads,
        remaining_targets=remaining, final_models=counters['KEEP_FINAL_MODEL'],
        trajectory_checkpoints=counters['KEEP_TRAJECTORY'],
        required_paths=summary['required_paths'], expected_main_finals=summary['expected_main_finals'],
        backup=backup, backup_volumes=len(volumes), backup_GiB=sum(v[0] for v in volumes.values())/1024**3,
        report_paths=report_paths, inventory_GiB=summary['logical_bytes']/1024**3,
        storage_temp_files=[dict(path=p,bytes=int(r['logical_bytes'])) for p,r in inventory.items()
                            if p.startswith(('storage_backup_staging/','storage_backup_all_'))
                            and not p.startswith(backup+'/') and int(r['logical_bytes']) > 1024**2],
        note='Local verification of server reports, not live server access or payload hash verification.')
    out = Path('storage_plans/2026-10-05/post_cleanup_local_verification.json')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
