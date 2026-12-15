"""Build explicit cleanup/protection lists from the existing local audit."""
import csv
import gzip
import io
import json
from pathlib import Path
import tarfile


def main():
    archive = Path('results/server_storage_audit_2026-09-28_204356_675472.tar.gz')
    backup = json.loads(Path('storage_plans/2026-09-28/phase1_backup_manifest.json').read_text(encoding='utf-8'))
    deletes, preserves = [], []
    with tarfile.open(archive, 'r:gz') as t:
        member = next(m for m in t if m.name.endswith('/inventory.csv.gz'))
        with gzip.GzipFile(fileobj=t.extractfile(member)) as g:
            for row in csv.DictReader(io.TextIOWrapper(g, encoding='utf-8')):
                if row['kind'] != 'file':
                    raise ValueError('Unexpected non-file audit row')
                item = dict(path=row['path'], logical_bytes=int(row['logical_bytes']), mtime_utc=row['mtime_utc'])
                if row['decision'] == 'CANDIDATE_AFTER_BACKUP':
                    if Path(row['path']).suffix not in ('.pt', '.png'):
                        raise ValueError('Unexpected deletion candidate')
                    item['evidence'] = row['evidence']
                    deletes.append(item)
                else:
                    item['strict_size'] = (row['path'].startswith(('data/', 'pretrained/')) or
                        Path(row['path']).suffix in ('.pt', '.pth', '.ckpt', '.npz', '.npy', '.parquet'))
                    preserves.append(item)
    assert len(deletes) == 800035
    assert sum(r['path'].endswith('.pt') for r in deletes) == 35
    plan = dict(server_root=backup['server_root'], source_audit=archive.name,
                delete=deletes, preserve=preserves, backup_files=backup['files'])
    out = Path('storage_plans/2026-10-05/cleanup_plan.json.gz')
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, 'wt', encoding='utf-8') as f:
        json.dump(plan, f, ensure_ascii=False, separators=(',', ':'))
    print('delete=%d preserve=%d logical_GiB=%.4f plan_bytes=%d' %
          (len(deletes), len(preserves), sum(r['logical_bytes'] for r in deletes)/1024**3, out.stat().st_size))


if __name__ == '__main__':
    main()
