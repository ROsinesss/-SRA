"""Locally summarize an audit archive; no server access or deletion."""
import argparse
import collections
import csv
import gzip
import io
import json
from pathlib import Path
import tarfile


def analyze(archive, output):
    counts = collections.Counter()
    sizes = collections.Counter()
    groups = collections.defaultdict(lambda: [0, 0])
    selected = []
    sources = []
    models = []
    npzs = []
    missing_mentions = []
    unknown = collections.Counter()
    with tarfile.open(archive, 'r:gz') as t:
        members = t.getmembers()
        by_name = {Path(m.name).name: m for m in members}
        summary = json.load(t.extractfile(by_name['summary.json']))
        sample_groups = json.load(t.extractfile(by_name['sample_groups.json']))
        missing = [k for k, v in summary['expected_main_finals'].items() if not v]
        seen = set()
        with gzip.GzipFile(fileobj=t.extractfile(by_name['inventory.csv.gz'])) as g:
            for row in csv.DictReader(io.TextIOWrapper(g, encoding='utf-8')):
                p = row['path']
                n = int(row['logical_bytes'])
                row['logical_bytes'] = n
                suffix = Path(p).suffix.lower()
                counts[row['decision']] += 1
                sizes[row['decision']] += n
                parts = Path(p).parts
                category = (row['decision'], suffix)
                groups[category][0] += 1; groups[category][1] += n
                if any(k in p for k in missing):
                    if suffix != '.png':
                        missing_mentions.append(dict(path=p, bytes=n, decision=row['decision']))
                if suffix in ('.pt', '.pth', '.ckpt'):
                    models.append(row)
                if suffix == '.npz':
                    npzs.append(row)
                if row['decision'] == 'REVIEW_UNKNOWN':
                    unknown[(parts[0], parts[1] if len(parts)>1 else '', suffix)] += n
                # First phase: preserve existing final models + selected repeated-run
                # intermediates + sample containers corresponding to PNG candidates.
                if row['kind'] == 'file' and (row['decision'] == 'KEEP_FINAL_MODEL' or
                        (row['decision'] == 'CANDIDATE_AFTER_BACKUP' and suffix == '.pt')):
                    selected.append(row)
                if row['kind'] == 'file' and row['decision'] == 'KEEP_SOURCE_EVIDENCE':
                    sources.append(row)
                elif row['kind'] == 'file' and (
                        (row['decision']=='REVIEW_ARCHIVE' and n<128*1024**2) or
                        (suffix=='.png' and len(parts)>1 and parts[0]=='results' and
                         any(x in parts[1] for x in ('geometry','evidence','block2')))):
                    promoted = dict(row)
                    promoted['audit_decision'] = row['decision']
                    promoted['decision'] = 'KEEP_SOURCE_EVIDENCE'
                    promoted['reason'] = 'Preserve small evidence archives and diagnostic figures in critical backup'
                    sources.append(promoted)
        paired_npzs = {v['npz'] for v in sample_groups.values() if v['paired_metadata_ok'] and v['png_files']}
        selected += [r for r in npzs if r['path'] in paired_npzs]
        manifest = {r['path']:r for r in sources+selected}
        mismatches = []
        for decision, val in summary['categories'].items():
            if counts[decision] != val['files'] or sizes[decision] != val['logical_bytes']:
                mismatches.append(dict(decision=decision, summary=val,
                    inventory=dict(files=counts[decision],logical_bytes=sizes[decision])))
        # Independently compare checkpoint table with inventory, by path + size.
        check_rows = list(csv.DictReader(io.TextIOWrapper(t.extractfile(by_name['checkpoints.csv']),encoding='utf-8')))
        checkpoint_mismatches = []
        indexed = {r['path']:r for r in models}
        for r in check_rows:
            if r['path'] not in indexed or int(r['logical_bytes']) != indexed[r['path']]['logical_bytes']:
                checkpoint_mismatches.append(r['path'])
    result = dict(source=str(archive), root=summary['root'], summary_mismatches=mismatches,
        checkpoint_mismatches=checkpoint_mismatches,
        groups=[dict(decision=k[0],extension=k[1],files=v[0],bytes=v[1],gib=v[1]/1024**3)
                for k,v in sorted(groups.items(),key=lambda x:-x[1][1])],
        proposed_backup_files=len(manifest),proposed_backup_bytes=sum(r['logical_bytes'] for r in manifest.values()),
        source_evidence_files=len(sources),source_evidence_bytes=sum(r['logical_bytes'] for r in sources),
        missing_main=missing,missing_mentions=missing_mentions,
        model_inventory=models,npz_inventory=npzs,
        unknown_groups=[dict(top=k[0],sub=k[1],extension=k[2],bytes=v) for k,v in unknown.most_common(20)])
    output.mkdir(parents=True,exist_ok=True)
    (output/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'phase1_backup_manifest.json').write_text(json.dumps(dict(
        schema=1,server_root=summary['root'],status='PROPOSED_BACKUP_ONLY_NOT_DELETE_LIST',
        source_audit=Path(archive).name,files=list(manifest.values())),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('missing_mentions','model_inventory','npz_inventory')},ensure_ascii=False,indent=2))
    print('missing_mentions',len(missing_mentions),'models',len(models),'npz',len(npzs))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    analyze(a.archive,a.output)
