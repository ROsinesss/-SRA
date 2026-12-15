#!/bin/bash
#SBATCH --job-name=mcr2_backup_all
#SBATCH -p dgx
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
#SBATCH -N 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=24:00:00

# One job, one gzip stream, split into volumes < 1,000,000,000 bytes.
# No deletions. GNU tar/split and Python >=3.8; no conda/GPU needed.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
cd "${PROJECT_ROOT}"
PROJECT_ROOT="$(pwd -P)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export BACKUP_SOURCE_ROOT="${PROJECT_ROOT}"
export BACKUP_PLAN="${PROJECT_ROOT}/storage_plans/2026-09-28/phase1_backup_manifest.json"
export BACKUP_OUTPUT="${PROJECT_ROOT}/storage_backup_all_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-manual}"
mkdir "${BACKUP_OUTPUT}"
echo "[output] ${BACKUP_OUTPUT}"
echo '[notice] Split size limits individual downloads, NOT total quota usage.'

python -u - <<'PY'
import json
import os
from pathlib import Path
import shutil
from scripts.backup_storage_selection import load_plan, stat_source

root = Path(os.environ['BACKUP_SOURCE_ROOT'])
out = Path(os.environ['BACKUP_OUTPUT'])
plan = load_plan(Path(os.environ['BACKUP_PLAN']))
if str(root) != plan['server_root']:
    raise ValueError('Project root differs from the audited root')
total = sum(r['logical_bytes'] for r in plan['files'])
print('[precheck] %d files, %.2f GiB uncompressed' % (len(plan['files']), total/1024**3))
print('[precheck] filesystem free %.2f GiB (NOT personal quota)' % (shutil.disk_usage(out).free/1024**3))
if shutil.disk_usage(out).free < total + 1024**3:
    raise RuntimeError('Insufficient filesystem headroom; personal quota must also allow all volumes')
# Check every selected source before starting the large stream. No hashing.
for row in plan['files']:
    stat_source(root, row)
with (out/'filelist.nul').open('wb') as f:
    for row in plan['files']:
        f.write(row['path'].encode('utf-8') + b'\0')
(out/'backup_manifest.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
print('[precheck] source paths, sizes and modification times match audit', flush=True)
PY

# Compress directly to split: no unsplit multi-hundred-GB temporary archive.
# 950 MiB = 996,147,200 bytes, strictly below 1 GB in decimal units.
# --null already disables filename-list option parsing in GNU tar 1.26.
# Do not use the newer --verbatim-files-from option on this cluster.
tar --create --gzip --file=- --directory="${PROJECT_ROOT}" \
  --null --files-from="${BACKUP_OUTPUT}/filelist.nul" \
  | split --bytes=996147200 --numeric-suffixes=0 --suffix-length=4 --verbose \
      - "${BACKUP_OUTPUT}/project_backup.tar.gz.part-"

python -u - <<'PY'
import datetime
import json
import os
from pathlib import Path

out = Path(os.environ['BACKUP_OUTPUT'])
parts = sorted(out.glob('project_backup.tar.gz.part-*'))
if not parts:
    raise RuntimeError('No backup volumes produced')
limit = 996147200
for i, part in enumerate(parts):
    if part.name != 'project_backup.tar.gz.part-%04d' % i:
        raise RuntimeError('Non-contiguous backup volumes')
    if not 0 < part.stat().st_size <= limit:
        raise RuntimeError('Invalid volume size')
    if i < len(parts)-1 and part.stat().st_size != limit:
        raise RuntimeError('An interior volume is incomplete')
status = dict(status='SERVER_PACK_COMPLETE_LOCAL_VERIFICATION_PENDING',
    finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    max_volume_bytes=limit, volume_count=len(parts),
    volumes=[dict(name=p.name, bytes=p.stat().st_size) for p in parts],
    note='One split tar.gz archive; every volume is required. No source hashes computed.')
(out/'BACKUP_COMPLETE.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
print('[done] volumes=%d total_compressed=%.2f GiB' % (len(parts),sum(p.stat().st_size for p in parts)/1024**3))
print('[download] All project_backup.tar.gz.part-* files, backup_manifest.json and BACKUP_COMPLETE.json from:')
print(out)
PY
