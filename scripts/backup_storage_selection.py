"""Pack explicit audited paths in small batches; verify locally without extraction.

No hashing, no deletion, no recursive inclusion, no pickle loading. Python 3.8+.
"""
import argparse
import contextlib
import datetime as dt
import gzip
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tarfile
import zipfile


def load_plan(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    seen = set()
    for row in value['files']:
        rel = PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts or '\\' in row['path'] or ':' in row['path']:
            raise ValueError('Unsafe relative path: '+row['path'])
        if row['path'] in seen or row['path'].startswith('__backup__/'):
            raise ValueError('Duplicate/reserved path')
        seen.add(row['path'])
        if row['logical_bytes'] < 0:
            raise ValueError('Invalid size')
    return value


def batches(plan, group, gib):
    selected = []
    for r in plan['files']:
        if r['decision'] in ('KEEP_FINAL_MODEL', 'KEEP_SOURCE_EVIDENCE'):
            category = 'critical'
        elif r['path'].endswith('.pt'):
            category = 'intermediates'
        elif r['path'].endswith('.npz'):
            category = 'samples'
        else:
            raise ValueError('Unrecognized plan entry: '+r['path'])
        if category == group:
            selected.append(r)
    selected.sort(key=lambda r:(r['decision'] == 'KEEP_FINAL_MODEL',r['path']))
    output, current, total = [], [], 0
    for r in selected:
        if current and total + r['logical_bytes'] > gib * 1024**3:
            output.append(current); current=[]; total=0
        current.append(r); total += r['logical_bytes']
    if current:
        output.append(current)
    return output


def stat_source(root, row):
    path = root / row['path']
    # Do not cross any symlink component, even one pointing back into root.
    cur = root
    for part in PurePosixPath(row['path']).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError('Refusing symlink: '+str(cur))
    path.resolve(strict=True).relative_to(root)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != row['logical_bytes']:
        raise ValueError('Missing/non-regular/changed-size source: '+str(path))
    expected = dt.datetime.fromisoformat(row['mtime_utc']).timestamp()
    if abs(info.st_mtime - expected) > 1e-5:
        raise ValueError('Source modified since audit: '+str(path))
    return path, info


def pack(plan, group, part, gib, root):
    root = root.resolve(strict=True)
    if str(root) != plan['server_root']:
        raise ValueError('Root differs from audited server root')
    all_parts = batches(plan, group, gib)
    if not 1 <= part <= len(all_parts):
        raise ValueError('Part out of range')
    rows = all_parts[part-1]
    base = root / 'storage_backup_staging'
    if base.is_symlink():
        raise ValueError('Staging must not be symlink')
    base.mkdir(exist_ok=True)
    name = 'backup_%s_part%03d_%s.tar.gz' % (group, part, dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    archive = base / name
    needed = sum(r['logical_bytes'] for r in rows) + 256*1024**2
    if shutil.disk_usage(base).free < needed:
        raise ValueError('Insufficient filesystem free space for this part (also check personal quota)')
    # Fail before writing a huge archive if any selected source changed.
    sources = [(r,)+stat_source(root,r) for r in rows]
    manifest = dict(schema=1,source_audit=plan['source_audit'],server_root=str(root),
        group=group,part=part,part_count=len(all_parts),max_gib=gib,
        files=[dict(path=r['path'],bytes=r['logical_bytes'],mtime_utc=r['mtime_utc']) for r in rows])
    data = json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8')
    tmp = archive.with_suffix(archive.suffix+'.partial')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
        info = tarfile.TarInfo('__backup__/manifest.json'); info.size=len(data)
        t.addfile(info,io.BytesIO(data))
        for index,(r,path,before) in enumerate(sources,1):
            print('[pack] %d/%d %s' % (index,len(sources),r['path']),flush=True)
            t.add(path,arcname=r['path'],recursive=False)
            after=path.stat()
            if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
                raise RuntimeError('Source changed during packing; .partial retained, not a valid backup')
    tmp.replace(archive)
    print('[download]',archive)
    print('[next] Download this part and verify locally. No experiment file was deleted.')
    return archive


def verify(archive, plan, receipt_dir, zip_member=None):
    """Read complete compressed stream and members; no extraction/double storage."""
    expected = {r['path']:r['logical_bytes'] for r in plan['files']}
    seen, total = set(), 0
    manifest = None
    with contextlib.ExitStack() as stack:
        if zip_member is not None:
            outer = stack.enter_context(zipfile.ZipFile(archive))
            members = [m for m in outer.infolist() if m.filename == zip_member]
            if len(members) != 1 or members[0].is_dir():
                raise ValueError('ZIP member missing/duplicated/non-file')
            inner = stack.enter_context(outer.open(members[0]))
            g = stack.enter_context(gzip.GzipFile(fileobj=inner,mode='rb'))
        else:
            g = stack.enter_context(gzip.open(archive,'rb'))
        with tarfile.open(fileobj=g,mode='r|') as t:
            for member in t:
                if not member.isfile() or member.issym() or member.islnk():
                    raise ValueError('Only regular members allowed')
                f = t.extractfile(member)
                if member.name == '__backup__/manifest.json':
                    if manifest is not None or member.size > 8*1024**2 or seen:
                        raise ValueError('Invalid embedded manifest')
                    manifest=json.loads(f.read().decode('utf-8'))
                    if manifest['source_audit'] != plan['source_audit'] or manifest['server_root'] != plan['server_root']:
                        raise ValueError('Archive belongs to another audit/root')
                    parts=batches(plan,manifest['group'],manifest['max_gib'])
                    part=manifest['part']
                    if not 1 <= part <= len(parts):
                        raise ValueError('Invalid part number')
                    wanted={r['path']:r['logical_bytes'] for r in parts[part-1]}
                    embedded={r['path']:r['bytes'] for r in manifest['files']}
                    if embedded != wanted or len(embedded) != len(manifest['files']):
                        raise ValueError('Manifest differs from planned batch')
                    continue
                if manifest is None or member.name in seen or member.name not in wanted:
                    raise ValueError('Unexpected/duplicate archive member: '+member.name)
                if member.size != wanted[member.name] or member.size != expected[member.name]:
                    raise ValueError('Member size mismatch')
                received=0
                while True:
                    chunk=f.read(8*1024**2)
                    if not chunk:
                        break
                    received+=len(chunk)
                if received != member.size:
                    raise ValueError('Truncated member')
                seen.add(member.name); total+=received
                if len(seen)%100 == 0 or member.size>1024**3:
                    print('[verify]',len(seen),member.name,flush=True)
        # Finish gzip stream to validate decompression/footer; no SHA computed.
        while g.read(8*1024**2):
            pass
    if manifest is None or seen != set(wanted):
        raise ValueError('Incomplete batch')
    receipt_dir.mkdir(parents=True,exist_ok=True)
    member_tag = '.'+Path(zip_member).name if zip_member is not None else ''
    receipt=receipt_dir/(archive.name+member_tag+'.receipt.json')
    receipt.write_text(json.dumps(dict(status='READABLE_PATHS_AND_SIZES_MATCH',
        source_audit=plan['source_audit'],group=manifest['group'],part=manifest['part'],
        archive=str(archive.resolve()),archive_bytes=archive.stat().st_size,
        zip_member=zip_member,
        files=len(seen),payload_bytes=total,verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        limitation='No source hash/byte-for-byte comparison; no model deserialization'),indent=2),encoding='utf-8')
    print('[verified]',receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','pack','verify'])
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--root',type=Path)
    p.add_argument('--group',choices=['critical','intermediates','samples'],default='critical')
    p.add_argument('--part',type=int,default=1)
    p.add_argument('--max-gib',type=float,default=4.)
    p.add_argument('--archive',type=Path)
    p.add_argument('--zip-member',help='Optional exact tar.gz member inside a downloaded ZIP; no extraction')
    p.add_argument('--receipt-dir',type=Path,default=Path('storage_backup_receipts'))
    a=p.parse_args()
    if not 0<a.max_gib<=32:
        p.error('max-gib must be in (0,32]')
    plan=load_plan(a.manifest)
    if a.action=='plan':
        for group in ('critical','intermediates','samples'):
            for i,rows in enumerate(batches(plan,group,a.max_gib),1):
                print('%s part %02d files=%d raw_GiB=%.3f' % (group,i,len(rows),sum(r['logical_bytes'] for r in rows)/1024**3))
    elif a.action=='pack':
        pack(plan,a.group,a.part,a.max_gib,a.root or Path(plan['server_root']))
    else:
        if not a.archive:
            p.error('verify requires --archive')
        verify(a.archive,plan,a.receipt_dir,a.zip_member)


if __name__=='__main__':
    main()
