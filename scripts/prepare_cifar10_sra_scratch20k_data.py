"""Local CIFAR download, or strictly offline server prepare/check.

Only the explicit `download` action uses networking, on the author's local PC.
Upload the unchanged resulting archive to PROJECT_ROOT/data/ on the server.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
URL = 'https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz'
MD5 = 'c58f30108f718f92721af3b95e74349a'
# Confirmed by the official host's Content-Range response; MD5 remains the
# authoritative final identity. No more than four concurrent connections.
TOTAL_BYTES = 170498071
PART_BYTES = 4*1024*1024


def digest(path):
    result = hashlib.md5()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            result.update(chunk)
    return result.hexdigest()


def _fetch_part(start,end,folder,total=TOTAL_BYTES):
    folder = Path(folder)
    target = folder/f'part_{start:09d}_{end:09d}'
    length = end-start+1
    if target.exists():
        if target.stat().st_size != length:
            raise ValueError('Completed download part has wrong size; retained: '+str(target))
        return target
    partial = target.with_suffix('.partial')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset>length:
        raise ValueError('Oversized partial download retained: '+str(partial))
    if offset<length:
        requested = start+offset
        request = urllib.request.Request(URL,headers={
            'User-Agent':'CIFAR10-private-research-data-preparation/1.0',
            'Range':f'bytes={requested}-{end}',
            'Accept-Encoding':'identity'})
        with urllib.request.urlopen(request,timeout=60) as response:
            if (response.status != 206
                    or response.headers.get('Content-Range') != f'bytes {requested}-{end}/{total}'):
                raise ValueError('Official host did not return the exact requested byte range')
            content_length = response.headers.get('Content-Length')
            if content_length is not None and int(content_length) != length-offset:
                raise ValueError('Unexpected official byte-range length')
            with partial.open('ab') as target_stream:
                received = offset
                while received<length:
                    chunk = response.read(min(1024*1024,length-received))
                    if not chunk:
                        raise IOError('Interrupted official byte range; partial retained for resume')
                    target_stream.write(chunk)
                    received += len(chunk)
                if response.read(1):
                    raise ValueError('Official byte range exceeded expected length')
    if partial.stat().st_size != length:
        raise ValueError('Incomplete byte range retained: '+str(partial))
    partial.rename(target)
    return target


def _download_ranges(temporary,workers=4,total=TOTAL_BYTES,part_bytes=PART_BYTES):
    if isinstance(workers,bool) or not isinstance(workers,int) or not 1<=workers<=4:
        raise ValueError('Use between1 and4 local download connections')
    temporary = Path(temporary)
    initial = temporary.stat().st_size if temporary.exists() else 0
    if initial>total:
        raise ValueError('Existing partial exceeds official archive length; retained')
    if initial==total:
        return
    folder = temporary.parent/(temporary.name+'.parts')
    folder.mkdir(exist_ok=True)
    ranges = [(start,min(total-1,start+part_bytes-1)) for start in range(initial,total,part_bytes)]
    completed = {}
    size = initial
    print(f'[resume] {initial}/{total} bytes; at most{workers} official range connections',flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_part,start,end,folder,total):(start,end) for start,end in ranges}
        for future in as_completed(futures):
            start,end = futures[future]
            completed[start] = future.result()
            size += end-start+1
            print(f'[download] {size}/{total} bytes available',flush=True)
    if temporary.exists() and temporary.stat().st_size != initial:
        raise ValueError('A second downloader modified the shared partial; all parts retained')
    # Only append after every range is complete. A failed network attempt leaves
    # the original prefix intact, plus reusable explicitly named range files.
    with temporary.open('ab') as target:
        for start,end in ranges:
            with completed[start].open('rb') as source:
                while True:
                    value = source.read(1024*1024)
                    if not value:
                        break
                    target.write(value)
    if temporary.stat().st_size != total:
        raise ValueError('Assembled official archive has unexpected length; retained')


def download(output,workers=4):
    output = Path(output).resolve()
    if output.exists():
        if not output.is_file() or digest(output) != MD5:
            raise ValueError('Existing output is not the official CIFAR archive; retained without overwrite: '+str(output))
        print('[ready] existing official CIFAR-10 archive '+str(output),flush=True)
        return output
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary = output.with_suffix(output.suffix+'.download')
    print('[download] '+URL,flush=True)
    _download_ranges(temporary,workers=workers)
    if digest(temporary) != MD5:
        raise ValueError('Downloaded bytes are not the official archive; retained for inspection: '+str(temporary))
    temporary.rename(output)
    print('[ready] '+str(output)+' '+str(output.stat().st_size)+' bytes',flush=True)
    print('[upload] /path/to/mcr2diff_project/data/cifar-10-python.tar.gz',flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest='action',required=True)
    fetch = action.add_parser('download',help='LOCAL PC only: download official data for offline upload')
    fetch.add_argument('--output',type=Path,default=ROOT/'data/cifar-10-python.tar.gz')
    fetch.add_argument('--workers',type=int,default=4,choices=(1,2,3,4))
    for name in ('prepare','check'):
        item = action.add_parser(name,help='offline server action; never downloads')
        item.add_argument('--root',type=Path,default=ROOT)
        if name=='prepare':
            item.add_argument('--source',type=Path)
    args = parser.parse_args()
    if args.action=='download':
        download(args.output,args.workers)
        return 0
    from experiments.cifar10_sra_scratch20k import data
    if args.action=='prepare':
        receipt = data.prepare(args.root,args.source)
    else:
        receipt = data.inspect(args.root)[2]
    print(json.dumps(receipt,ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
