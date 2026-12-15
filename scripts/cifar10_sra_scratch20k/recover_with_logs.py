"""Resume the existing CIFAR run, adding child logs without changing sealed code.

This is an external logging adapter, not a new training recipe. It delegates
checkpoint validation, optimizer/RNG restoration and milestone skips to the
original driver. No torch import, model load or network request occurs here.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
KEY = 'cifar10_sra_scratch20k_v1'
CONDITIONS = ('baseline', 'sra', 'residual_top64')


def print_stdout_safely(text):
    try:
        print(text, file=sys.stdout, flush=True)
    except (OSError, ValueError, UnicodeError):
        # Preserve the actual failure even if the scheduler console is broken.
        pass


def existing_run(root, key):
    if (not isinstance(key, str) or len(key) > 96
            or not re.fullmatch(re.escape(KEY) + r'(?:_[A-Za-z0-9_-]+)?', key)):
        raise ValueError('Use the existing CIFAR scratch run key or a safe _suffix')
    root = Path(root).resolve()
    result = root / 'results' / key
    result.resolve().relative_to(root / 'results')
    if result.is_symlink() or not (result / 'PROTOCOL.json').is_file():
        raise ValueError('Recovery requires an existing run/PROTOCOL.json; no new experiment is created')
    protocol = json.loads((result / 'PROTOCOL.json').read_bytes())
    if protocol.get('version') != KEY:
        raise ValueError('Existing protocol is not the CIFAR scratch20K workflow')
    return result


def status_before_resume(run, output=None):
    """Read file metadata only; in particular, never deserialize latest.pt."""
    output = output or sys.stdout
    print('[recovery] Existing states are kept; original driver owns validation and resume.', file=output, flush=True)
    usage = shutil.disk_usage(run)
    print('[storage] filesystem free %.3f GiB; NOT your personal remaining quota' %
          (usage.free / 1024**3), file=output, flush=True)
    for condition in CONDITIONS:
        folder = run / condition / 'train'
        for name in ('latest.pt', 'latest.tmp'):
            path = folder / name
            if path.is_file():
                print('[state]', condition, name, path.stat().st_size, 'bytes', file=output, flush=True)
        records = sorted((folder / 'records').glob('step_*.json'))
        print('[last record]', condition, records[-1].name if records else 'none', file=output, flush=True)


def make_log_dir(run):
    parent = run / 'worker_logs'
    parent.resolve().relative_to(run.resolve())
    if parent.is_symlink():
        raise ValueError('Symlink worker_logs is not allowed')
    parent.mkdir(exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target = parent / ('recovery_' + stamp + '_' + str(os.getpid()))
    target.mkdir(exist_ok=False)
    return target


def child_label(command):
    labels = []
    for option in ('--phase', '--condition', '--step'):
        try:
            labels.append(str(command[command.index(option) + 1]))
        except (ValueError, IndexError):
            pass
    value = '_'.join(labels) or 'child'
    return re.sub(r'[^A-Za-z0-9_-]', '_', value)[:100] or 'child'


def write_all(stream, chunk):
    """Handle short writes explicitly, including full-quota file descriptors."""
    pending = memoryview(chunk)
    while pending:
        written = stream.write(pending)
        if written is None or written <= 0:
            raise OSError('Diagnostic log made no write progress')
        pending = pending[written:]


class ChildLogger:
    """Tee the driver's ordinary subprocess calls, retaining exit semantics.

    Existing driver calls use only cwd/env/check. Other subprocess.run API
    modes are delegated untouched, so imported libraries retain their own API.
    The original environment object is passed through, never edited.
    """

    def __init__(self, folder, original_run=None, output=None):
        self.folder = Path(folder)
        self.original_run = original_run or subprocess.run
        self.output = output or sys.stdout
        self.count = 0

    def _emit(self, text):
        try:
            self.output.write(text)
            self.output.flush()
        except (OSError, ValueError, UnicodeError):
            # A broken console must not stop draining the child's output pipe.
            pass

    def __call__(self, command, *positional, **kwargs):
        if (positional or set(kwargs) - {'cwd', 'env', 'check'}
                or not isinstance(command, (list, tuple))):
            return self.original_run(command, *positional, **kwargs)
        check = kwargs.pop('check', False)
        self.count += 1
        path = self.folder / ('%03d_%s.log' % (self.count, child_label(command)))
        self._emit('[worker log] ' + str(path) + '\n')
        # Fail before launching if even the log cannot be opened. Never replace
        # an older log, remove latest.tmp, or silently fall back to a new run.
        # Unbuffered writes ensure a later close cannot mask an already-known
        # child failure with a second buffered-flush/quota exception.
        with path.open('xb', buffering=0) as log:
            write_error = None
            with subprocess.Popen(command, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, **kwargs) as process:
                assert process.stdout is not None
                for chunk in iter(lambda: process.stdout.read1(65536), b''):
                    if write_error is None:
                        try:
                            write_all(log, chunk)
                        except OSError as exc:
                            write_error = exc
                            self._emit('[logging error] ' + repr(exc) + '\n')
                    self._emit(chunk.decode('utf-8', errors='replace'))
                returncode = process.wait()
            self._emit('[worker exit] code=%s log=%s\n' % (returncode, path))
            if check and returncode:
                # Preserve the original process failure even if the disk also
                # refused diagnostic output. The returncode is not rewritten.
                raise subprocess.CalledProcessError(returncode, command)
            if write_error is not None:
                raise write_error
        return subprocess.CompletedProcess(command, returncode)


def invoke_driver(root, run, folder, phase, step):
    driver = Path(root) / 'experiments/cifar10_sra_scratch20k/run.py'
    original_run, original_argv = subprocess.run, sys.argv
    try:
        subprocess.run = ChildLogger(folder, original_run)
        sys.argv = [str(driver), '--phase', phase, '--step', str(step), '--run-key', run.name]
        # Same parent PID as the original driver, preserving its worker guard.
        runpy.run_path(str(driver), run_name='__main__')
    except BaseException as exc:
        if not (isinstance(exc, SystemExit) and exc.code in (None, 0)):
            error = traceback.format_exc()
            print_stdout_safely('[recovery parent exception]\n' + error)
            try:
                (folder / 'parent_failure.log').write_text(error, encoding='utf-8')
            except OSError as log_error:
                print_stdout_safely('[logging error] Could not save parent_failure.log: ' + repr(log_error))
        raise
    finally:
        subprocess.run, sys.argv = original_run, original_argv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('train', 'eval', 'collect'), default='train')
    parser.add_argument('--step', type=int, choices=(5000, 10000, 20000), default=5000)
    parser.add_argument('--run-key', default=KEY)
    args = parser.parse_args(argv)
    try:
        run = existing_run(ROOT, args.run_key)
        status_before_resume(run)
        folder = make_log_dir(run)
        print('[diagnostic directory]', folder, flush=True)
        print('[policy] Same sealed source and training protocol; no cleanup or parameter change.', flush=True)
    except BaseException:
        # A full quota can prevent creating the diagnostic folder itself. In
        # that case there is nowhere safe to write a file, so retain the entire
        # exception on stdout before propagating it to the batch exit status.
        print_stdout_safely('[recovery startup exception]\n' + traceback.format_exc())
        raise
    invoke_driver(ROOT, run, folder, args.phase, args.step)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
