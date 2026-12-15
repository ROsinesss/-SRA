"""Real subprocess smoke for external logging; no training, data or GPU needed."""
import importlib.util
import errno
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('cifar_recovery_logger',
    ROOT / 'scripts/cifar10_sra_scratch20k/recover_with_logs.py')
logger = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(logger)


class RecoveryLoggingTests(unittest.TestCase):
    def setUp(self):
        (ROOT / 'tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(prefix='cifar_recovery_logging_', dir=ROOT / 'tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = io.StringIO()
        self.capture = logger.ChildLogger(self.root, output=self.output)

    def test_success_tees_both_streams_and_preserves_environment(self):
        env = dict(os.environ, CIFAR_LOG_FIXTURE='unaltered')
        before = dict(env)
        code = "import os,sys; print(os.environ['CIFAR_LOG_FIXTURE']); print('stderr-message',file=sys.stderr)"
        result = self.capture([sys.executable, '-c', code], cwd=self.root, env=env, check=True)
        self.assertEqual(result.returncode, 0)
        self.assertIsNone(result.stdout)
        self.assertEqual(env, before)
        log = next(self.root.glob('*.log')).read_text()
        self.assertIn('unaltered', log)
        self.assertIn('stderr-message', log)
        self.assertIn(log, self.output.getvalue().replace('\r\n', '\n'))

    def test_short_log_writes_are_completed_and_zero_progress_is_an_error(self):
        class ShortWriter:
            def __init__(self):
                self.value = bytearray()
            def write(self, chunk):
                selected = bytes(chunk[:2])
                self.value.extend(selected)
                return len(selected)
        writer = ShortWriter()
        logger.write_all(writer, b'complete diagnostic bytes')
        self.assertEqual(bytes(writer.value), b'complete diagnostic bytes')
        with patch.object(writer, 'write', return_value=0):
            with self.assertRaisesRegex(OSError, 'no write progress'):
                logger.write_all(writer, b'blocked')

    def test_actual_child_traceback_and_returncode_survive(self):
        command = [sys.executable, '-c', "raise RuntimeError('fixture true child cause')"]
        with self.assertRaises(subprocess.CalledProcessError) as found:
            self.capture(command, check=True)
        self.assertEqual(found.exception.returncode, 1)
        self.assertEqual(found.exception.cmd, command)
        log = next(self.root.glob('*.log')).read_text()
        self.assertIn('Traceback (most recent call last)', log)
        self.assertIn('RuntimeError: fixture true child cause', log)
        self.assertIn('fixture true child cause', self.output.getvalue())

    def test_check_false_keeps_nonzero_completed_process(self):
        result = self.capture([sys.executable, '-c', 'raise SystemExit(7)'], check=False)
        self.assertEqual(result.returncode, 7)

    def test_full_log_disk_does_not_mask_child_failure(self):
        error = OSError(errno.ENOSPC, 'fixture full diagnostic disk')
        with patch.object(logger, 'write_all', side_effect=error):
            with self.assertRaises(subprocess.CalledProcessError) as found:
                self.capture([sys.executable, '-c', "print('cause'); raise SystemExit(1)"], check=True)
        self.assertEqual(found.exception.returncode, 1)
        self.assertIn('fixture full diagnostic disk', self.output.getvalue())
        self.assertIn('cause', self.output.getvalue())

    def test_full_log_disk_is_not_silently_ignored_after_child_success(self):
        error = OSError(errno.ENOSPC, 'fixture full diagnostic disk')
        with patch.object(logger, 'write_all', side_effect=error):
            with self.assertRaises(OSError) as found:
                self.capture([sys.executable, '-c', "print('success')"], check=True)
        self.assertIs(found.exception, error)

    def test_unsupported_subprocess_modes_delegate_unchanged(self):
        command = [sys.executable, '-c', "print('capture remains functional')"]
        result = self.capture(command, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), 'capture remains functional')
        self.assertEqual(list(self.root.glob('*.log')), [])

    def test_labels_cannot_escape_log_folder_and_logs_do_not_overwrite(self):
        name = logger.child_label(['python', '--condition', '../../bad\\name', '--phase', 'train-worker'])
        self.assertNotIn('/', name)
        self.assertNotIn('\\', name)
        for _ in range(2):
            self.capture([sys.executable, '-c', "print('two separate attempts')"], check=True)
        self.assertEqual(len(list(self.root.glob('*.log'))), 2)

    def existing_fixture(self):
        run = self.root / 'results' / logger.KEY
        run.mkdir(parents=True)
        (run / 'PROTOCOL.json').write_text(json.dumps({'version': logger.KEY}))
        return run

    def test_existing_run_guard_creates_no_new_experiment(self):
        for key in ('../bad', logger.KEY + '/bad', logger.KEY + '_', 'other_experiment'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                logger.existing_run(self.root, key)
        with self.assertRaises(ValueError):
            logger.existing_run(self.root, logger.KEY)
        self.assertFalse((self.root / 'results').exists())
        run = self.existing_fixture()
        self.assertEqual(logger.existing_run(self.root, logger.KEY), run)

    def test_status_only_reads_state_metadata_and_retains_all_files(self):
        run = self.existing_fixture()
        train = run / 'sra/train'
        (train / 'records').mkdir(parents=True)
        for name, value in [('latest.pt', b'not a pickle'), ('latest.tmp', b'partial')]:
            (train / name).write_bytes(value)
        (train / 'records/step_0000200.json').write_bytes(b'not parsed')
        before = {p.relative_to(run): p.read_bytes() for p in run.rglob('*') if p.is_file()}
        logger.status_before_resume(run, self.output)
        self.assertIn('NOT your personal remaining quota', self.output.getvalue())
        self.assertIn('step_0000200.json', self.output.getvalue())
        self.assertEqual(before, {p.relative_to(run): p.read_bytes() for p in run.rglob('*') if p.is_file()})
        self.assertNotEqual(logger.make_log_dir(run), logger.make_log_dir(run))

    def test_driver_uses_same_process_guard_and_restores_global_functions(self):
        run = self.existing_fixture()
        folder = logger.make_log_dir(run)
        original_run, original_argv = subprocess.run, sys.argv
        observed = {}
        def driver(path, run_name):
            observed.update(path=path, name=run_name, argv=list(sys.argv), pid=os.getpid(),
                            patched=isinstance(subprocess.run, logger.ChildLogger))
            raise SystemExit(0)
        with patch.object(logger.runpy, 'run_path', side_effect=driver):
            with self.assertRaises(SystemExit) as found:
                logger.invoke_driver(self.root, run, folder, 'train', 5000)
        self.assertEqual(found.exception.code, 0)
        self.assertEqual(observed['pid'], os.getpid())
        self.assertTrue(observed['patched'])
        self.assertEqual(observed['name'], '__main__')
        self.assertEqual(observed['argv'][-6:], ['--phase', 'train', '--step', '5000', '--run-key', run.name])
        self.assertIs(subprocess.run, original_run)
        self.assertIs(sys.argv, original_argv)
        self.assertFalse((folder / 'parent_failure.log').exists())

    def test_parent_failure_is_written_and_original_exception_rethrown(self):
        run = self.existing_fixture()
        folder = logger.make_log_dir(run)
        original_run, original_argv = subprocess.run, sys.argv
        with patch.object(logger.runpy, 'run_path', side_effect=RuntimeError('parent fixture failure')), \
                patch.object(sys, 'stdout', self.output):
            with self.assertRaisesRegex(RuntimeError, 'parent fixture failure'):
                logger.invoke_driver(self.root, run, folder, 'train', 5000)
        self.assertIn('RuntimeError: parent fixture failure', (folder / 'parent_failure.log').read_text())
        self.assertIn('parent fixture failure', self.output.getvalue())
        self.assertIs(subprocess.run, original_run)
        self.assertIs(sys.argv, original_argv)

    def test_startup_folder_error_is_captured_on_stdout_without_running_driver(self):
        run = self.existing_fixture()
        (run / 'worker_logs').write_bytes(b'blocked directory fixture')
        with patch.object(logger, 'ROOT', self.root), patch.object(sys, 'stdout', self.output), \
                patch.object(logger, 'invoke_driver') as driver:
            with self.assertRaises(OSError):
                logger.main([])
        self.assertIn('[recovery startup exception]', self.output.getvalue())
        self.assertIn('Traceback (most recent call last)', self.output.getvalue())
        self.assertIn('worker_logs', self.output.getvalue())
        driver.assert_not_called()

    def test_broken_console_never_replaces_original_parent_exception(self):
        run = self.existing_fixture()
        folder = logger.make_log_dir(run)
        failure = RuntimeError('actual original parent exception')
        with patch.object(logger.runpy, 'run_path', side_effect=failure), \
                patch.object(sys, 'stdout') as broken:
            broken.write.side_effect = BrokenPipeError('broken scheduler output')
            with self.assertRaises(RuntimeError) as found:
                logger.invoke_driver(self.root, run, folder, 'train', 5000)
        self.assertIs(found.exception, failure)
        self.assertIn('actual original parent exception', (folder / 'parent_failure.log').read_text())


if __name__ == '__main__':
    unittest.main()
