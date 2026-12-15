"""Real temporary-files cleanup tests; no user's artifacts are deleted."""
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('completed_eval_cleanup', ROOT/'scripts/cleanup_completed_eval_storage.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


class CompletedEvalCleanupTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(prefix='completed_eval_cleanup_', dir=ROOT/'tmp')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root/'results').mkdir()

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        return path

    def fixture(self, name='places365_sra_fixture', nested=None, legacy=False, count=1):
        run = self.root/'results'/name
        scope = run/nested if nested else run
        source = self.write(scope/'train/sra/checkpoint_final.pt', b'original model remains')
        train = dict(steps=1000, fixture=True)
        sig = c.digest(train)
        metadata = self.write(source.parent/'metadata.json', dict(signature=sig, protocol=train))
        source_sha=c.sha(source)
        self.write(source.parent/'TRAIN_DONE.json', dict(signature=sig, files={'checkpoint_final.pt':source_sha}))
        attempt = scope/'eval/sra/model/attempt_fixture'
        sample = attempt/'samples_fixture.npz'
        sample.parent.mkdir(parents=True)
        header = repr(dict(descr='|u1', fortran_order=False, shape=(count,256,256,3))).encode()+b'\n'
        # At most one small fixture image unless deliberately testing a gate;
        # large count cases are rejected before their payload is inspected.
        payload = b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header
        payload += bytes(min(count,1)*256*256*3)
        with zipfile.ZipFile(sample,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('arr_0.npy',payload)
        sampling = self.write(attempt/'sampling_model.pt', b'exported copy')
        protocol = dict(checkpoint=source_sha if legacy else
            dict(path=str(source),bytes=source.stat().st_size,sha256=source_sha),
            train_signature=sig, weights='model')
        if legacy:
            protocol['samples']=count
        else:
            protocol['evaluation']=dict(samples=count)
        metrics = self.write(attempt/'adm_metrics.json',dict(num_samples=count, fid=5.,sfid=6.,
            inception_score=7.,sample_npz=str(sample)))
        self.write(attempt/'evaluation_protocol.json',protocol)
        done = self.write(scope/'eval/sra/model/DONE.json', dict(signature=c.digest(protocol),
            protocol=protocol,metrics=str(metrics),metrics_sha256=c.sha(metrics),sample_npz=str(sample),
            sampling_checkpoint=str(sampling),sampling_checkpoint_sha256='stored-copy-hash'))
        return dict(run=run,scope=scope,source=source,sample=sample,sampling=sampling,
                    done=done,metrics=metrics,metadata=metadata,protocol=protocol)

    def test_plan_only_and_real_apply_preserve_originals_and_metadata(self):
        f=self.fixture()
        untouched={f[k]:f[k].read_bytes() for k in ('source','done','metrics','metadata')}
        with patch('sys.stdout',io.StringIO()):
            plan=c.create_plan(self.root)
        self.assertTrue(f['sample'].exists());self.assertTrue(f['sampling'].exists())
        self.assertEqual(plan['count'],2)
        pointer=c.load(self.root,self.root/'storage_cleanup_reports/targeted_eval_LATEST.json')
        self.assertEqual(pointer['plan'],plan['plan_path'])
        with patch('sys.stdout',io.StringIO()):
            result=c.apply_plan(self.root,plan['plan_path'],c.CONFIRM,check_idle=False)
        self.assertEqual(result['status'],'CLEANUP_VERIFIED')
        self.assertFalse(f['sample'].exists());self.assertFalse(f['sampling'].exists())
        for path,value in untouched.items():self.assertEqual(path.read_bytes(),value)
        self.assertTrue((Path(plan['report_dir'])/'deleted.jsonl').is_file())

    def test_legacy_and_nested_condition_or_milestone_schemas(self):
        a=self.fixture('places365_sra_legacy',legacy=True)
        b=self.fixture('places365_sra_condition',nested='residual_top64')
        d=self.fixture('places365_sra_extended',nested='step_3000')
        rows,skipped=c.discover(self.root)
        self.assertEqual(len(rows),6);self.assertEqual(skipped,[])
        self.assertEqual({r['run'] for r in rows},{a['run'].name,b['run'].name,d['run'].name})

    def test_unknown_or_protected_runs_and_50k_samples_are_never_candidates(self):
        self.fixture('cifar10_sra_scratch20k_v1')
        self.fixture('places365_main_baseline_seed1')
        self.fixture('places365_sitB2_ft_from_disploss_10ep_cached_hflip')
        self.fixture('places365_sra_50k',count=50000)
        rows,skipped=c.discover(self.root)
        self.assertEqual(rows,[])
        self.assertEqual(len(skipped),1)

    def test_bad_metrics_missing_source_and_wrong_signature_refuse_deletion(self):
        for problem in ('source','metrics','signature'):
            with self.subTest(problem=problem):
                f=self.fixture('places365_sra_'+problem)
                if problem=='source':f['source'].unlink()
                elif problem=='metrics':self.write(f['metrics'],dict(num_samples=1,fid=float('nan')))
                else:
                    value=c.load(self.root,f['done']);value['signature']='bad';self.write(f['done'],value)
        rows,skipped=c.discover(self.root)
        self.assertEqual(rows,[]);self.assertEqual(len(skipped),3)

    def test_apply_checks_entire_plan_before_first_delete(self):
        a=self.fixture('places365_sra_a')
        b=self.fixture('places365_sra_b')
        with patch('sys.stdout',io.StringIO()):plan=c.create_plan(self.root)
        b['sampling'].write_bytes(b'changed later')
        with self.assertRaisesRegex(ValueError,'no longer eligible'):
            c.apply_plan(self.root,plan['plan'],c.CONFIRM,check_idle=False)
        self.assertTrue(a['sample'].exists());self.assertTrue(a['sampling'].exists())

    def test_plan_tampering_cannot_inject_a_training_checkpoint(self):
        f=self.fixture()
        with patch('sys.stdout',io.StringIO()):info=c.create_plan(self.root)
        path=Path(info['plan']);plan=c.load(self.root,path)
        row=plan['candidates'][0]
        row['path']=f['source'].relative_to(self.root).as_posix()
        row['identity']=c.identity(f['source'],target=True)
        plan['plan_id']=c.digest({k:v for k,v in plan.items() if k!='plan_id'})
        self.write(path,plan)
        with self.assertRaisesRegex(ValueError,'no longer eligible'):
            c.apply_plan(self.root,path,c.CONFIRM,check_idle=False)
        self.assertTrue(f['source'].exists());self.assertTrue(f['sample'].exists())

    def test_original_and_json_changes_after_plan_are_detected(self):
        f=self.fixture()
        with patch('sys.stdout',io.StringIO()):info=c.create_plan(self.root)
        f['source'].write_bytes(b'original model modified')
        with self.assertRaises(ValueError):c.apply_plan(self.root,info['plan'],c.CONFIRM,check_idle=False)
        self.assertTrue(f['sample'].exists())

    def test_missing_confirmation_or_nonidle_slurm_cannot_delete(self):
        f=self.fixture()
        with patch('sys.stdout',io.StringIO()):info=c.create_plan(self.root)
        with self.assertRaises(ValueError):c.apply_plan(self.root,info['plan'],'wrong',check_idle=False)
        with patch.object(c,'idle',side_effect=RuntimeError('still running')):
            with self.assertRaisesRegex(RuntimeError,'still running'):
                c.apply_plan(self.root,info['plan'],c.CONFIRM)
        self.assertTrue(f['sample'].exists())

    def test_symlink_paths_or_hardlinked_targets_are_retained(self):
        f=self.fixture()
        if hasattr(os,'link'):
            try:
                os.link(f['sampling'],f['sampling'].with_name('another_link'))
            except OSError:
                # Windows host may deny creating links. Still exercise the
                # actual lstat-derived hardlink gate without needing privilege.
                s=f['sampling'].stat()
                duplicate=SimpleNamespace(st_mode=s.st_mode,st_nlink=2,
                    st_size=s.st_size,st_mtime_ns=s.st_mtime_ns,st_dev=s.st_dev,st_ino=s.st_ino)
                with patch.object(Path,'stat',return_value=duplicate):
                    with self.assertRaises(ValueError):c.identity(f['sampling'],target=True)
            else:
                rows,skipped=c.discover(self.root)
                self.assertEqual(rows,[]);self.assertEqual(len(skipped),1)
        try:
            (self.root/'results/places365_sra_link').symlink_to(f['run'],target_is_directory=True)
        except OSError:
            return
        with self.assertRaises(ValueError):c.safe(self.root,'results/places365_sra_link/train/sra/checkpoint_final.pt')

    def test_no_recursive_scan_into_image_or_latent_trees(self):
        f=self.fixture()
        images=f['run']/'images/deep/never_read'
        images.mkdir(parents=True)
        self.write(images/'DONE.json',b'not json')
        rows,skipped=c.discover(self.root)
        self.assertEqual(len(rows),2);self.assertEqual(skipped,[])

    def test_proven_smoke_weights_only_keep_statistics_and_all_metadata(self):
        run=self.root/'results'/next(iter(c.SMOKE_NAMES))
        protocol=dict(smoke=True,steps=4,fixture=True)
        signature=c.digest(protocol)
        self.write(run/'PROTOCOL.json',dict(signature=signature,protocol=protocol))
        train=run/'train/full'
        tp=dict(workflow=signature,steps=4,arm='full')
        ts=c.digest(tp)
        self.write(train/'metadata.json',dict(signature=ts,protocol=tp))
        self.write(train/'latest.pt',b'test weight')
        matrix=self.write(train/'statistics_final.pt',b'keep matrices')
        self.write(train/'TRAIN_DONE.json',dict(signature=ts,files={'latest.pt':c.sha(train/'latest.pt'),
                                                               'statistics_final.pt':c.sha(matrix)}))
        rows,skipped=c.discover(self.root)
        self.assertEqual(len(rows),1);self.assertEqual(skipped,[])
        self.assertEqual(rows[0]['role'],'proven_disposable_smoke_weight')
        with patch('sys.stdout',io.StringIO()):
            info=c.create_plan(self.root)
            c.apply_plan(self.root,info['plan'],c.CONFIRM,check_idle=False)
        self.assertTrue(matrix.exists());self.assertTrue((train/'metadata.json').exists())

    def test_smoke_name_without_proof_is_not_enough(self):
        run=self.root/'results'/next(iter(c.SMOKE_NAMES))
        self.write(run/'train/full/latest.pt',b'not proven')
        rows,skipped=c.discover(self.root)
        self.assertEqual(rows,[]);self.assertEqual(len(skipped),1)

    def test_idle_fails_closed_on_squeue_error_or_other_jobs(self):
        for outcome in (OSError('no squeue'),subprocess.CompletedProcess([],1,'','unavailable'),
                        subprocess.CompletedProcess([],0,'999999\n','')):
            with self.subTest(outcome=str(outcome)):
                action={'side_effect':outcome} if isinstance(outcome,Exception) else {'return_value':outcome}
                with patch.object(c.subprocess,'run',**action):
                    with self.assertRaises(RuntimeError):c.idle()

    def test_cross_record_source_digest_and_sample_receipt_must_match(self):
        f=self.fixture('places365_sra_digest')
        marker=f['source'].parent/'TRAIN_DONE.json'
        value=c.load(self.root,marker);value['files']['checkpoint_final.pt']='0'*64
        self.write(marker,value)
        g=self.fixture('places365_sra_sample_info')
        value=c.load(self.root,g['done']);value['sample_info']=dict(archive_bytes=1,
            shape=[1,256,256,3],dtype='uint8')
        self.write(g['done'],value)
        rows,skipped=c.discover(self.root)
        self.assertEqual(rows,[]);self.assertEqual(len(skipped),2)

    def test_partial_unlink_failure_records_actual_deleted_count_and_retains_rest(self):
        f=self.fixture()
        with patch('sys.stdout',io.StringIO()):info=c.create_plan(self.root)
        original=Path.unlink
        state={'calls':0}
        def delete(path,*args,**kwargs):
            state['calls']+=1
            if state['calls']==2:raise OSError('fixture second unlink refused')
            return original(path,*args,**kwargs)
        with patch.object(Path,'unlink',delete),patch('sys.stdout',io.StringIO()):
            with self.assertRaisesRegex(OSError,'second unlink'):
                c.apply_plan(self.root,info['plan'],c.CONFIRM,check_idle=False)
        report=c.load(self.root,Path(info['report_dir'])/'report.json')
        self.assertEqual(report['status'],'FAILED_PARTIAL')
        self.assertEqual(report['deleted_count'],1)
        self.assertTrue(f['source'].exists())
        self.assertEqual(sum(p.exists() for p in (f['sample'],f['sampling'])),1)

    def test_critical_cifar_and_50k_source_are_snapshotted_and_tamper_refused(self):
        f=self.fixture()
        critical=self.write(self.root/c.CRITICAL[0],b'critical50Kbaseline')
        cifar=self.write(self.root/'results/cifar10_sra_scratch20k_v1/baseline/train/checkpoint_0005000.pt',b'CIFAR 5K')
        with patch('sys.stdout',io.StringIO()):info=c.create_plan(self.root)
        value=c.load(self.root,info['plan'])
        self.assertIn(critical.relative_to(self.root).as_posix(),value['critical_preserved'])
        self.assertIn(cifar.relative_to(self.root).as_posix(),value['critical_preserved'])
        value['candidates'][0]['path']=cifar.relative_to(self.root).as_posix()
        value['candidates'][0]['identity']=c.identity(cifar,target=True)
        value['plan_id']=c.digest({k:v for k,v in value.items() if k!='plan_id'})
        self.write(Path(info['plan']),value)
        with self.assertRaises(ValueError):c.apply_plan(self.root,info['plan'],c.CONFIRM,check_idle=False)
        self.assertTrue(cifar.exists());self.assertTrue(critical.exists());self.assertTrue(f['sample'].exists())

    def test_oversized_metrics_rejected_before_hashing_payload(self):
        f=self.fixture()
        original_load=c.load
        original_sha=c.sha
        def bounded_load(root,path):
            if Path(path)==f['metrics']:
                raise ValueError('Unexpectedly large metadata fixture')
            return original_load(root,path)
        def no_large_sha(path):
            if Path(path)==f['metrics']:
                raise AssertionError('Must reject size before SHA')
            return original_sha(path)
        with patch.object(c,'load',side_effect=bounded_load),patch.object(c,'sha',side_effect=no_large_sha):
            rows,skipped=c.discover(self.root)
        self.assertEqual(rows,[]);self.assertEqual(len(skipped),1)

    def test_existing_journal_refuses_before_overwriting_prior_report(self):
        f=self.fixture()
        with patch('sys.stdout',io.StringIO()):info=c.create_plan(self.root)
        report=Path(info['report_dir'])/'report.json'
        self.write(report,dict(status='PREVIOUS_ATTEMPT',deleted_count=7))
        self.write(Path(info['report_dir'])/'deleted.jsonl',b'prior audit journal\n')
        before=report.read_bytes()
        with self.assertRaisesRegex(ValueError,'journal already exists'):
            c.apply_plan(self.root,info['plan'],c.CONFIRM,check_idle=False)
        self.assertEqual(before,report.read_bytes());self.assertTrue(f['sample'].exists())


if __name__=='__main__':unittest.main()
