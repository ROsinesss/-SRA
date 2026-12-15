"""Real temporary-tree tests: only report files may be created by the audit."""
import collections
import contextlib
import csv
import gzip
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import audit_project_research_storage as audit

ROOT = Path(__file__).resolve().parents[1]


class ProjectResearchAuditTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        temp=tempfile.TemporaryDirectory(prefix='project_research_audit_',dir=ROOT/'tmp')
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()

    def put(self,name,value=b'payload not opened'):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(json.dumps(value).encode() if isinstance(value,dict) else value)
        return path

    def run_audit(self,**kwargs):
        with patch.object(audit,'environment_snapshot',return_value={'fixture':True}), contextlib.redirect_stdout(io.StringIO()):
            summary,archive=audit.audit(self.root,progress_seconds=.01,**kwargs)
        output=archive.parent/json.loads((archive.parent/'LATEST.json').read_text())['report_dir'].split(os.sep)[-1]
        return summary,archive,output

    def inventory(self,output):
        with gzip.open(output/'inventory.csv.gz','rt',encoding='utf-8') as f:return list(csv.DictReader(f))

    def test_complete_inventory_preserves_source_and_single_csv_totals(self):
        self.put('data/train/images.npy',b'data')
        self.put('pretrained/teacher.pt',b'teacher')
        self.put('scripts/test.py',b'raise RuntimeError("must not execute")')
        self.put('results/history/train/full/latest.pt',b'not a pickle')
        self.put('results/history/eval/samples_a/000000.png',b'not an image')
        self.put('results/history/eval/samples_a.npz',b'not an NPZ')
        self.put('results/history/SUMMARY.json',{'status':'COMPLETE'})
        before={p.relative_to(self.root).as_posix():p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        summary,archive,out=self.run_audit()
        rows=self.inventory(out)
        self.assertEqual(summary['scan_status'],'COMPLETE_INVENTORY')
        self.assertEqual(len(rows),len(before))
        self.assertEqual(len({r['path'] for r in rows}),len(before))
        self.assertEqual(sum(int(r['logical_bytes']) for r in rows),summary['logical_bytes'])
        self.assertEqual(summary['files'],len(before))
        for name,value in before.items():self.assertEqual((self.root/name).read_bytes(),value)
        with tarfile.open(archive) as a:
            names=a.getnames()
            self.assertEqual(sum(n.endswith('inventory.csv.gz') for n in names),1)
            self.assertFalse(any(n.endswith(('.pt','.npy','.npz','.png')) for n in names))
            self.assertIn(out.name+'/experiment_registry.json',names)

    def test_current_core_data_and_historical_models_have_protective_labels(self):
        expectations={
            'results/cifar10_sra_scratch20k_v1/sra/train/latest.pt':'KEEP_CURRENT_EXPERIMENT',
            'results/cifar10_sra_scratch20k_v1_new/smoke/other.npz':'KEEP_CURRENT_EXPERIMENT',
            'results/places365_sitB2_ft_from_disploss_10ep_cached_hflip/checkpoints/0050000.pt':'KEEP_SHARED_BASELINE',
            'results/places365_main_mcrr_lam003_seed1/checkpoint_final.pt':'KEEP_CORE_RESEARCH_EVIDENCE',
            'results/eval_places365_main_baseline_seed1/samples_50k.npz':'KEEP_CORE_RESEARCH_EVIDENCE',
            'data/temp/smoke.pt':'KEEP_DATA_OR_PRETRAINED',
            'results/unknown/train/latest.pt':'RESEARCH_MODEL_REVIEW',
            'results/unknown/train/checkpoint_final.pt':'RESEARCH_MODEL_REVIEW'}
        for name in expectations:self.put(name)
        _,_,out=self.run_audit()
        rows={r['path']:r['review_class'] for r in self.inventory(out)}
        self.assertEqual(rows,expectations)
        self.assertTrue(all(not v.startswith(('DELETE','CANDIDATE')) for v in rows.values()))

    def test_statistical_arrays_and_diagnostic_images_are_not_called_rebuildable_samples(self):
        self.put('results/history/analysis/covariance.npz')
        self.put('results/history/analysis/hidden_features.npy')
        self.put('results/history/analysis/spectrum.png')
        self.put('results/history/train/statistics.pt')
        self.put('results/history/eval/attempt_x/samples_a.npz')
        _,_,out=self.run_audit()
        rows={r['path']:r for r in self.inventory(out)}
        self.assertEqual(rows['results/history/analysis/covariance.npz']['review_class'],'REVIEW_RESEARCH_ARRAY')
        self.assertEqual(rows['results/history/analysis/hidden_features.npy']['review_class'],'REVIEW_RESEARCH_ARRAY')
        self.assertEqual(rows['results/history/analysis/spectrum.png']['review_class'],'KEEP_DIAGNOSTIC_IMAGE')
        self.assertEqual(rows['results/history/train/statistics.pt']['payload_role_hint'],'MATRIX_OR_AUXILIARY_STATE_HINT')
        self.assertEqual(rows['results/history/eval/attempt_x/samples_a.npz']['review_class'],'REVIEW_GENERATED_OUTPUT')

    def test_report_root_reparse_guard_does_not_require_platform_link_privilege(self):
        folder=self.root/audit.REPORT_ROOT;folder.mkdir()
        real=audit.linked
        with patch.object(audit,'linked',side_effect=lambda p,*a:True if Path(p)==folder else real(p,*a)):
            with self.assertRaises(ValueError):audit.audit(self.root)

    def test_metadata_ancestor_link_guard_rejects_without_content_read(self):
        p=self.put('results/run/PROTOCOL.json',{'private':'not read'})
        real=audit.linked
        with patch.object(audit,'linked',side_effect=lambda p,*a:True if Path(p).name=='run' else real(p,*a)), \
                patch.object(Path,'read_text',side_effect=AssertionError('must not read linked metadata')):
            with self.assertRaises(ValueError):audit.read_json(p,2048,self.root)

    def test_latest_pointer_link_is_refused_without_changing_original(self):
        source=self.put('original.txt',b'keep original')
        folder=self.root/audit.REPORT_ROOT;folder.mkdir()
        latest=folder/'LATEST.json';latest.write_bytes(b'placeholder')
        real=audit.linked
        with patch.object(audit,'linked',side_effect=lambda p,*a:True if Path(p)==latest else real(p,*a)):
            with self.assertRaises(ValueError):audit.write_latest(self.root,folder,{'anything':True},'fixture')
        self.assertEqual(source.read_bytes(),b'keep original')
        self.assertEqual(latest.read_bytes(),b'placeholder')

    def test_queued_directory_changed_to_link_is_not_opened(self):
        self.put('queued/secret.pt')
        original=audit.check_unlinked_path
        def check(root,path):
            if Path(path).name=='queued':raise ValueError('fixture changed directory link')
            return original(root,path)
        with patch.object(audit,'check_unlinked_path',side_effect=check):
            summary,_,_=self.run_audit()
        self.assertEqual(summary['files'],0)
        self.assertEqual(summary['scan_status'],'PARTIAL_INVENTORY')

    def test_metadata_growth_and_special_file_guards_are_bounded(self):
        p=self.put('results/run/PROTOCOL.json',{'ok':True})
        fake=io.BytesIO(b' '*2049)
        with patch.object(Path,'open',return_value=fake):
            with self.assertRaisesRegex(ValueError,'grew past'):audit.read_json(p,2048,self.root)
        real=Path.lstat
        def lstat(path):
            value=real(path)
            if path==p:
                return SimpleNamespace(st_mode=0o010000,st_size=1,st_file_attributes=0)
            return value
        with patch.object(Path,'lstat',lstat),patch.object(Path,'open',side_effect=AssertionError('must not open special')):
            with self.assertRaisesRegex(ValueError,'special'):audit.read_json(p,2048,self.root)

    def test_references_and_metrics_registry_without_scientific_value_assumption(self):
        self.put('results/teacher/train/full/checkpoint_final.pt')
        self.put('results/student/PROTOCOL.json',{'teacher':str(self.root/'results/teacher/train/full/checkpoint_final.pt'),
            'cache':'data/images.npy','url':'https://example.com/model.pt','outside':'/outside/results/private.pt'})
        self.put('results/student/records/step_0000200.json',{'teacher':'results/DO_NOT_READ/a.pt'})
        self.put('results/student/metrics.json',{'num_samples':10000,'fid':20.,'sfid':30.,'inception_score':12.})
        self.put('.codex/config.json',{'secret':'results/DO_NOT_READ_SECRET/a.pt'})
        summary,_,out=self.run_audit()
        rows={r['run']:r for r in json.loads((out/'experiment_registry.json').read_text())}
        self.assertIn('student',rows['teacher']['referenced_by'])
        self.assertEqual(rows['teacher']['research_priority'],'KEEP_REFERENCED_RESEARCH')
        self.assertEqual(rows['student']['max_observed_record_step'],200)
        self.assertEqual(rows['student']['metric_records'],1)
        self.assertEqual(rows['student']['scientific_value'],'AUTHOR_REVIEW_REQUIRED_NOT_INFERRED_FROM_AGE_OR_FID')
        refs=(out/'references.csv').read_text()
        self.assertNotIn('DO_NOT_READ',refs)
        self.assertEqual(summary['metadata_warning_count'],0)

    def test_protocol_hints_keep_scalar_settings_but_not_large_arrays_or_credentials(self):
        self.put('results/run/PROTOCOL.json',{'training':{'steps':20000,'seed':0,'lr':1e-4,
            'layers':[2,8],'split':list(range(1000)),'password':'never copy this'},
            'unknown_secret':'do not copy','teacher':{'teacher_layer':10}})
        _,_,out=self.run_audit()
        row=json.loads((out/'experiment_registry.json').read_text())[0]
        hints={p['field']:p['value'] for p in row['protocol_hints']}
        self.assertEqual(hints['training.steps'],20000)
        self.assertEqual(hints['training.lr'],1e-4)
        self.assertEqual(hints['training.seed'],0)
        self.assertEqual(hints['training.layers'],[2,8])
        self.assertEqual(hints['teacher.teacher_layer'],10)
        text=json.dumps(row['protocol_hints'])
        self.assertNotIn('split',text);self.assertNotIn('password',text);self.assertNotIn('secret',text)
        self.assertFalse(row['protocol_hints_truncated'])

    def test_cleanup_tombstone_marks_retirement_not_failure(self):
        self.put('results/retired/SUMMARY.json',{'status':'COMPLETE'})
        body={'version':1,'root':str(self.root),'candidates':[{'path':'results/retired/eval/attempt/samples.npz',
             'role':'completed_short_eval_samples','identity':{'bytes':12345}}]}
        body['plan_id']=audit.digest(body)
        self.put('storage_cleanup_reports/targeted_eval_test/plan.json',body)
        self.put('storage_cleanup_reports/targeted_eval_test/report.json',{'status':'CLEANUP_VERIFIED','plan_id':body['plan_id'],'deleted_count':1})
        _,_,out=self.run_audit()
        row=json.loads((out/'experiment_registry.json').read_text())[0]
        self.assertEqual(row['artifact_observation'],'INTENTIONAL_RETIREMENT_RECORDED')
        self.assertEqual(row['intentionally_retired_files'],1)
        self.assertEqual(row['intentionally_retired_logical_bytes'],12345)
        self.assertEqual(row['reported_statuses'],['COMPLETE'])
        self.assertNotIn('FAILED',row['artifact_observation'])

    def test_malformed_and_oversized_metadata_are_warnings_not_inventory_failure(self):
        self.put('results/bad/PROTOCOL.json',b'not json')
        self.put('results/big/metadata.json',b' '*2048)
        summary,_,_=self.run_audit(metadata_max_bytes=1024)
        self.assertEqual(summary['files'],2)
        self.assertEqual(summary['scan_status'],'COMPLETE_INVENTORY')
        self.assertEqual(summary['metadata_warning_count'],2)

    def test_scan_error_is_partial_not_false_complete(self):
        self.put('blocked/keep.pt')
        real=audit.os.scandir
        def scan(path):
            if Path(path).name=='blocked':raise PermissionError('fixture denied')
            return real(path)
        with patch.object(audit.os,'scandir',side_effect=scan):summary,_,_=self.run_audit()
        self.assertEqual(summary['scan_status'],'PARTIAL_INVENTORY')
        self.assertEqual(summary['scan_error_count'],1)
        self.assertEqual(summary['files'],0)

    def test_symlinks_not_followed_and_report_symlink_refused(self):
        outside=self.put('outside-secret.pt',b'private payload')
        link=self.root/'external_link'
        try:link.symlink_to(outside)
        except (OSError,NotImplementedError):self.skipTest('symlink privilege unavailable')
        summary,_,out=self.run_audit()
        row=next(r for r in self.inventory(out) if r['path']=='external_link')
        self.assertEqual(row['kind'],'link')
        self.assertEqual(row['review_class'],'REVIEW_LINK_OR_SPECIAL')
        self.assertEqual(summary['files'],2)
        target=self.root/'another_report';target.mkdir()
        # A different fresh fixture is used rather than altering a generated audit.
        other=self.root/'other';other.mkdir();(other/audit.REPORT_ROOT).symlink_to(target,target_is_directory=True)
        with self.assertRaises(ValueError):audit.audit(other)

    def test_hardlinks_logical_counts_and_global_allocated_dedup(self):
        a=self.put('results/a/train/x.pt',b'x'*4096)
        b=self.root/'results/b/train/x.pt';b.parent.mkdir(parents=True)
        try:os.link(a,b)
        except OSError:self.skipTest('hardlinks unavailable')
        summary,_,out=self.run_audit()
        rows=self.inventory(out)
        self.assertEqual(summary['files'],2)
        self.assertEqual(summary['logical_bytes'],8192)
        self.assertEqual(sum(int(r['allocated_unique_bytes'] or 0) for r in rows),summary['allocated_unique_bytes'])
        if summary['allocated_unique_bytes_available']:
            self.assertEqual(summary['allocated_unique_bytes'],a.stat().st_blocks*512)

    def test_mocked_hardlink_allocation_math_without_platform_link_support(self):
        self.put('results/a/train/a.pt',b'a'*4096)
        self.put('results/b/train/b.pt',b'a'*4096)
        real=audit.os.scandir
        class Entry:
            def __init__(self,item):self.item=item;self.name=item.name
            def stat(self,follow_symlinks=False):
                s=self.item.stat(follow_symlinks=follow_symlinks)
                if self.name.endswith('.pt'):
                    return SimpleNamespace(st_mode=s.st_mode,st_size=s.st_size,st_dev=123,
                        st_ino=456,st_nlink=2,st_mtime_ns=s.st_mtime_ns,st_blocks=8,st_file_attributes=0)
                return s
        @contextlib.contextmanager
        def scan(path):
            with real(path) as items:yield (Entry(p) for p in items)
        with patch.object(audit.os,'scandir',side_effect=scan):summary,_,out=self.run_audit()
        self.assertEqual(summary['logical_bytes'],8192)
        self.assertEqual(summary['allocated_unique_bytes'],4096)
        self.assertEqual(sum(int(r['allocated_unique_bytes']) for r in self.inventory(out)),4096)

    def test_mocked_directory_link_never_enters_target_and_is_not_a_model(self):
        self.put('results/run/alias.pt/secret.pt',b'must not be visited')
        real=audit.os.scandir
        class Entry:
            def __init__(self,item):self.item=item;self.name=item.name
            def stat(self,follow_symlinks=False):
                s=self.item.stat(follow_symlinks=follow_symlinks)
                if self.name=='alias.pt':
                    return SimpleNamespace(st_mode=0o120777,st_size=32,st_dev=s.st_dev,
                        st_ino=s.st_ino,st_nlink=1,st_mtime_ns=s.st_mtime_ns,st_file_attributes=0)
                return s
        @contextlib.contextmanager
        def scan(path):
            with real(path) as items:yield (Entry(p) for p in items)
        with patch.object(audit.os,'scandir',side_effect=scan):summary,_,out=self.run_audit()
        rows=self.inventory(out)
        self.assertEqual([r['path'] for r in rows],['results/run/alias.pt'])
        self.assertEqual(rows[0]['kind'],'link')
        record=json.loads((out/'experiment_registry.json').read_text())[0]
        self.assertEqual(record['model_files'],0)
        self.assertEqual(record['links_or_special'],1)

    def test_repeated_audit_excludes_generated_report_tree_only(self):
        self.put('storage_audits/old/report.json',{'old':True})
        self.put('paper-workspace/review/a.md',b'evidence')
        first,_,_=self.run_audit();second,_,_=self.run_audit()
        self.assertEqual(first['files'],second['files'])
        self.assertEqual(first['logical_bytes'],second['logical_bytes'])
        self.assertEqual(first['files'],2)

    def test_progress_emits_during_wait_not_just_at_50k_files(self):
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            with audit.Progress(.01) as progress:
                progress.state.update(current='slow directory',files=3)
                time.sleep(.035)
        self.assertGreaterEqual(text.getvalue().count('[scan]'),3)
        self.assertIn('slow directory',text.getvalue())

    def test_invalid_root_and_bounds_rejected(self):
        with self.assertRaises(ValueError):audit.audit(Path(self.root.anchor))
        for opts in ({'top':0},{'progress_seconds':0},{'metadata_max_bytes':1}):
            with self.subTest(opts=opts),self.assertRaises(ValueError):audit.audit(self.root,**opts)

    def test_command_failures_are_observations_not_mutations(self):
        with patch.object(audit.subprocess,'run',side_effect=FileNotFoundError('no command')):
            value=audit.environment_snapshot(self.root)
        self.assertEqual(value['slurm']['status'],'unavailable')
        self.assertEqual(value['filesystem']['status'],'unavailable')


if __name__=='__main__':unittest.main()
