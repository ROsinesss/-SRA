import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from scripts.places365_official_sit.restore_core_weights import (
    reuse_status,finalize,copy_original,validate_training,make_archive)
from scripts.places365_official_sit.geometry_pilot import atomic_json,sha256

class RestoreTests(unittest.TestCase):
    def setUp(self):
        tmp=Path(__file__).resolve().parents[1]/'tmp';tmp.mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=tmp);self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def fixture(self):
        folder=self.root/'old';folder.mkdir()
        meta=dict(signature='sig',protocol={'steps':1000,'arm':'repa_linear'})
        atomic_json(folder/'metadata.json',meta)
        diag=dict(rows=[1],records=[dict(flow=.1,auxiliary=.2,normalized_pooled_erank=1.,raw_flat_distance=2.)])
        for step in (0,500,1000):atomic_json(folder/f'diagnostics_{step:04d}.json',diag)
        probe=dict(records=[dict(train=dict(cosine=.3,mse=.1),heldout=dict(cosine=.2,mse=.2))])
        atomic_json(folder/'probe.json',probe)
        atomic_json(folder/'TRAIN_DONE.json',dict(signature='sig',files={p.name:sha256(p) for p in folder.glob('*.json')}))
        state={'weight':torch.tensor([1.,2.])};obj={'head.weight':torch.full((768,768),3.),'head.bias':torch.zeros(768)}
        torch.save(dict(model=state),folder/'checkpoint_final.pt')
        torch.save(dict(model=state,objective=obj,signature='sig',step=1000),folder/'latest.pt')
        ref=dict(metadata=meta,checkpoint_digest=sha256(folder/'checkpoint_final.pt'),probe=probe,
                 diagnostics={f'diagnostics_{s:04d}.json':diag for s in (0,500,1000)})
        return folder,ref
    def test_reuse_copy_export_no_deletion(self):
        old,ref=self.fixture();before={p.name:sha256(p) for p in old.iterdir()}
        self.assertTrue(reuse_status(old,ref)[0])
        new=self.root/'new';copy_original(old,new);r=finalize(new,ref)
        self.assertTrue(r['checkpoint_byte_match_to_original'])
        self.assertEqual(len(r['weights']),3)
        saved=torch.load(new/'projector_final.pt',weights_only=False)
        torch.testing.assert_close(saved['objective']['head.weight'],torch.full((768,768),3.))
        self.assertEqual(before,{p.name:sha256(p) for p in old.iterdir()})
        self.assertEqual(r,finalize(new,ref))
        make_archive(self.root/'report.tar.gz',{'complete.json':new/'TRAIN_DONE.json'})
        self.assertTrue((new/'latest.pt').exists())
    def test_missing_weights_requests_rerun(self):
        old,ref=self.fixture();(old/'latest.pt').rename(old/'other.pt')
        self.assertFalse(reuse_status(old,ref)[0])
    def test_wrong_resume_step_rejected(self):
        old,ref=self.fixture();ck=torch.load(old/'latest.pt',weights_only=False);ck['step']=900;torch.save(ck,old/'latest.pt')
        self.assertFalse(reuse_status(old,ref)[0])
        with self.assertRaises(ValueError):finalize(old,ref)
    def test_retrained_different_bytes_not_old_fid(self):
        old,ref=self.fixture();ref['checkpoint_digest']='different'
        r=finalize(old,ref)
        self.assertFalse(r['checkpoint_byte_match_to_original'])
        self.assertEqual(r['generation_evaluation'],'NOT_REEVALUATED_DO_NOT_ASSIGN_OLD_FID')
    def test_protocol_and_evidence_guard(self):
        old,ref=self.fixture();r=copy.deepcopy(ref);r['metadata']['protocol']['steps']=999
        with self.assertRaises(ValueError):validate_training(old,r)
        atomic_json(old/'probe.json',{'changed':True})
        with self.assertRaises(ValueError):validate_training(old,ref)
    def test_mismatching_existing_projector_stops(self):
        old,ref=self.fixture();torch.save(dict(signature='sig',objective={'head.weight':torch.tensor([9.])}),old/'projector_final.pt')
        with self.assertRaises(ValueError):finalize(old,ref)
    def test_truncated_old_resume_requests_rerun(self):
        old,ref=self.fixture();(old/'latest.pt').write_bytes(b'')
        self.assertFalse(reuse_status(old,ref)[0])
    def test_wrong_projector_structure_rejected(self):
        old,ref=self.fixture();ck=torch.load(old/'latest.pt',weights_only=False)
        ck['objective']={};torch.save(ck,old/'latest.pt')
        self.assertFalse(reuse_status(old,ref)[0])
    def test_final_resume_mismatch_rejected(self):
        old,ref=self.fixture();ck=torch.load(old/'latest.pt',weights_only=False)
        ck['model']['weight'][0]=9;torch.save(ck,old/'latest.pt')
        with self.assertRaises(ValueError):finalize(old,ref)

if __name__=='__main__':unittest.main()
