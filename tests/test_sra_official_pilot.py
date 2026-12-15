"""Real tiny-model CPU tests; receipt fixtures are not FID/GPU validation."""
from __future__ import annotations

import copy
import ast
import inspect
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.sra_official_pilot import core, evaluate as ev, run, sample


ROOT = Path(__file__).resolve().parents[1]


class OfficialPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'tmp').mkdir(exist_ok=True)

    def setUp(self):
        core.seed_all(19)
        self.temp = tempfile.TemporaryDirectory(prefix='sra_official_test_', dir=ROOT/'tmp')
        self.folder = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def pair(self):
        student = core.make_model('cpu', hidden=32, size=8, classes=3, heads=4, depth=12)
        teacher = copy.deepcopy(student).requires_grad_(False).eval()
        return student, teacher, core.optimizer(student)

    def batches(self, count=4):
        generator = torch.Generator().manual_seed(818)
        x = torch.randn(count, 4, 8, 8, generator=generator)
        y = torch.arange(count) % 3
        return [(x[:2], y[:2]), (x[2:], y[2:])] if count == 4 else [(x, y)]

    def assert_nested_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_nested_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_two_real_updates_both_arms_and_gradient_ownership(self):
        for arm in ('baseline', 'sra'):
            with self.subTest(arm=arm):
                student, teacher, opt = self.pair()
                before = student.final_layer.linear.bias.detach().clone()
                teacher_before = teacher.final_layer.linear.bias.detach().clone()
                head_before = {k: v.clone() for k, v in student.ap_head.state_dict().items()}
                values = [core.update(student, teacher, opt, self.batches(), arm) for _ in range(2)]
                self.assertEqual(len(student.blocks), 12)
                self.assertFalse(torch.equal(before, student.final_layer.linear.bias))
                self.assertFalse(torch.equal(teacher_before, teacher.final_layer.linear.bias))
                self.assertFalse(teacher.training)
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in teacher.parameters()))
                self.assertTrue(all(math.isfinite(r['objective']) for r in values))
                self.assertTrue(all(r['teacher_gradients_absent'] for r in values))
                head = tuple(student.ap_head.parameters())
                if arm == 'baseline':
                    self.assertTrue(all(p.grad is None and p not in opt.state for p in head))
                    self.assert_nested_equal(head_before, student.ap_head.state_dict())
                    self.assertTrue(all(r['objective'] == r['fm'] for r in values))
                else:
                    self.assertTrue(all(p.grad is not None and p in opt.state for p in head))
                    self.assertTrue(any(not torch.equal(v, student.ap_head.state_dict()[k])
                                        for k, v in head_before.items()))
                    self.assertTrue(all(r['objective'] == r['fm']+.2*r['alignment'] for r in values))

    def test_first_step_draw_order_is_identical_between_arms(self):
        student, teacher, _ = self.pair()
        state = copy.deepcopy(student.state_dict())
        initial_rng = copy.deepcopy(core.legacy.capture_rng_state())
        outputs, rngs = [], []
        for arm in ('baseline', 'sra'):
            student.load_state_dict(state)
            teacher.load_state_dict(state)
            core.legacy.restore_rng_state(initial_rng)
            outputs.append(core.update(student, teacher, core.optimizer(student), self.batches(), arm))
            rngs.append(copy.deepcopy(core.legacy.capture_rng_state()))
        self.assertEqual(outputs[0]['fm'], outputs[1]['fm'])
        self.assertEqual(outputs[0]['alignment'], outputs[1]['alignment'])
        self.assert_nested_equal(rngs[0], rngs[1])

    def test_real_update_teacher_matches_official_ema_arithmetic(self):
        student, teacher, opt = self.pair()
        before = {n: p.detach().clone() for n, p in teacher.named_parameters()}
        core.update(student, teacher, opt, self.batches(), 'sra')
        student_params = dict(student.named_parameters())
        for name, value in teacher.named_parameters():
            expected = before[name].clone().mul_(.9999).add_(student_params[name].detach(), alpha=1-.9999)
            self.assertTrue(torch.equal(value, expected), name)
        # With nonzero trained output bias, a no-op teacher cannot pass this gate.
        self.assertFalse(torch.equal(before['final_layer.linear.bias'], teacher.final_layer.linear.bias))

    def test_exact_next_update_resume_with_real_optimizer_rng_and_sampler(self):
        for arm in ('baseline', 'sra'):
            with self.subTest(arm=arm):
                core.seed_all(40)
                student, teacher, opt = self.pair()
                data = torch.randn(7, 4, 8, 8)
                labels = torch.arange(7) % 3
                sampler = core.legacy.ShuffledMemmapSampler(len(data), 0)

                def advance(s, t, o, sampler_):
                    rows = sampler_.next_indices(4)
                    return core.update(s, t, o, [(data[rows], labels[rows])], arm), rows

                advance(student, teacher, opt, sampler)
                path = self.folder/(arm+'_resume.pt')
                core.save_torch(path, dict(model=student.state_dict(), ema=teacher.state_dict(),
                    optimizer=opt.state_dict(), rng=core.legacy.capture_rng_state(), sampler=sampler.state_dict()))
                expected_value, expected_rows = advance(student, teacher, opt, sampler)
                expected = copy.deepcopy(dict(model=student.state_dict(), ema=teacher.state_dict(),
                    optimizer=opt.state_dict(), rng=core.legacy.capture_rng_state(), sampler=sampler.state_dict()))
                resumed, resumed_teacher, resumed_opt = self.pair()
                resumed_sampler = core.legacy.ShuffledMemmapSampler(len(data), 999)
                saved = torch.load(path, map_location='cpu', weights_only=False)
                resumed.load_state_dict(saved['model'])
                resumed_teacher.load_state_dict(saved['ema'])
                resumed_opt.load_state_dict(saved['optimizer'])
                resumed_sampler.load_state_dict(saved['sampler'])
                core.legacy.restore_rng_state(saved['rng'])
                actual_value, actual_rows = advance(resumed, resumed_teacher, resumed_opt, resumed_sampler)
                actual = dict(model=resumed.state_dict(), ema=resumed_teacher.state_dict(),
                    optimizer=resumed_opt.state_dict(), rng=core.legacy.capture_rng_state(), sampler=resumed_sampler.state_dict())
                np.testing.assert_array_equal(expected_rows, actual_rows)
                self.assertEqual(expected_value, actual_value)
                self.assert_nested_equal(expected, actual)

    def test_clock_wrapper_reverses_time_and_velocity_only(self):
        student, _, _ = self.pair()
        student.eval()
        with torch.no_grad():
            student.final_layer.linear.weight.normal_(std=.05)
            x, y = self.batches(2)[0]
            sigma = torch.tensor([.17, .83])
            native = student(x, 1-sigma, y, ad=8)
            wrapped = core.ReferenceClock(student)(x, sigma, y, ad=8)
        self.assertGreater(float(native[0].abs().max()), 0)
        self.assertTrue(torch.equal(wrapped[0], -native[0]))
        self.assertTrue(torch.equal(wrapped[1], native[1]))
        self.assertTrue(torch.equal(wrapped[2], native[2]))

    def test_per_patch_eight_to_four_mapping_preserves_real_velocity(self):
        from models.dit import DiT
        old = DiT(input_size=8, patch_size=2, in_channels=4, hidden_size=32,
            depth=12, num_heads=4, mlp_ratio=4., class_dropout_prob=.1,
            num_classes=3, learn_sigma=True).eval()
        native = core.make_model('cpu', hidden=32, size=8, classes=3, heads=4, depth=12).eval()
        with torch.no_grad():
            old.final_layer.linear.weight.normal_(std=.05)
            old.final_layer.linear.bias.normal_(std=.05)
        head_before = copy.deepcopy(native.ap_head.state_dict())
        core.map_pretrained(native, old)
        x, y = self.batches(2)[0]
        t = torch.tensor([.2, .9])
        with torch.no_grad():
            old_v = old(x, t, y)[0][:, :4]
            new_v = native(x, t, y, ad=3)[0]
        self.assertEqual(new_v.shape, (2, 4, 8, 8))
        self.assertTrue(torch.allclose(old_v, new_v, atol=2e-6, rtol=2e-5))
        self.assert_nested_equal(head_before, native.ap_head.state_dict())

    def test_native_cfg_matches_explicit_conditional_formula(self):
        student, _, _ = self.pair()
        student.eval()
        with torch.no_grad():
            student.final_layer.linear.weight.normal_(std=.05)
            student.final_layer.adaLN_modulation[-1].weight.normal_(std=.1)
            x, y = self.batches(2)[0]
            t = torch.full((2,), .4)
            conditional = student(x, t, y, ad=3)[0]
            unconditional = student(x, t, torch.full_like(y, 3), ad=3)[0]
            expected = conditional.clone()
            expected[:, :3] = unconditional[:, :3]+1.5*(conditional[:, :3]-unconditional[:, :3])
            actual = sample.model_velocity(student, x, .4, y, 3, 1.5, 1., None, 3)
            unguided = sample.model_velocity(student, x, .4, y, 3, 1., 1., None, 3)
        self.assertTrue(torch.allclose(actual, expected, atol=2e-6, rtol=2e-5))
        self.assertTrue(torch.allclose(unguided, conditional, atol=2e-6, rtol=2e-5))
        self.assertTrue(torch.allclose(actual[:, 3:], conditional[:, 3:], atol=2e-6, rtol=2e-5))
        with self.assertRaisesRegex(ValueError, 'unit, unclamped'):
            sample.model_velocity(student, x, .4, y, 3, 1.5, 1000., None, 3)

    def test_official_loss_optimizer_and_no_empty_updates(self):
        criterion = core.make_loss()
        self.assertEqual((criterion.block_out_s, criterion.block_out_t, criterion.t_max), (3, 8, .2))
        self.assertEqual(criterion.loss_type, 'sml1')
        student, teacher, opt = self.pair()
        config = opt.param_groups[0]
        self.assertEqual((config['lr'], config['betas'], config['eps'], config['weight_decay']),
                         (1e-4, (.9, .999), 1e-8, 0.))
        self.assertFalse(config['foreach'])
        for arm, batches in (('unknown', self.batches()), ('baseline', [])):
            with self.assertRaisesRegex(ValueError, 'Invalid arm'):
                core.update(student, teacher, opt, batches, arm)

    def training_fixture(self, run_folder=None):
        run_folder = run_folder or self.folder/'run'
        train = run_folder/'train/baseline'
        train.mkdir(parents=True)
        protocol = dict(arm='baseline', steps=1000, fixture=True)
        sig = core.signature(protocol)
        core.atomic_json(train/'metadata.json', dict(signature=sig, protocol=protocol))
        core.save_torch(train/'checkpoint_final.pt', dict(signature=sig,
            model={'weight': torch.tensor([1.])}, ema={'weight': torch.tensor([2.])}))
        core.atomic_json(train/'TRAIN_DONE.json', dict(signature=sig,
            files={n: core.sha256(train/n) for n in ('metadata.json', 'checkpoint_final.pt')}))
        return run_folder, train, protocol

    def test_training_receipt_rejects_mutated_checkpoint_and_protocol(self):
        _, folder, protocol = self.training_fixture()
        self.assertIsNotNone(core.verified_training(folder, protocol))
        with self.assertRaisesRegex(ValueError, 'another protocol'):
            core.verified_training(folder, dict(protocol, steps=999))
        core.save_torch(folder/'checkpoint_final.pt', dict(changed=True))
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            core.verified_training(folder, protocol)
        with self.assertRaisesRegex(ValueError, 'Changed/missing'):
            ev._training(folder.parents[1], 'baseline')

    def test_training_receipt_rejects_mutated_metadata(self):
        _, folder, protocol = self.training_fixture()
        core.atomic_json(folder/'metadata.json', dict(signature=core.signature(protocol), protocol={'wrong': True}))
        with self.assertRaisesRegex(ValueError, 'metadata changed'):
            core.verified_training(folder, protocol)

    def test_initialization_receipt_canonicalization_survives_json_roundtrip(self):
        # Execute the production receipt-only assignment, not the 2GB model
        # constructor, to catch tuple/list identity regressions on resume.
        function = ast.parse(inspect.getsource(core.initialize)).body[0]
        assignments = [n for n in function.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'receipt' for t in n.targets)
            and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr == 'loads']
        self.assertEqual(len(assignments), 1, 'initialize must JSON-canonicalize loader receipts')
        receipt = dict(pretrained_loader=dict(shape_mismatches={'embedding': ((1001, 32), (4, 32))}),
                       initial_state_sha256='fixture')
        namespace = dict(json=json, receipt=receipt)
        exec(compile(ast.Module(body=assignments, type_ignores=[]), '<production receipt normalization>', 'exec'), namespace)
        normalized = namespace['receipt']
        self.assertNotEqual(normalized, receipt)
        self.assertEqual(normalized, json.loads(json.dumps(normalized)))
        metadata = dict(signature='fixture', protocol={'initialization': normalized})
        core.atomic_json(self.folder/'metadata.json', metadata)
        self.assertEqual(metadata, json.loads((self.folder/'metadata.json').read_text()))

    def test_eval_assets_receipt_changes_when_external_asset_changes(self):
        root = self.folder/'assets'
        root.mkdir()
        vae = root/'pretrained/vae'
        vae.mkdir(parents=True)
        (vae/'config.json').write_text('{}', encoding='utf-8')
        (vae/'diffusion_pytorch_model.safetensors').write_bytes(b'receipt-fixture-not-a-vae')
        (root/'config.yaml').write_text('vae:\n  pretrained: pretrained/vae\n', encoding='utf-8')
        (root/'reference.npz').write_bytes(b'receipt-fixture-only')
        (root/'graph.pb').write_bytes(b'receipt-fixture-only')
        options = dict(config='config.yaml', reference='reference.npz', graph='graph.pb')
        before = ev.inputs(root, options)[-1]
        (root/'graph.pb').write_bytes(b'changed')
        after = ev.inputs(root, options)[-1]
        self.assertNotEqual(before['graph'], after['graph'])
        self.assertEqual(before['vae'], after['vae'])

    def completed_eval_fixture(self):
        base = self.folder/'eval'
        base.mkdir()
        expected = dict(evaluation=dict(samples=1), fixture='synthetic receipt, not measured FID')
        sampling = base/'sampling_model.pt'
        core.save_torch(sampling, dict(model={'weight': torch.tensor([1.])}))
        sample_npz = base/'samples.npz'
        np.savez(sample_npz, np.zeros((1, 256, 256, 3), dtype=np.uint8))
        metrics = base/'metrics.json'
        core.atomic_json(metrics, dict(num_samples=1, fid=2., sfid=3., inception_score=4., fixture=True))
        done = dict(signature=core.signature(expected), protocol=expected,
            sampling_checkpoint=str(sampling), sampling_checkpoint_sha256=core.sha256(sampling),
            sample_npz=str(sample_npz), sample_info=ev._sample_info(sample_npz, 1),
            metrics=str(metrics), metrics_sha256=core.sha256(metrics))
        core.atomic_json(base/'DONE.json', done)
        return base, expected, done

    def test_completed_eval_receipt_rejects_metrics_and_contract_changes(self):
        base, expected, done = self.completed_eval_fixture()
        self.assertEqual(ev._verified_done(base, expected), done)
        with self.assertRaisesRegex(ValueError, 'contract changed'):
            ev._verified_done(base, dict(expected, changed=True))
        core.atomic_json(Path(done['metrics']), dict(fid=123.))
        with self.assertRaisesRegex(ValueError, 'metrics changed'):
            ev._verified_done(base, expected)

    def test_completed_eval_receipt_rejects_selected_weight_changes(self):
        base, expected, done = self.completed_eval_fixture()
        core.save_torch(Path(done['sampling_checkpoint']), dict(ema={'weight': torch.tensor([2.])}))
        with self.assertRaisesRegex(ValueError, 'sampling checkpoint changed'):
            ev._verified_done(base, expected)

    def test_sample_npz_rejects_wrong_shape_dtype_or_count(self):
        for shape, dtype in (((1, 256, 256, 3), np.float32), ((1, 8, 8, 3), np.uint8),
                              ((2, 256, 256, 3), np.uint8)):
            with self.subTest(shape=shape, dtype=dtype):
                path = self.folder/'bad.npz'
                np.savez(path, np.zeros(shape, dtype=dtype))
                with self.assertRaisesRegex(ValueError, 'Invalid ADM sample'):
                    ev._sample_info(path, 1)

    def test_run_protocol_refuses_unowned_outputs_and_drift(self):
        destination = self.folder/'run'
        destination.mkdir()
        cfg = dict(seed=0, steps=1000)
        run.check_cfg(destination, cfg)
        run.check_cfg(destination, cfg)
        with self.assertRaisesRegex(ValueError, 'changed'):
            run.check_cfg(destination, dict(cfg, steps=999))
        unowned = self.folder/'unowned'
        unowned.mkdir()
        (unowned/'unrelated.txt').write_text('must not overwrite', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Unowned nonempty'):
            run.check_cfg(unowned, cfg)
        with self.assertRaises(ValueError):
            ev._inside(self.folder/'outside', destination)


if __name__ == '__main__':
    unittest.main()
