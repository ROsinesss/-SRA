import copy
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

from scripts.places365_official_sit import frozen_teacher_1k as target
from scripts.places365_official_sit import run_frozen_teacher_1k as run


class FrozenTeacherTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_topk_exact_projection_whitening_and_raw_spectrum(self):
        q, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))
        eig = torch.tensor([20., 12., 8., 4., 2., 1., .2, .01], dtype=torch.float64)
        cov = (q*eig[None, :])@q.T
        stats, diag = target.fit_targets(cov*100, 100, 3)
        W, basis = stats['matrix'], stats['basis']
        torch.testing.assert_close(W@cov@W, basis@basis.T, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(W@q[:, 3:], torch.zeros(8, 5, dtype=torch.float64), atol=1e-12, rtol=0)
        self.assertAlmostEqual(diag['retained_variance_fraction'], float(eig[:3].sum()/eig.sum()))
        torch.testing.assert_close(stats['raw_scale'], (eig.sum()/8).sqrt())
        transform = target.FrozenTargets(stats)
        x = torch.randn(3, 5, 8, requires_grad=True)
        raw = transform(x, 'raw_h10')
        top = transform(x, 'top64_h10')
        torch.testing.assert_close(raw, (target.dynamics.center(x)/stats['raw_scale']).float())
        torch.testing.assert_close(top.mean(1), torch.zeros(3, 8), atol=1e-6, rtol=0)
        self.assertFalse(raw.requires_grad)
        self.assertFalse(any(p.requires_grad for p in transform.parameters()))

    def test_raw_scalar_cancels_in_cosine_and_topk_sign_invariant(self):
        x = torch.randn(2, 5, 8)
        p = torch.randn_like(x)
        c = target.dynamics.center(x).float()
        torch.testing.assert_close(torch.nn.functional.cosine_similarity(p, c, dim=-1),
            torch.nn.functional.cosine_similarity(p, c/17., dim=-1))
        q, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))
        e = torch.tensor([9., 8., 7., 6.], dtype=torch.float64)
        u = q[:, :4]
        flip = u*torch.tensor([-1., 1., -1., 1.])[None, :]
        torch.testing.assert_close((u*e.rsqrt())@u.T, (flip*e.rsqrt())@flip.T, atol=0, rtol=0)

    def test_covariance_fit_from_actual_spatial_centered_tokens(self):
        features = torch.randn(7, 16, 12)
        batches = features.split(3)
        cross = torch.zeros(12, 12, dtype=torch.float64)
        count = 0
        for batch in batches:
            d = target.dynamics.center(batch).flatten(0, 1)
            cross += d.T@d
            count += len(d)
        stats, _ = target.fit_targets(cross, count, 4)
        z = target.FrozenTargets(stats)(features, 'top64_h10').double().flatten(0, 1)
        torch.testing.assert_close(z.T@z/len(z), stats['basis']@stats['basis'].T, atol=1e-7, rtol=1e-6)

    def test_degenerate_and_invalid_sources_stop(self):
        with self.assertRaises(ValueError):
            target.fit_targets(torch.diag(torch.tensor([1., 0., 0.])), 10, 2)
        with self.assertRaises(ValueError):
            target.fit_targets(torch.eye(3), 10, 4)
        with self.assertRaises(ValueError):
            target.fit_targets(torch.eye(3), 1, 2)
        with self.assertRaises(ValueError):
            target.fit_targets(torch.diag(torch.tensor([1., 1., -1.])), 10, 2)
        ck = dict(step=50000, model={'x': torch.ones(1)}, args=SimpleNamespace(loss_type='baseline', num_classes=365))
        target.validate_teacher(ck)
        for bad in (dict(ck, step=52000), dict(ck, args={'loss_type': 'mcrr'}), dict(ck, model={})):
            with self.assertRaises(ValueError):
                target.validate_teacher(bad)

    def tiny_model(self):
        from models.dit import DiT
        return DiT(input_size=4, patch_size=2, in_channels=4, hidden_size=16, depth=12,
                   num_heads=4, num_classes=3, class_dropout_prob=.5, learn_sigma=True)

    def test_three_real_model_arms_matched_noise_labels_freeze_and_exact_resume(self):
        seed_model = self.tiny_model()
        # Mimic an already pretrained nonzero velocity head, not a no-op zero output.
        with torch.no_grad():
            seed_model.final_layer.linear.weight.normal_(std=.01)
        fixed = copy.deepcopy(seed_model).eval().requires_grad_(False)
        teacher_digest = run.frozen.tensor_digest(fixed.state_dict())
        with torch.no_grad():
            _, ht = run.guide.forward_features(fixed, torch.randn(8, 4, 4, 4), torch.ones(8)*.95, torch.arange(8)%3, (10,))
        centered = target.dynamics.center(ht[10]).flatten(0, 1)
        stats, _ = target.fit_targets(centered.T@centered, len(centered), 4)
        first_flow = []
        for arm in run.ARMS:
            model = copy.deepcopy(seed_model)
            head = run.guide.MultiObjective((6,), dim=16, target_dim=16, hidden=32)
            operators = target.FrozenTargets(stats)
            operator_digest = run.frozen.tensor_digest(operators.state_dict())
            opt = torch.optim.AdamW(list(model.parameters())+list(head.parameters()), lr=2e-5, weight_decay=0)
            self.assertEqual(len(opt.state), 0)  # teacher optimizer is not loaded
            sampler = run.base.legacy.ShuffledMemmapSampler(40, 0)
            torch.manual_seed(99)

            def step(number):
                model.train(); opt.zero_grad(); sampler.next_indices(4)
                x = torch.randn(4, 4, 4, 4); noise = torch.randn_like(x)
                t = torch.tensor([.02, .35, .8, .99]); y = torch.arange(4)%3
                seen = []
                handle = fixed.register_forward_pre_hook(lambda _m, args: seen.append(tuple(v.detach().clone() for v in args)))
                label_seen = []
                lh = model.y_embedder.embedding_table.register_forward_pre_hook(lambda _m, args: label_seen.append(args[0].detach().clone()))
                try:
                    fm, aux, diag = target.train_loss(model, head, fixed, operators, x, y, arm, t=t, noise=noise)
                finally:
                    handle.remove(); lh.remove()
                if number == 1:
                    first_flow.append(float(fm.detach()))
                if arm != 'baseline':
                    teacher_x, teacher_t, teacher_y = seen[0]
                    want_t = .9+.1*t
                    torch.testing.assert_close(teacher_t, want_t)
                    torch.testing.assert_close(teacher_x, (1-want_t[:, None, None, None])*noise+want_t[:, None, None, None]*x)
                    torch.testing.assert_close(teacher_y, label_seen[0], atol=0, rtol=0)
                    self.assertGreater(diag['target_norm_mean'], 0.)
                else:
                    self.assertEqual(seen, [])
                    self.assertEqual(float(aux), 0.)
                loss = fm+aux
                loss.backward()
                self.assertTrue(all(p.grad is None for p in fixed.parameters()))
                if arm != 'baseline':
                    self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in head.parameters()))
                    # Auxiliary gradient really reaches an early backbone weight.
                    self.assertTrue(model.x_embedder.proj.weight.grad.norm()>0)
                opt.step()
                self.assertTrue(torch.isfinite(loss))

            step(1); step(2)
            checkpoint = copy.deepcopy(run.frozen.pack_training(model, head, opt, sampler, 2, 'run', 'target'))
            step(3)
            expected = copy.deepcopy(model.state_dict())
            expected_head = copy.deepcopy(head.state_dict())
            self.assertEqual(run.frozen.restore_training(checkpoint, model, head, opt, sampler, 'run', 'target'), 2)
            step(3)
            for k, value in model.state_dict().items():
                torch.testing.assert_close(value, expected[k], atol=0, rtol=0)
            for k, value in head.state_dict().items():
                torch.testing.assert_close(value, expected_head[k], atol=0, rtol=0)
            self.assertEqual(run.frozen.tensor_digest(fixed.state_dict()), teacher_digest)
            self.assertEqual(run.frozen.tensor_digest(operators.state_dict()), operator_digest)
            with self.assertRaises(ValueError):
                run.frozen.restore_training(checkpoint, model, head, opt, sampler, 'run', 'changed-target')
        self.assertEqual(first_flow, [first_flow[0]]*3)

    def test_new_baseline_matches_legacy_flow_and_rng(self):
        model = self.tiny_model().train()
        head = run.guide.MultiObjective((6,), dim=16, target_dim=16, hidden=32)
        x = torch.randn(4, 4, 4, 4); y = torch.arange(4)%3
        state = run.base.legacy.capture_rng_state()
        flow, _ = run.serial.train_loss(model, head, None, x, y, None, 'baseline', 0)
        next_draw = torch.randn(10)
        run.base.legacy.restore_rng_state(state)
        current, _, _ = target.train_loss(model, head, None, None, x, y, 'baseline')
        torch.testing.assert_close(current, flow, rtol=0, atol=0)
        torch.testing.assert_close(torch.randn(10), next_draw, rtol=0, atol=0)

    def test_collection_repeat_and_protocol_guards(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(run, 'ROOT', Path(temp)):
            cfg = dict(smoke=False, steps=1000, sources={}, teacher_model_digest='teacher')
            shared = run.workflow_folder(cfg)
            run.anchored.own_protocol(shared, cfg)
            stats, diag = target.fit_targets(torch.eye(4), 10, 2)
            run.base.save(shared/'targets.pt', dict(signature=run.signature(cfg), teacher_digest='teacher', stats=stats))
            run.atomic_json(shared/'calibration.json', diag)
            run.atomic_json(shared/'targets.DONE.json', dict(signature=run.signature(cfg),
                files={n:run.sha256(shared/n) for n in ('targets.pt', 'calibration.json')}))
            for arm in run.ARMS:
                folder = run.run_folder(cfg, arm)
                run.anchored.own_protocol(folder, dict(shared=run.signature(cfg), arm=arm))
                train = folder/'train/full'; train.mkdir(parents=True)
                protocol = run.training_protocol(cfg, arm, shared)
                run.atomic_json(train/'metadata.json', dict(protocol=protocol, signature=run.signature(protocol), initial_model_digest='same'))
                run.atomic_json(train/'TRAIN_DONE.json', dict(signature=run.signature(protocol), files={'metadata.json':run.sha256(train/'metadata.json')}))

            def metrics(folder, _):
                return dict(fid=1., sfid=2., inception_score=3., num_samples=10000), dict(samples=10000, checkpoint=folder.name, train_signature=folder.name)

            with patch.object(run.anchored.previous.prior, 'metrics', side_effect=metrics):
                run.collect(cfg)
                archive = Path(temp)/'results'/(run.RUN+'_RESULTS.tar.gz')
                with tarfile.open(archive) as tar:
                    before = {n:tar.extractfile(n).read() for n in tar.getnames()}
                run.collect(cfg)
                with tarfile.open(archive) as tar:
                    after = {n:tar.extractfile(n).read() for n in tar.getnames()}
                self.assertEqual(before, after)
                self.assertNotIn('shared/SUMMARY.json', after)
                info = json.loads(after['SUMMARY.json'])
                self.assertEqual(info['deltas_vs_same_round_baseline']['raw_h10']['fid'], 0.)
                (shared/'calibration.json').write_text('{}')
                with self.assertRaises(ValueError):
                    run.collect(cfg)


if __name__ == '__main__':
    unittest.main()
