"""Read-only strength diagnostics on actual tiny 12-block official SiT models.

These tests exercise forwards/backwards and Adam history, not Places365 FID.
The fixture has only one real FM update; its Adam counter is not a claim of
having trained a mature network.
"""
from __future__ import annotations

import copy
import random
import unittest
from unittest import mock

import numpy as np
import torch

from experiments.sra_aux_strength import core
from experiments.sra_official_pilot import core as base


class AuxiliaryStrengthCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        base.seed_all(211)
        self.model = base.make_model('cpu', hidden=16, size=4, classes=3, heads=2, depth=12)
        with torch.no_grad():
            for block in self.model.blocks:
                block.adaLN_modulation[-1].weight.normal_(std=.03)
                block.adaLN_modulation[-1].bias.normal_(std=.03)
            self.model.final_layer.linear.weight.normal_(std=.03)
        head = list(self.model.ap_head.parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in self.model.parameters() if p.requires_grad and id(p) not in head_ids]
        self.opt = torch.optim.AdamW([dict(params=backbone, lr=2e-5), dict(params=head, lr=1e-4)],
            betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False)
        self.update = self.batch(17)
        self.probe = self.batch(29)
        # Give the backbone real Adam moments while the newly attached head
        # correctly has none; the diagnostic must not rebuild this history.
        self.model.train()
        batch = self.update
        sigma = batch['sigma'].reshape(-1, 1, 1, 1)
        velocity = base.ReferenceClock(self.model)(
            (1-sigma)*batch['x']+sigma*batch['noise'], batch['sigma'], batch['y'], ad=3)[0]
        (velocity-(batch['noise']-batch['x'])).square().mean().backward()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.teacher = copy.deepcopy(self.model).eval().requires_grad_(False)

    @staticmethod
    def batch(seed):
        rng = torch.Generator().manual_seed(seed)
        sigma = torch.tensor([.125, .375, .625, .875])
        return dict(x=torch.randn(4, 4, 4, 4, generator=rng),
                    y=torch.tensor([0, 1, 2, 0]), sigma=sigma,
                    teacher_u=torch.full_like(sigma, .625), teacher_sigma=sigma-.125,
                    noise=torch.randn(4, 4, 4, 4, generator=rng),
                    drop_mask=torch.tensor([False, True, False, True]))

    @staticmethod
    def split(batch, size=2):
        return [{name:value[start:start+size].clone() for name,value in batch.items()}
                for start in range(0, len(batch['x']), size)]

    def equal(self, left, right):
        if torch.is_tensor(left):
            self.assertTrue(torch.is_tensor(right))
            self.assertTrue(torch.equal(left, right), 'tensor mismatch')
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(type(left), type(right))
            self.assertEqual(len(left), len(right))
            for a,b in zip(left, right):
                self.equal(a,b)
        else:
            self.assertEqual(left, right)

    def snapshot(self):
        return copy.deepcopy(dict(
            student=self.model.state_dict(), teacher=self.teacher.state_dict(), optimizer=self.opt.state_dict(),
            modes={name:module.training for name,module in self.model.named_modules()},
            teacher_modes={name:module.training for name,module in self.teacher.named_modules()},
            grads={name:p.grad for name,p in self.model.named_parameters()},
            teacher_grads={name:p.grad for name,p in self.teacher.named_parameters()},
            requires={name:p.requires_grad for name,p in self.model.named_parameters()},
            teacher_requires={name:p.requires_grad for name,p in self.teacher.named_parameters()},
            python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
            label_forward_instance=self.model.y_embedder.__dict__.get('forward')))

    def official_losses(self, batch):
        criterion = base.upstream()[0].SRALoss(prediction='v', path_type='linear', weighting='uniform',
            block_out_s=3, block_out_t=8, t_max=.2, loss_type='cos')
        sigma = batch['sigma'].reshape(-1,1,1,1)
        label_uniform = torch.where(batch['drop_mask'], .01, .9)
        actual_rand = torch.rand

        def fixed_rand(*args, **kwargs):
            shape = args[0] if isinstance(args[0], tuple) else tuple(args)
            if shape == tuple(sigma.shape):
                return sigma.clone()
            if shape == (len(batch['y']),):
                return label_uniform.clone().to(kwargs.get('device', 'cpu'))
            return actual_rand(*args, **kwargs)

        with mock.patch('torch.rand', side_effect=fixed_rand), \
                mock.patch('torch.rand_like', return_value=torch.full_like(sigma, .625)), \
                mock.patch('torch.randn_like', return_value=batch['noise'].clone()):
            fm, aux = criterion(base.ReferenceClock(self.model), batch['x'],
                                base.ReferenceClock(self.teacher), batch['y'])
        return fm.mean(), aux.mean()

    def test_paired_losses_match_unchanged_official_cosine_values_and_gradients(self):
        self.model.train()
        expected_fm, expected_aux = self.official_losses(self.update)
        params = [p for p in self.model.parameters() if p.requires_grad]
        expected_fm_grad = torch.autograd.grad(expected_fm, params, retain_graph=True, allow_unused=True)
        expected_aux_grad = torch.autograd.grad(expected_aux, params, allow_unused=True)
        fm, aux = core.paired_losses(self.model, self.teacher, self.update)
        torch.testing.assert_close(fm, expected_fm, rtol=0, atol=0)
        torch.testing.assert_close(aux, expected_aux, rtol=0, atol=0)
        got_fm = torch.autograd.grad(fm, params, retain_graph=True, allow_unused=True)
        got_aux = torch.autograd.grad(aux, params, allow_unused=True)
        for got, expected in zip(got_fm+got_aux, expected_fm_grad+expected_aux_grad):
            if expected is None:
                self.assertIsNone(got)
            else:
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
        self.assertNotIn('forward', self.model.y_embedder.__dict__)

    def test_global_accumulation_matches_unsplit_batch_and_preserves_unused_paths(self):
        self.model.train()
        names, fm, aux, losses = core.accumulate_gradients(self.model, self.teacher, [self.update])
        names2, fm2, aux2, losses2 = core.accumulate_gradients(
            self.model, self.teacher, self.split(self.update))
        self.assertEqual(tuple(names), tuple(names2))
        for left,right in zip(fm+aux, fm2+aux2):
            if left is None:
                self.assertIsNone(right)
            else:
                torch.testing.assert_close(left, right, rtol=1e-4, atol=2e-7)
        self.assertAlmostEqual(losses['fm'], losses2['fm'], places=6)
        self.assertAlmostEqual(losses['alignment'], losses2['alignment'], places=6)
        early_aux_energy = 0.
        for name, gf, ga in zip(names, fm, aux):
            if name.startswith('ap_head.'):
                self.assertIsNone(gf)
                self.assertIsNotNone(ga)
            elif name.startswith('blocks.') and int(name.split('.')[1]) >= 3 or name.startswith('final_layer.'):
                self.assertIsNone(ga)
            elif ga is not None:
                early_aux_energy += float(ga.square().sum())
        self.assertGreater(early_aux_energy, 0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))

    def test_gradient_reports_scale_strength_and_keep_undefined_ratios_null(self):
        self.model.train()
        names, fm, aux, _ = core.accumulate_gradients(self.model, self.teacher, self.split(self.update))
        report = core.gradient_reports(names, fm, aux)
        self.assertEqual(set(report), {'0', '0.2', '0.5'})
        for coefficient in core.LAMBDAS:
            key = format(coefficient, 'g')
            self.assertIn('early_shared', report[key])
            early = report[key]['early_shared']
            self.assertGreater(early['fm_norm'], 0)
            self.assertGreater(early['aux_norm'], 0)
            self.assertAlmostEqual(early['weighted_aux_norm'], coefficient*early['aux_norm'], places=12)
            self.assertAlmostEqual(early['aux_to_fm_norm_ratio'],
                                   coefficient*early['aux_norm']/early['fm_norm'], places=12)
            self.assertIsNone(report[key]['projector']['aux_to_fm_norm_ratio'])
            self.assertIsNone(report[key]['projector']['cosine_fm_aux_unweighted'])
            self.assertEqual(report[key]['late_backbone']['aux_norm'], 0)
            self.assertEqual(report[key]['late_backbone']['weighted_aux_norm'], 0)
        self.assertAlmostEqual(report['0.5']['early_shared']['aux_to_fm_norm_ratio'],
                               2.5*report['0.2']['early_shared']['aux_to_fm_norm_ratio'], places=12)
        # These must be the norm of the accumulated vectors, not an average
        # of separate microbatch gradient norms/cosines.
        ids = [i for i,name in enumerate(names)
               if not name.startswith('ap_head.') and not name.startswith('final_layer.')
               and (not name.startswith('blocks.') or int(name.split('.')[1]) < 3)]
        expected_dot = sum(float((fm[i].double()*aux[i].double()).sum())
                           for i in ids if fm[i] is not None and aux[i] is not None)
        early = report['0.5']['early_shared']
        self.assertAlmostEqual(early['cosine_fm_aux_unweighted'],
                               expected_dot/(early['fm_norm']*early['aux_norm']), places=10)

    def test_gradient_report_detects_opposition_and_does_not_mix_head_with_backbone(self):
        names = ('blocks.0.test', 'blocks.3.test', 'ap_head.test')
        gf = [torch.tensor([1., 0.]), torch.tensor([0., 2.]), None]
        ga = [torch.tensor([-2., 0.]), None, torch.tensor([1000.])]
        result = core.gradient_reports(names, gf, ga)
        early = result['0.5']['early_shared']
        self.assertEqual(early['cosine_fm_aux_unweighted'], -1)
        self.assertEqual(early['aux_to_fm_norm_ratio'], 1)
        self.assertEqual(early['aux_parallel_to_fm_ratio'], -1)
        self.assertEqual(early['combined_norm'], 0)
        self.assertEqual(result['0']['early_shared']['combined_norm'], 1)
        # A huge head-only gradient must not inflate the backbone strength.
        self.assertEqual(result['0.5']['backbone_all']['aux_norm'], 2)
        self.assertEqual(result['0.5']['projector']['aux_norm'], 1000)
        self.assertIsNone(result['0.5']['projector']['aux_to_fm_norm_ratio'])

    def test_diagnose_runs_end_to_end_and_exactly_restores_model_teacher_adam_rng_modes(self):
        self.model.eval()
        self.model.blocks[4].train()
        first_parameter = next(p for p in self.model.parameters() if p.requires_grad)
        first_parameter.grad = torch.full_like(first_parameter, .123)
        next(self.teacher.parameters()).requires_grad_(True)
        before = self.snapshot()
        result = core.diagnose(self.model, self.teacher, self.opt,
                               self.split(self.update), self.split(self.probe))
        self.equal(before, self.snapshot())
        for field in ('restored', 'teacher_unchanged', 'optimizer_restored', 'rng_restored'):
            self.assertIs(result['sanity'][field], True)
        self.assertEqual(set(result['shadow']), {'0', '0.2', '0.5'})
        self.assertIn('gradients', result)
        self.assertGreater(result['losses']['fm'], 0)
        self.assertGreater(result['losses']['alignment'], 0)
        self.assertNotIn('forward', self.model.y_embedder.__dict__)

    def test_shadow_matches_direct_historical_adam_and_independent_probe(self):
        self.model.train()
        names, fm, aux, _ = core.accumulate_gradients(self.model, self.teacher, self.split(self.update))
        original_model = copy.deepcopy(self.model.state_dict())
        original_optimizer = copy.deepcopy(self.opt.state_dict())
        expected = {}
        for coefficient in core.LAMBDAS:
            self.model.load_state_dict(original_model)
            self.opt.load_state_dict(copy.deepcopy(original_optimizer))
            self.opt.zero_grad(set_to_none=True)
            named = dict(self.model.named_parameters())
            for name, gf, ga in zip(names, fm, aux):
                grad = None if gf is None else gf.detach().clone()
                if coefficient and ga is not None:
                    grad = coefficient*ga if grad is None else grad+coefficient*ga
                named[name].grad = grad
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.opt.step()
            with torch.no_grad():
                probe_fm = sum(float(core.paired_losses(self.model, self.teacher, part)[0])*len(part['x'])
                               for part in self.split(self.probe))/len(self.probe['x'])
            expected[format(coefficient, 'g')] = dict(probe_fm=probe_fm, preclip_grad_norm=float(norm))
        self.model.load_state_dict(original_model)
        self.opt.load_state_dict(copy.deepcopy(original_optimizer))
        self.opt.zero_grad(set_to_none=True)
        result = core.diagnose(self.model, self.teacher, self.opt, self.split(self.update), self.split(self.probe))
        for coefficient, values in expected.items():
            self.assertAlmostEqual(result['shadow'][coefficient]['probe_fm'], values['probe_fm'], places=10)
            self.assertAlmostEqual(result['shadow'][coefficient]['preclip_grad_norm'],
                                   values['preclip_grad_norm'], places=10)

    def test_zero_lambda_does_not_advance_head_adam_even_with_existing_history(self):
        self.model.train()
        fm, aux = core.paired_losses(self.model, self.teacher, self.update)
        (fm+.2*aux).backward()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        head = list(self.model.ap_head.parameters())
        self.assertTrue(all(p in self.opt.state for p in head))
        before_steps = [float(self.opt.state[p]['step']) for p in head]
        original_step = torch.optim.AdamW.step
        steps = []

        def observed_step(optimizer, *args, **kwargs):
            if optimizer is self.opt:
                before = [float(optimizer.state[p]['step']) for p in head]
                gradient_absent = all(p.grad is None for p in head)
                value = original_step(optimizer, *args, **kwargs)
                after = [float(optimizer.state[p]['step']) for p in head]
                steps.append((before, after, gradient_absent))
                return value
            return original_step(optimizer, *args, **kwargs)

        before = self.snapshot()
        with mock.patch.object(torch.optim.AdamW, 'step', new=observed_step):
            core.diagnose(self.model, self.teacher, self.opt, self.split(self.update), self.split(self.probe))
        self.equal(before, self.snapshot())
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps[0], (before_steps, before_steps, True))
        for initial, final, absent in steps[1:]:
            self.assertEqual(initial, before_steps)
            self.assertEqual(final, [v+1 for v in before_steps])
            self.assertIs(absent, False)

    def test_alias_student_teacher_is_rejected_without_mutating_state(self):
        before = self.snapshot()
        with self.assertRaises((ValueError, RuntimeError)):
            core.diagnose(self.model, self.model, self.opt, [self.update], [self.probe])
        self.equal(before, self.snapshot())

    def test_diagnose_is_repeatable_from_exact_same_state(self):
        before = self.snapshot()
        first = core.diagnose(self.model, self.teacher, self.opt, [self.update], [self.probe])
        second = core.diagnose(self.model, self.teacher, self.opt, [self.update], [self.probe])
        self.equal(first, second)
        self.equal(before, self.snapshot())

    def test_paired_losses_restores_label_method_when_forward_raises(self):
        original = self.model.y_embedder.forward
        with mock.patch.object(self.model.blocks[0], 'forward', side_effect=RuntimeError('injected forward fault')):
            with self.assertRaisesRegex(RuntimeError, 'injected forward fault'):
                core.paired_losses(self.model, self.teacher, self.update)
        self.assertNotIn('forward', self.model.y_embedder.__dict__)
        self.assertEqual(self.model.y_embedder.forward, original)

    def test_diagnose_exception_restores_source_state_and_optimizer(self):
        before = self.snapshot()
        with mock.patch.object(core, 'paired_losses', side_effect=RuntimeError('injected diagnostic fault')):
            with self.assertRaisesRegex(RuntimeError, 'injected diagnostic fault'):
                core.diagnose(self.model, self.teacher, self.opt, [self.update], [self.probe])
        self.equal(before, self.snapshot())
        self.assertNotIn('forward', self.model.y_embedder.__dict__)

    def test_exception_after_shadow_adam_update_still_restores_everything(self):
        before = self.snapshot()
        actual_probe = core.probe_fm
        calls = []

        def fail_after_first_step(model, batches):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('probe fault after Adam already changed weights')
            return actual_probe(model, batches)

        with mock.patch.object(core, 'probe_fm', side_effect=fail_after_first_step):
            with self.assertRaisesRegex(RuntimeError, 'after Adam already changed'):
                core.diagnose(self.model, self.teacher, self.opt, self.split(self.update), self.split(self.probe))
        self.assertEqual(len(calls), 2)
        self.equal(before, self.snapshot())

    def test_accidental_teacher_update_is_detected_before_restore_not_hidden_by_it(self):
        before = self.snapshot()
        original_step = self.opt.step
        injected = []

        def step_with_fault(*args, **kwargs):
            value = original_step(*args, **kwargs)
            if not injected:
                with torch.no_grad():
                    self.teacher.final_layer.linear.weight.add_(.01)
                injected.append(True)
            return value

        # A diagnostic that merely compares the teacher after restoration
        # would incorrectly return teacher_unchanged=True and fail this test.
        with mock.patch.object(self.opt, 'step', side_effect=step_with_fault):
            with self.assertRaisesRegex(RuntimeError, 'Read-only diagnostic failed'):
                core.diagnose(self.model, self.teacher, self.opt, self.split(self.update), self.split(self.probe))
        self.assertEqual(injected, [True])
        self.equal(before, self.snapshot())

    def test_invalid_teacher_pair_is_rejected_and_restored(self):
        malformed = copy.deepcopy(self.update)
        malformed['teacher_u'].fill_(0.)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'paired rule'):
            core.diagnose(self.model, self.teacher, self.opt, [malformed], [self.probe])
        self.equal(before, self.snapshot())


if __name__ == '__main__':
    unittest.main()
