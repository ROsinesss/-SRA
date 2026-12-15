import unittest
from unittest.mock import patch
import torch
from experiments.sra_numeric_parity import parity as p
from experiments.sra_numeric_parity_v2 import diagnostics as d


class ParityV2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_error_statistics_do_not_weaken_original_verdict(self):
        c = d.DetailedChecks()
        a = torch.tensor([100., 0.])
        b = torch.tensor([100., 3e-6])
        self.assertFalse(c.tensor('features.h2', a, b))
        row = c.rows[0]
        self.assertEqual(row['failed_elements'], 1)
        self.assertEqual(row['elements'], 2)
        self.assertEqual(row['worst_element']['flat_index'], 1)
        self.assertEqual(c.result()['categories']['features']['failed'], 1)
        self.assertLess(row['relative_l2'], 1e-7)

    def test_clock_arithmetic_matches_oracle_exactly_and_covers_boundaries(self):
        fixture = p.fixtures('cpu', 8)[0]
        x, noise, sigma, u = (fixture[k] for k in ('x', 'noise', 'sigma', 'uniform'))
        xt, r, tx, tr = d.paired_noise_clock_inputs(x, noise, sigma, u)
        s = sigma.reshape(-1, 1, 1, 1)
        st = (s-.2*u.reshape_as(s)).clamp(0, 1)
        for a, b in ((xt, (1-s)*x+s*noise), (r, (1-s).flatten()),
                     (tx, (1-st)*x+st*noise), (tr, (1-st).flatten())):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(float(tr[0]), 1.)

    def test_full_size_fixture_covers_all_four_noise_times(self):
        panel = d.covered_fixtures('cpu', 8, batch=2, accum=2)
        self.assertEqual(torch.cat([f['sigma'] for f in panel]).tolist(), [.015625, .25, .625, .9375])

    def test_frequency_shim_is_instance_local_and_reversible(self):
        _, sit, _, _ = p.upstream()
        ro, ot, local, lt, head, _ = p.build_pair(sit, 'cpu')
        original = local.t_embedder.timestep_embedding
        teacher_original = lt.t_embedder.timestep_embedding
        with d.official_frequency(local, sit, True):
            self.assertIs(local.t_embedder.timestep_embedding, sit.TimestepEmbedder.positional_embedding)
            self.assertIs(lt.t_embedder.timestep_embedding, teacher_original)
        self.assertIs(local.t_embedder.timestep_embedding, original)

    def test_compatible_real_paths_and_negative_controls(self):
        for recipe in (dict(name='official', lr=1e-4, clip=1.), dict(name='legacy', lr=2e-5, clip=None)):
            result = d.run_compatible_case(recipe=recipe, negative_controls=recipe['name']=='official')
            self.assertEqual(result['status'], 'MATCH', result)
            self.assertEqual(len(result['rounds']), 2)
            self.assertTrue(all(c['detected'] for c in result['negative_controls']))
            self.assertEqual(result['ema_probe']['status'], 'MATCH')

    def test_forward_ablation_traces_all_layers_without_parameter_updates(self):
        result = d.diagnose(False, 'cpu')
        self.assertEqual(len(result['variants']), 4)
        for variant in result['variants']:
            self.assertEqual(len(variant['microbatches']), 2)
            for micro in variant['microbatches']:
                names = [r['name'] for r in micro['student']['stages']]
                self.assertIn('student.time_output', names)
                self.assertIn('student.h0', names)
                self.assertIn('student.h11', names)
                self.assertEqual(micro['losses']['status'], 'MATCH')
        compatible = result['variants'][-1]
        self.assertTrue(all(m['student']['status']=='MATCH' and m['teacher']['status']=='MATCH'
                            for m in compatible['microbatches']))


if __name__ == '__main__':
    unittest.main()
