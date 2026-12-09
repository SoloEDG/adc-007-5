import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class DualPathBenchmarkTests(unittest.TestCase):
    def test_report_records_three_regimes_ledger_and_segmentation(self):
        script = Path(__file__).with_name('dual_path_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'dual-path.json'
            run = subprocess.run([
                sys.executable, str(script), '--samples', '11', '--microbatch', '3',
                '--repeat', '3', '--output', str(output),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            raw = output.read_text()
            report = json.loads(raw)
        # The snapshot is strict JSON: no NaN/Infinity tokens.
        self.assertNotIn('NaN', raw)
        self.assertNotIn('Infinity', raw)

        self.assertEqual(report['schema'], 2)
        self.assertEqual(report['kind'].split()[0], 'dual-path')
        self.assertEqual(report['workload']['samples'], 11)
        self.assertEqual(report['workload']['microbatch'], 3)
        self.assertEqual(set(report['regimes']), {'closed', 'open', 'cancel'})

        for name, regime in report['regimes'].items():
            self.assertEqual(len(regime['measurement']['wall_ms']), 3)
            self.assertGreater(regime['measurement']['python_traced_peak_bytes'], 0)
            self.assertLessEqual(
                max(regime['reference_max_abs_error'].values()), 1e-12, name)
            self.assertLessEqual(
                max(regime['branch_reference_max_abs_error'].values()), 1e-12, name)
            self.assertTrue(regime['ledger_checks']['all_ok'], name)
            self.assertEqual({e['parameter_version'] for e in regime['events']}, {0})
            # Every sample has a meeting ledger entry with both branch values.
            self.assertEqual(len(regime['merge_ledger']), 11)
            for entry in regime['merge_ledger']:
                self.assertIn('main_logit', entry)
                self.assertIn('cross_logit_raw', entry)
                self.assertIn('merge_value', entry)

        closed = report['regimes']['closed']
        self.assertTrue(closed['single_chain_pipeline_bitwise_match'])
        self.assertLessEqual(
            max(closed['single_chain_reference_max_abs_error'].values()), 1e-12)
        self.assertEqual(closed['ledger_checks']['cross_branch_max_abs'], 0.0)

        cancel = report['regimes']['cancel']
        self.assertEqual(cancel['ledger_checks']['cancel_merge_max_abs'], 0.0)
        self.assertTrue(cancel['ledger_checks']['cancel_ok'])

        seg = report['segmentation']
        self.assertTrue(seg['all_ok'])
        self.assertEqual([run['microbatch'] for run in seg['runs']], [1, 2, 3, 7, 11, 20])
        for run in seg['runs']:
            self.assertTrue(run['accepted'])
            self.assertEqual(run['covered_samples'], 11)
            self.assertLessEqual(run['max_inflight_microbatches'], 2)
            self.assertLessEqual(max(run['reference_max_abs_error'].values()), 1e-12)
            self.assertLessEqual(max(run['invariance_vs_whole_batch_max_abs'].values()), 1e-12)

        tail = report['tail_stress']
        self.assertTrue(tail['all_ok'])
        self.assertEqual(tail['samples'], 1025)
        self.assertEqual(tail['tail_size'], 1)
        self.assertLessEqual(max(tail['reference_max_abs_error'].values()), 1e-12)

        self.assertIn('dual_path.py', report['source_sha256'])
        self.assertIn('dual_path_benchmark.py', report['source_sha256'])
        self.assertIn('training.py', report['source_sha256'])

    def test_benchmark_rejects_bad_arguments(self):
        script = Path(__file__).with_name('dual_path_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            run = subprocess.run([
                sys.executable, str(script), '--samples', '0',
                '--output', str(Path(temp) / 'x.json'),
            ], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)


if __name__ == '__main__':
    unittest.main()
