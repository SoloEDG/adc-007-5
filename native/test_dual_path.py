import math
import unittest

from training import initialize, reference_step, samples
from pipeline import train_pipeline_step
from dual_path import (
    cancel_cross_to_main,
    dual_layout,
    dual_reference_step,
    hand_cancel_fixture,
    initialize_dual,
    train_dual_path_step,
    verify_dual_ledger,
)


class DualPathExactOracleTests(unittest.TestCase):
    def test_hand_cancel_fixture_is_exact_across_partitions(self):
        # tanh(0)=0: main logit +2, cross logit -2 meet at exactly 0; the
        # shared stage-0 backward must receive BOTH branch contributions.
        p, data, expected = hand_cancel_fixture()
        for size in (1, 2, 5):
            r = train_dual_path_step(p, data, size, lr=.25, cross_gate=1.0)
            self.assertEqual(r['loss'], expected['loss'])
            self.assertEqual(r['outputs'], expected['outputs'])
            self.assertEqual(r['gradients'], expected['gradients'])
            self.assertEqual(r['parameters'], expected['parameters_lr25'])
            self.assertEqual(r['gradient_contributions']['main'],
                             expected['grad_main'])
            self.assertEqual(r['gradient_contributions']['cross'],
                             expected['grad_cross'])
            self.assertEqual(r['sample_ids'], [0, 1])
            ledger = verify_dual_ledger(r, data, expect_cancel=True)
            self.assertTrue(ledger['all_ok'], ledger)
            entry = r['merge_ledger'][0]
            self.assertEqual((entry['main_logit'], entry['cross_logit_raw'],
                              entry['merge_value']),
                             (expected['main_logit'], expected['cross_logit'],
                              expected['merge_value']))
            # The cross branch adds -24 to W1 and -6 to b1 on top of the
            # main branch's -16 / -4; dropping it would give [16,4,...]-style
            # single-chain gradients instead of [-40,-10,...].
            self.assertEqual(r['gradients'][0], -40.0)
            self.assertEqual(r['gradients'][1], -10.0)

    def test_closed_gate_is_bitwise_the_proven_single_chain(self):
        p = initialize_dual(3, 5, seed=7)
        data = samples(11, 3, seed=9)
        base_len = 3 * 5 + 2 * 5 + 1
        main_p = {'inputs': 3, 'hidden': 5, 'values': p['values'][:base_len]}
        for size in (1, 3, 7, 11):
            dual = train_dual_path_step(p, data, size, lr=.03, cross_gate=0.0)
            chain = train_pipeline_step(main_p, data, size, lr=.03)
            self.assertEqual(dual['outputs'], chain['outputs'])
            self.assertEqual(dual['loss'], chain['loss'])
            self.assertEqual(dual['gradients'][:base_len], chain['gradients'])
            self.assertEqual(dual['parameters'][:base_len], chain['parameters'])
            # The closed cross layer contributes exactly nothing.
            self.assertTrue(all(v == 0.0 for v in
                                dual['gradient_contributions']['cross']))
            self.assertTrue(all(e['cross_contribution'] == 0.0
                               for e in dual['merge_ledger']))
            ledger = verify_dual_ledger(dual, data)
            self.assertTrue(ledger['all_ok'], ledger)
            self.assertTrue(ledger['closed_path_silent_ok'])
            # And it still agrees with the independent whole-batch reference.
            ref = reference_step(main_p, data, .03)
            self.assertAlmostEqual(dual['loss'], ref['loss'], places=13)
            for got, want in zip(dual['gradients'][:base_len], ref['gradients']):
                self.assertAlmostEqual(got, want, places=12)

    def test_initialize_main_prefix_matches_single_chain_initializer(self):
        dual = initialize_dual(8, 12, seed=7, cross_seed=11)
        main = initialize(8, 12, seed=7)
        self.assertEqual(dual['values'][:len(main['values'])], main['values'])
        self.assertEqual(len(dual['values']), dual_layout(8, 12)['total'])


class DualPathReferenceAndPartitionTests(unittest.TestCase):
    def test_open_path_matches_independent_whole_batch_reference(self):
        p = initialize_dual(3, 5, seed=7)
        data = samples(11, 3, seed=9)
        expected = dual_reference_step(p, data, .03, 1.0)
        for size in (1, 2, 3, 7, 11, 20):
            actual = train_dual_path_step(p, data, size, .03, 1.0)
            self.assertEqual(actual['sample_ids'], list(range(11)))
            self.assertEqual(sum(map(len, actual['microbatches'])), 11)
            self.assertAlmostEqual(actual['loss'], expected['loss'], places=13)
            for key in ('outputs', 'gradients', 'parameters'):
                for got, want in zip(actual[key], expected[key]):
                    self.assertAlmostEqual(got, want, places=12)
            for branch in ('main', 'cross'):
                for got, want in zip(actual['gradient_contributions'][branch],
                                     expected['gradient_contributions'][branch]):
                    self.assertAlmostEqual(got, want, places=12)
            ledger = verify_dual_ledger(actual, data)
            self.assertTrue(ledger['all_ok'], ledger)

    def test_single_sample_and_nondivisible_tail_accounting(self):
        p = initialize_dual(2, 3, seed=1)
        one = samples(1, 2, seed=1)
        r1 = train_dual_path_step(p, one, 1, .01, 1.0)
        ref1 = dual_reference_step(p, one, .01, 1.0)
        self.assertEqual(r1['microbatches'], [[one[0][0]]])
        self.assertAlmostEqual(r1['loss'], ref1['loss'], places=12)
        self.assertTrue(verify_dual_ledger(r1, one)['all_ok'])

        data = samples(11, 3, seed=9)
        for size, tail in ((3, 2), (7, 4), (5, 1), (20, 11)):
            r = train_dual_path_step(initialize_dual(3, 5, 7), data, size, .03, 1.0)
            chunks = r['microbatches']
            self.assertEqual(len(chunks), math.ceil(11 / size) if size < 11 else 1)
            self.assertEqual(len(chunks[-1]), tail)
            self.assertEqual([sid for chunk in chunks for sid in chunk],
                             list(range(11)))
            self.assertEqual(len(r['merge_ledger']), 11)

    def test_segmentation_changes_identity_outputs_and_gradients(self):
        p = initialize_dual(4, 6, seed=13)
        data = samples(23, 4, seed=17)
        whole = train_dual_path_step(p, data, 23, .03, 1.0)
        whole_by_id = dict(zip(whole['sample_ids'], whole['outputs']))
        for size in (1, 2, 5, 7, 11, 30):
            r = train_dual_path_step(p, data, size, .03, 1.0)
            self.assertEqual(r['sample_ids'], [row[0] for row in data])
            flat = [sid for chunk in r['microbatches'] for sid in chunk]
            self.assertEqual(sorted(flat), sorted(r['sample_ids']))
            self.assertEqual(len(set(flat)), len(flat))  # no duplicate counting
            by_id = dict(zip(r['sample_ids'], r['outputs']))
            for sid, out in by_id.items():
                self.assertAlmostEqual(out, whole_by_id[sid], places=12)
            for got, want in zip(r['gradients'], whole['gradients']):
                self.assertAlmostEqual(got, want, places=12)
            self.assertLessEqual(r['max_inflight_microbatches'], 2)
            self.assertLessEqual(r['max_inflight_samples'], 2 * size)
            self.assertTrue(verify_dual_ledger(r, data)['all_ok'])

    def test_large_nondivisible_tail_never_grows_inflight_or_miscounts(self):
        p = initialize_dual(8, 12, seed=7)
        data = samples(500, 8, seed=9)  # 500 = 64*7 + 52
        r = train_dual_path_step(p, data, 64, .03, 1.0)
        ref = dual_reference_step(p, data, .03, 1.0)
        self.assertEqual(len(r['microbatches']), 8)
        self.assertEqual(len(r['microbatches'][-1]), 52)
        self.assertEqual(sum(map(len, r['microbatches'])), 500)
        self.assertEqual(r['max_inflight_microbatches'], 2)
        self.assertEqual(r['max_inflight_samples'], 128)
        self.assertLess(max(abs(a - b) for a, b in zip(r['gradients'], ref['gradients'])),
                        1e-12)
        self.assertTrue(verify_dual_ledger(r, data)['all_ok'])

    def test_mirror_cancellation_reconciles_the_meeting_books(self):
        p = initialize_dual(8, 12, seed=7)
        data = samples(11, 8, seed=9)
        pc = cancel_cross_to_main(p)
        layout = dual_layout(8, 12)
        h = 12
        r = train_dual_path_step(pc, data, 3, .03, 1.0)
        ref = dual_reference_step(pc, data, .03, 1.0)
        ledger = verify_dual_ledger(r, data, expect_cancel=True)
        self.assertTrue(ledger['all_ok'], ledger)
        self.assertEqual(ledger['cancel_merge_max_abs'], 0.0)
        # Every sample's two branch logits are exact sign flips at the meeting.
        for e in r['merge_ledger']:
            self.assertEqual(e['main_logit'] + e['cross_logit_raw'], 0.0)
            self.assertEqual(e['merge_value'], 0.0)
        self.assertEqual(r['outputs'], [0.0] * 11)
        # Shared stage-0 gradients from the two branches cancel exactly...
        gm, gc = r['gradient_contributions']['main'], r['gradient_contributions']['cross']
        self.assertTrue(all(r['gradients'][i] == 0.0 for i in range(layout['W2'])))
        self.assertTrue(all(gm[i] == -gc[i] for i in range(layout['W2'])))
        # ...while the head contributions reinforce (same a, same upstream dy).
        self.assertEqual(gc[layout['WC']:layout['WC'] + h],
                         gm[layout['W2']:layout['W2'] + h])
        self.assertEqual(gc[layout['bc']], gm[layout['b2']])
        for key in ('outputs', 'gradients', 'parameters'):
            self.assertLess(max(abs(a - b) for a, b in zip(r[key], ref[key])), 1e-12)

    def test_gradient_finite_difference_covers_every_dual_parameter(self):
        p = initialize_dual(2, 3, seed=2)
        data = samples(4, 2, seed=1)
        grad = train_dual_path_step(p, data, 3, lr=0.0, cross_gate=1.0)['gradients']
        for i in range(len(p['values'])):
            plus = {**p, 'values': p['values'].copy()}
            minus = {**p, 'values': p['values'].copy()}
            plus['values'][i] += 1e-6
            minus['values'][i] -= 1e-6
            numeric = ((dual_reference_step(plus, data, 0.0, 1.0)['loss']
                        - dual_reference_step(minus, data, 0.0, 1.0)['loss']) / 2e-6)
            self.assertAlmostEqual(grad[i], numeric, places=8, msg=f'param {i}')
        # With the cross path closed, cross parameters have exactly zero
        # analytic and finite-difference gradient.
        closed = train_dual_path_step(p, data, 3, 0.0, 0.0)
        wc = dual_layout(2, 3)['WC']
        self.assertEqual(closed['gradients'][wc], 0.0)
        plus = {**p, 'values': p['values'].copy()}
        plus['values'][wc] += 1e-6
        numeric = (dual_reference_step(plus, data, 0.0, 0.0)['loss']
                   - dual_reference_step(p, data, 0.0, 0.0)['loss']) / 1e-6
        self.assertEqual(numeric, 0.0)

    def test_twenty_updates_stay_aligned_and_reorder_is_identity(self):
        p = initialize_dual(3, 5, seed=7)
        data = samples(17, 3, seed=9)
        reference = p
        pipeline = p
        for _ in range(20):
            actual = train_dual_path_step(pipeline, data, 4, .03, 1.0)
            expected = dual_reference_step(reference, data, .03, 1.0)
            for got, want in zip(actual['parameters'], expected['parameters']):
                self.assertAlmostEqual(got, want, places=12)
            reference = {**reference, 'values': expected['parameters']}
            pipeline = {**pipeline, 'values': actual['parameters']}
        a = train_dual_path_step(p, data, 4, 0.0, 1.0)
        b = train_dual_path_step(p, list(reversed(data)), 3, 0.0, 1.0)
        self.assertEqual(dict(zip(a['sample_ids'], a['outputs'])),
                         dict(zip(b['sample_ids'], b['outputs'])))
        for x, y in zip(a['gradients'], b['gradients']):
            self.assertAlmostEqual(x, y, places=12)

    def test_does_not_mutate_input_parameters(self):
        p = initialize_dual(3, 4, seed=5)
        before = p['values'].copy()
        data = samples(7, 3, seed=2)
        train_dual_path_step(p, data, 2, .05, 1.0)
        self.assertEqual(p['values'], before)


class DualPathTraceAndValidationTests(unittest.TestCase):
    def test_events_share_one_parameter_version_and_keep_stage_order(self):
        p, data, _ = hand_cancel_fixture()
        r = train_dual_path_step(p, data, microbatch=1, lr=.25, cross_gate=1.0)
        events = r['events']
        self.assertEqual(len(events), 16)  # 2 chunks * 8 trace markers
        self.assertEqual({e['parameter_version'] for e in events}, {0})
        self.assertEqual({e['path'] for e in events},
                         {'shared', 'main', 'cross', 'merge'})
        self.assertTrue(all({'microbatch', 'stage', 'phase'} <= set(e) for e in events))
        # Cross-batch interleaving: MB1 stage-0 forward is issued before MB0
        # stage-0 backward completes the previous slot.
        mb1_s0_fwd = next(i for i, e in enumerate(events)
                          if e['microbatch'] == 1 and e['path'] == 'shared'
                          and e['phase'] == 'forward')
        mb0_s0_bwd = next(i for i, e in enumerate(events)
                          if e['microbatch'] == 0 and e['path'] == 'shared'
                          and e['phase'] == 'backward')
        self.assertLess(mb1_s0_fwd, mb0_s0_bwd)
        self.assertEqual(r['max_inflight_microbatches'], 2)
        self.assertEqual(r['parameter_version'], 0)
        self.assertEqual(r['update_step'], 0)

    def test_ledger_verifier_detects_tampered_meeting(self):
        p = initialize_dual(3, 5, seed=7)
        data = samples(11, 3, seed=9)
        r = train_dual_path_step(p, data, 4, .03, 1.0)
        self.assertTrue(verify_dual_ledger(r, data)['all_ok'])
        r['merge_ledger'][0]['main_logit'] += 1.0
        bad = verify_dual_ledger(r, data)
        self.assertFalse(bad['forward_ledger_ok'])
        self.assertFalse(bad['all_ok'])
        r2 = train_dual_path_step(p, data, 4, .03, 1.0)
        r2['gradients'][0] += 1.0
        self.assertFalse(verify_dual_ledger(r2, data)['gradient_additivity_ok'])

    def test_invalid_arguments_and_data_are_rejected_before_work(self):
        p = initialize_dual(2, 3, seed=1)
        data = samples(2, 2, seed=1)
        for size in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                train_dual_path_step(p, data, size, .01, 1.0)
        for gate in (float('nan'), float('inf'), -float('inf'), 'on', True):
            with self.assertRaises(ValueError):
                train_dual_path_step(p, data, 1, .01, gate)
        with self.assertRaises(ValueError):
            train_dual_path_step(p, data, 1, float('nan'), 1.0)
        with self.assertRaises(ValueError):
            initialize_dual(0, 3)
        bad_length = {'inputs': 2, 'hidden': 3, 'values': [0.0] * 10}
        with self.assertRaises(ValueError):
            train_dual_path_step(bad_length, data, 1, .01, 1.0)
        with self.assertRaises(ValueError):
            train_dual_path_step(p, [], 1, .01, 1.0)
        with self.assertRaises(ValueError):
            train_dual_path_step(p, data + data, 1, .01, 1.0)  # duplicate IDs
        with self.assertRaises(ValueError):
            train_dual_path_step(p, [(0, [1.0], 0.0)], 1, .01, 1.0)  # shape
        with self.assertRaises(ValueError):
            train_dual_path_step(p, [(0, [float('nan'), 0.0, 0.0], 0.0)], 1, .01, 1.0)
        with self.assertRaises(ValueError):
            dual_reference_step(p, data, .01, float('nan'))


if __name__ == '__main__':
    unittest.main()
