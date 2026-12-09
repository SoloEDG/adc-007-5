"""Three-regime evidence report for the dual-path (main + cross-layer) kernel.

Runs the same fixed workload under:

* ``closed``  : cross-layer gate = 0 (path off; must equal the single chain);
* ``open``    : cross-layer gate = 1 (both paths meet at the additive merge);
* ``cancel``  : cross head mirrors and negates the main head, so the two
                branch logits cancel exactly at the meeting point.

For every regime it records outputs, total and per-branch parameter
contributions, updated parameters, the per-sample merge ledger, wall-clock and
tracemalloc measurements, and max errors against an independent whole-batch
reference.  A fixed segmentation matrix (including non-divisible tail
batches) plus a 1025-sample / microbatch-64 tail-stress run prove that
re-partitioning never misses, double-counts or grows in-flight state.

The script exits non-zero (and writes no NaN/Infinity) when any numerical or
ledger acceptance bound is breached.
"""
import argparse
import hashlib
import json
import math
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

from dual_path import (
    cancel_cross_to_main,
    dual_layout,
    dual_reference_step,
    initialize_dual,
    train_dual_path_step,
    verify_dual_ledger,
)
from pipeline import train_pipeline_step
from training import initialize, reference_step, samples

ACCEPT_ATOL = 1e-12
SEG_SAMPLES = 11
SEG_SEED = 9
SEG_PARAM_SEED = 31
SEG_CROSS_SEED = 47
SEG_SIZES = (1, 2, 3, 7, 11, 20)
TAIL_SAMPLES = 1025
TAIL_MICROBATCH = 64


def measure(run, repeat):
    """Warm up once, time ``repeat`` runs, then separately trace allocations."""
    run()
    times = []
    result = None
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = run()
        times.append((time.perf_counter_ns() - start) / 1e6)
    peaks = []
    for _ in range(repeat):
        tracemalloc.start()
        run()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
    return result, {
        'wall_ms': times,
        'median_wall_ms': statistics.median(times),
        'python_traced_peak_samples_bytes': peaks,
        'python_traced_peak_bytes': max(peaks),
        'memory_scope': ('Python allocations of one train_dual_path_step '
                         'including returned trace and merge ledger; excludes '
                         'interpreter, input and initial parameters; measured '
                         'separately from wall clock'),
    }


def max_abs_error(a, b):
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def group_contribution_summary(p, result):
    """Per parameter group: total norm and the main/cross source split."""
    layout = dual_layout(p['inputs'], p['hidden'])
    gm = result['gradient_contributions']['main']
    gc = result['gradient_contributions']['cross']
    groups = []
    for group in result['parameter_groups']:
        sl = slice(group['start'], group['stop'])
        total = result['gradients'][sl]
        main_part = gm[sl]
        cross_part = gc[sl]
        groups.append({
            'group': group['name'],
            'path': group['path'],
            'count': group['stop'] - group['start'],
            'grad_total_max_abs': max((abs(v) for v in total), default=0.0),
            'grad_main_max_abs': max((abs(v) for v in main_part), default=0.0),
            'grad_cross_max_abs': max((abs(v) for v in cross_part), default=0.0),
            'grad_total_l2': math.sqrt(math.fsum(v * v for v in total)),
            'grad_main_l2': math.sqrt(math.fsum(v * v for v in main_part)),
            'grad_cross_l2': math.sqrt(math.fsum(v * v for v in cross_part)),
        })
    return groups


def run_regime(name, p_reg, data, microbatch, lr, gate, repeat, expect_cancel):
    def kernel():
        return train_dual_path_step(p_reg, data, microbatch, lr, gate)

    result, measurement = measure(kernel, repeat)
    reference = dual_reference_step(p_reg, data, lr, gate)
    errors = {key: max_abs_error(result[key], reference[key])
              for key in ('outputs', 'gradients', 'parameters')}
    branch_errors = {
        branch: max_abs_error(result['gradient_contributions'][branch],
                              reference['gradient_contributions'][branch])
        for branch in ('main', 'cross')
    }
    loss_error = abs(result['loss'] - reference['loss'])
    ledger = verify_dual_ledger(result, data, expect_cancel=expect_cancel)
    report = {
        'regime': name,
        'cross_gate': gate,
        'expect_cancel': expect_cancel,
        'measurement': measurement,
        'reference_max_abs_error': errors,
        'reference_loss_abs_error': loss_error,
        'branch_reference_max_abs_error': branch_errors,
        'ledger_checks': ledger,
        'parameter_contribution_groups': group_contribution_summary(p_reg, result),
        'loss': result['loss'],
        'outputs': result['outputs'],
        'gradients': result['gradients'],
        'parameters': result['parameters'],
        'gradient_contributions': result['gradient_contributions'],
        'merge_ledger': result['merge_ledger'],
        'events': result['events'],
        'microbatches': result['microbatches'],
        'sample_ids': result['sample_ids'],
        'max_inflight_microbatches': result['max_inflight_microbatches'],
        'max_inflight_samples': result['max_inflight_samples'],
        'parameter_version': result['parameter_version'],
    }
    if name == 'closed':
        # The gate-off main prefix must be the proven single-chain kernel and
        # the independent whole-batch single-chain reference.
        d, h = p_reg['inputs'], p_reg['hidden']
        base_len = d * h + 2 * h + 1
        main_p = {'inputs': d, 'hidden': h, 'values': p_reg['values'][:base_len]}
        chain_ref = reference_step(main_p, data, lr)
        chain_pipe = train_pipeline_step(main_p, data, microbatch, lr)
        report['single_chain_reference_max_abs_error'] = {
            'outputs': max_abs_error(result['outputs'], chain_ref['outputs']),
            'gradients_prefix': max_abs_error(result['gradients'][:base_len],
                                              chain_ref['gradients']),
            'parameters_prefix': max_abs_error(result['parameters'][:base_len],
                                               chain_ref['parameters']),
            'loss': abs(result['loss'] - chain_ref['loss']),
        }
        report['single_chain_pipeline_bitwise_match'] = (
            result['outputs'] == chain_pipe['outputs']
            and result['loss'] == chain_pipe['loss']
            and result['gradients'][:base_len] == chain_pipe['gradients']
            and result['parameters'][:base_len] == chain_pipe['parameters'])
    return report


def segmentation_matrix():
    p = initialize_dual(8, 12, seed=SEG_PARAM_SEED, cross_seed=SEG_CROSS_SEED)
    data = samples(SEG_SAMPLES, 8, seed=SEG_SEED)
    whole = train_dual_path_step(p, data, SEG_SAMPLES, .03, 1.0)
    whole_ref = dual_reference_step(p, data, .03, 1.0)
    runs = []
    all_ok = True
    for size in SEG_SIZES:
        r = train_dual_path_step(p, data, size, .03, 1.0)
        ref = dual_reference_step(p, data, .03, 1.0)
        ledger = verify_dual_ledger(r, data)
        invariance = {
            'outputs': max_abs_error(r['outputs'], whole['outputs']),
            'gradients': max_abs_error(r['gradients'], whole['gradients']),
            'parameters': max_abs_error(r['parameters'], whole['parameters']),
        }
        errors = {key: max_abs_error(r[key], ref[key])
                  for key in ('outputs', 'gradients', 'parameters')}
        covered = sum(len(chunk) for chunk in r['microbatches'])
        ok = (ledger['all_ok'] and covered == SEG_SAMPLES
              and max(errors.values()) <= ACCEPT_ATOL
              and max(invariance.values()) <= ACCEPT_ATOL
              and r['max_inflight_microbatches'] <= 2)
        all_ok = all_ok and ok
        runs.append({
            'microbatch': size,
            'chunks': len(r['microbatches']),
            'tail_size': len(r['microbatches'][-1]),
            'covered_samples': covered,
            'max_inflight_microbatches': r['max_inflight_microbatches'],
            'max_inflight_samples': r['max_inflight_samples'],
            'reference_max_abs_error': errors,
            'invariance_vs_whole_batch_max_abs': invariance,
            'ledger_all_ok': ledger['all_ok'],
            'partition_ids': r['microbatches'],
            'accepted': ok,
        })
    return {
        'dataset': {'samples': SEG_SAMPLES, 'inputs': 8, 'sample_seed': SEG_SEED,
                    'parameter_seed': SEG_PARAM_SEED, 'cross_seed': SEG_CROSS_SEED,
                    'learning_rate': .03, 'cross_gate': 1.0},
        'microbatch_sizes': list(SEG_SIZES),
        'runs': runs,
        'whole_batch_reference_max_abs_error': {
            key: max_abs_error(whole[key], whole_ref[key])
            for key in ('outputs', 'gradients', 'parameters')},
        'all_ok': all_ok,
    }


def tail_stress():
    p = initialize_dual(8, 12, seed=7)
    data = samples(TAIL_SAMPLES, 8, seed=19)
    r = train_dual_path_step(p, data, TAIL_MICROBATCH, .03, 1.0)
    ref = dual_reference_step(p, data, .03, 1.0)
    ledger = verify_dual_ledger(r, data)
    errors = {key: max_abs_error(r[key], ref[key])
              for key in ('outputs', 'gradients', 'parameters')}
    return {
        'samples': TAIL_SAMPLES, 'microbatch': TAIL_MICROBATCH,
        'chunks': len(r['microbatches']), 'tail_size': len(r['microbatches'][-1]),
        'covered_samples': sum(len(c) for c in r['microbatches']),
        'max_inflight_microbatches': r['max_inflight_microbatches'],
        'max_inflight_samples': r['max_inflight_samples'],
        'reference_max_abs_error': errors,
        'ledger_all_ok': ledger['all_ok'],
        'all_ok': (ledger['all_ok']
                   and sum(len(c) for c in r['microbatches']) == TAIL_SAMPLES
                   and r['max_inflight_microbatches'] <= 2
                   and max(errors.values()) <= ACCEPT_ATOL),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=129)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--output', default='public/dual-path-benchmark.json')
    args = parser.parse_args()
    if args.samples <= 0 or args.microbatch <= 0 or args.repeat < 3:
        parser.error('positive samples and microbatch, at least three repetitions required')

    p = initialize_dual(inputs=8, hidden=12, seed=7, cross_seed=11)
    data = samples(args.samples, inputs=8, seed=19)
    lr = .03
    p_cancel = cancel_cross_to_main(p)

    regimes = {
        'closed': run_regime('closed', p, data, args.microbatch, lr, 0.0,
                             args.repeat, expect_cancel=False),
        'open': run_regime('open', p, data, args.microbatch, lr, 1.0,
                           args.repeat, expect_cancel=False),
        'cancel': run_regime('cancel', p_cancel, data, args.microbatch, lr, 1.0,
                             args.repeat, expect_cancel=True),
    }
    segmentation = segmentation_matrix()
    tail = tail_stress()

    finite_values = []
    for regime in regimes.values():
        for key in ('outputs', 'gradients', 'parameters'):
            finite_values.extend(regime[key])
        finite_values.append(regime['loss'])
    if not all(math.isfinite(v) for v in finite_values):
        raise RuntimeError('dual-path report contains non-finite values')

    failures = []
    for name, regime in regimes.items():
        errs = [*regime['reference_max_abs_error'].values(),
                regime['reference_loss_abs_error'],
                *regime['branch_reference_max_abs_error'].values()]
        if max(errs) > ACCEPT_ATOL:
            failures.append(f'{name}: reference error {max(errs)}')
        if not regime['ledger_checks']['all_ok']:
            failures.append(f'{name}: merge ledger check failed')
        if name == 'closed' and not regime['single_chain_pipeline_bitwise_match']:
            failures.append('closed gate-off run is not bitwise the single-chain pipeline')
        if name == 'closed':
            sc = regime['single_chain_reference_max_abs_error']
            if max(sc.values()) > ACCEPT_ATOL:
                failures.append(f'closed: single-chain reference error {sc}')
        if name == 'cancel' and regime['ledger_checks']['cancel_merge_max_abs'] > ACCEPT_ATOL:
            failures.append('cancel: merge did not cancel')
    if not segmentation['all_ok']:
        failures.append('segmentation matrix failed')
    if not tail['all_ok']:
        failures.append('1025 tail stress failed')
    if failures:
        raise RuntimeError('dual-path acceptance failed: ' + '; '.join(failures))

    source_names = ('dual_path.py', 'dual_path_benchmark.py', 'training.py', 'pipeline.py')
    report = {
        'schema': 2,
        'kind': 'dual-path main+cross-layer additive merge numeric training',
        'engine': ('Python standard library CPU float64; shared tanh stage-0, '
                  'main head and cross-layer projection meet at an additive '
                  'scalar merge; interleaved bounded microbatch execution; '
                  'single synchronous SGD update; single process'),
        'environment': {'python': platform.python_version(),
                        'platform': platform.platform(),
                        'machine': platform.machine()},
        'workload': {'samples': args.samples, 'microbatch': args.microbatch,
                     'inputs': 8, 'hidden': 12, 'seed_parameters': 7,
                     'seed_cross_parameters': 11, 'seed_samples': 19,
                     'learning_rate': lr,
                     'regime_gates': {'closed': 0.0, 'open': 1.0,
                                      'cancel': 1.0},
                     'cancel_construction': 'cross Wc=-main W2, cross bc=-main b2'},
        'acceptance_atol': ACCEPT_ATOL,
        'regimes': regimes,
        'segmentation': segmentation,
        'tail_stress': tail,
        'source_sha256': {name: hashlib.sha256(
            Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in source_names},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    summary = {
        'output': str(output),
        'samples': args.samples, 'microbatch': args.microbatch, 'repeat': args.repeat,
        'regimes': {name: {
            'loss': r['loss'],
            'output_max_abs_vs_ref': r['reference_max_abs_error']['outputs'],
            'gradient_max_abs_vs_ref': r['reference_max_abs_error']['gradients'],
            'branch_grad_max_abs': r['branch_reference_max_abs_error'],
            'ledger_all_ok': r['ledger_checks']['all_ok'],
            'merge_value_max_abs': r['ledger_checks']['cancel_merge_max_abs'],
            'cancel_ok': r['ledger_checks']['cancel_ok'],
            'closed_path_silent_ok': r['ledger_checks']['closed_path_silent_ok'],
            'median_wall_ms': r['measurement']['median_wall_ms'],
            'traced_peak_bytes': r['measurement']['python_traced_peak_bytes'],
        } for name, r in regimes.items()},
        'closed_bitwise_single_chain': regimes['closed']['single_chain_pipeline_bitwise_match'],
        'segmentation_all_ok': segmentation['all_ok'],
        'segmentation_sizes': [run['microbatch'] for run in segmentation['runs']],
        'tail_stress_all_ok': tail['all_ok'],
        'tail': {k: tail[k] for k in ('chunks', 'tail_size', 'max_inflight_microbatches',
                                      'max_inflight_samples', 'reference_max_abs_error')},
        'source_sha256': report['source_sha256'],
    }
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
