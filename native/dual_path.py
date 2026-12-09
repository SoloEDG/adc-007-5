"""CPU float64 dual-path (main chain + cross-layer branch) numeric training.

One input feeds two paths that meet at a single additive merge and jointly
produce one scalar output:

    stage 0 (shared): z1[j] = b1[j] + sum_k W1[j, k] * x[k]
                      a[j]  = tanh(z1[j])
    main path:        m     = b2 + sum_j W2[j] * a[j]
    cross-layer path: c     = bc + sum_j Wc[j] * a[j]   # earlier repr re-sent
    branch meeting:   q     = m + cross_gate * c        # the one output
    loss:             mean_i (q_i - y_i)^2
    upstream grad:    dy_i  = 2 * (q_i - y_i) / n

The stage-0 representation and its parameters W1/b1 are shared by both
paths, so the cross branch's backward contribution is accumulated into the
same stage-0 gradients instead of being discarded or counted as a second
independent sample.  Every microbatch uses the same parameter version and all
contributions are reduced before the single SGD update.

The flat parameter vector layout is::

    [ W1 (d*h) | b1 (h) | W2 (h) | b2 (1) | Wc (h) | bc (1) ]

The main prefix is exactly the ``training.initialize`` layout, so a run with
``cross_gate=0.0`` is the original fixed single chain.
"""
import math
import random

from training import checked_result


def dual_layout(inputs, hidden):
    """Return flat-vector index slices and total parameter count."""
    d, h = inputs, hidden
    w1 = 0
    b1 = d * h
    w2 = d * h + h
    b2 = d * h + 2 * h
    wc = d * h + 2 * h + 1
    bc = d * h + 3 * h + 1
    total = d * h + 3 * h + 2
    return {'inputs': d, 'hidden': h, 'W1': w1, 'b1': b1, 'W2': w2,
            'b2': b2, 'WC': wc, 'bc': bc, 'total': total}


def parameter_groups(layout):
    """Ordered parameter groups used by the contribution report."""
    d, h = layout['inputs'], layout['hidden']
    return [
        {'name': 'main.stage0.W1', 'path': 'main+cross(shared)', 'kind': 'weight',
         'start': layout['W1'], 'stop': layout['W1'] + d * h},
        {'name': 'main.stage0.b1', 'path': 'main+cross(shared)', 'kind': 'bias',
         'start': layout['b1'], 'stop': layout['b1'] + h},
        {'name': 'main.head.W2', 'path': 'main', 'kind': 'weight',
         'start': layout['W2'], 'stop': layout['W2'] + h},
        {'name': 'main.head.b2', 'path': 'main', 'kind': 'bias',
         'start': layout['b2'], 'stop': layout['b2'] + 1},
        {'name': 'cross.proj.Wc', 'path': 'cross', 'kind': 'weight',
         'start': layout['WC'], 'stop': layout['WC'] + h},
        {'name': 'cross.proj.bc', 'path': 'cross', 'kind': 'bias',
         'start': layout['bc'], 'stop': layout['bc'] + 1},
    ]


def initialize_dual(inputs=8, hidden=12, seed=7, cross_seed=11):
    """Initialize dual-path parameters.

    The main prefix is drawn with the same RNG stream/count as
    ``training.initialize`` so it is byte-for-byte the original main-chain
    initialization; cross-layer parameters use an independent stream.
    """
    if any(type(n) is not int or n <= 0 for n in (inputs, hidden)):
        raise ValueError('positive integer dimensions required')
    rng = random.Random(seed)
    main_count = inputs * hidden + 2 * hidden + 1
    values = [rng.uniform(-.2, .2) for _ in range(main_count)]
    cross_rng = random.Random(cross_seed)
    values.extend(cross_rng.uniform(-.2, .2) for _ in range(hidden + 1))
    return {'inputs': inputs, 'hidden': hidden, 'kind': 'dual-path',
            'seed': seed, 'cross_seed': cross_seed, 'values': values}


def cancel_cross_to_main(p):
    """Build the numerical-cancellation fixture on any data.

    Mirrors the main head with negated cross projection weights
    (``Wc = -W2``, ``bc = -b2``).  Because both logits use the same
    activation vector and the same summation order, ``cross_logit`` is the
    exact sign flip of ``main_logit`` and the merge value is exactly zero.
    """
    layout = dual_layout(p['inputs'], p['hidden'])
    values = list(p['values'])
    h = p['hidden']
    for j in range(h):
        values[layout['WC'] + j] = -values[layout['W2'] + j]
    values[layout['bc']] = -values[layout['b2']]
    return {**p, 'values': values, 'cancel_mirror': True}


def hand_cancel_fixture():
    """Tiny exact oracle: tanh(0)=0 with main=+2 and cross=-2 at the merge.

    d=1, h=1, gate=1, targets y=1 for x in {3, 5}.  Returns
    ``(parameters, data, expected)`` with hand-derived loss, outputs,
    total gradients and updated parameters for lr=0.25.
    """
    p = {'inputs': 1, 'hidden': 1, 'kind': 'dual-path',
         'values': [0., 0., 2., 2., 3., -2.]}  # W1,b1,W2,b2,Wc,bc
    data = [(0, [3.], 1.), (1, [5.], 1.)]
    expected = {
        'loss': 1.0,
        'outputs': [0., 0.],
        'gradients': [-40., -10., 0., -2., 0., -2.],
        'grad_main': [-16., -4., 0., -2., 0., 0.],
        'grad_cross': [-24., -6., 0., 0., 0., -2.],
        'parameters_lr25': [10., 2.5, 2., 2.5, 3., -1.5],
        'main_logit': 2., 'cross_logit': -2., 'merge_value': 0.,
    }
    return p, data, expected


def validate_dual(p, data, lr, cross_gate):
    layout = dual_layout(p['inputs'], p['hidden'])
    d, h = p['inputs'], p['hidden']
    if any(type(n) is not int or n <= 0 for n in (d, h)):
        raise ValueError('positive integer dimensions required')
    if len(p['values']) != layout['total'] or not all(
            math.isfinite(v) for v in p['values']):
        raise ValueError('invalid dual-path parameters')
    if not data or not math.isfinite(lr) or lr < 0:
        raise ValueError('invalid batch or learning rate')
    if isinstance(cross_gate, bool) or not isinstance(
            cross_gate, (int, float)) or not math.isfinite(cross_gate):
        raise ValueError('cross_gate must be a finite number (0 closed, 1 open)')
    ids = set()
    for identity, x, y in data:
        if identity in ids or len(x) != d or not all(
                math.isfinite(v) for v in [*x, y]):
            raise ValueError('duplicate sample ID, shape mismatch or nonfinite sample')
        ids.add(identity)
    return layout


def _sample_forward(w, layout, x):
    """Forward one sample through shared stage 0 and both branches."""
    d, h = layout['inputs'], layout['hidden']
    a = [math.tanh(sum(w[layout['W1'] + j * d + k] * x[k]
                       for k in range(d)) + w[layout['b1'] + j])
         for j in range(h)]
    main_logit = sum(w[layout['W2'] + j] * a[j] for j in range(h)) + w[layout['b2']]
    cross_logit = sum(w[layout['WC'] + j] * a[j] for j in range(h)) + w[layout['bc']]
    return a, main_logit, cross_logit


def dual_reference_step(p, data, lr=.03, cross_gate=1.0):
    """Independent whole-batch scalar reference with columnwise fsum reduction.

    Separate forward loop and ``math.fsum`` gradient reduction; returns the
    total gradient plus the per-branch contribution decomposition and the
    per-sample merge ledger.  This is the oracle every microbatch
    segmentation must match.
    """
    layout = validate_dual(p, data, lr, cross_gate)
    w = p['values']
    d, h = layout['inputs'], layout['hidden']
    n = len(data)
    gate = float(cross_gate)

    acts, main_logits, cross_logits, outputs = [], [], [], []
    for _, x, _ in data:
        a, m, c = _sample_forward(w, layout, x)
        cg = 0.0 if gate == 0.0 else gate * c
        q = m + cg
        acts.append(a)
        main_logits.append(m)
        cross_logits.append(c)
        outputs.append(q)

    dy = [2.0 * (outputs[i] - data[i][2]) / n for i in range(n)]
    # Per-sample back-propagation into the shared stage-0 pre-activation,
    # split by originating branch.
    dz_main = [[dy[i] * w[layout['W2'] + j] * (1.0 - acts[i][j] ** 2)
                for j in range(h)] for i in range(n)]
    dz_cross = [[dy[i] * gate * w[layout['WC'] + j] * (1.0 - acts[i][j] ** 2)
                 for j in range(h)] for i in range(n)]

    grad_main = [0.0] * layout['total']
    grad_cross = [0.0] * layout['total']

    def fsum_col(values):
        return math.fsum(values)

    for j in range(h):
        grad_main[layout['b1'] + j] = fsum_col(dz_main[i][j] for i in range(n))
        grad_cross[layout['b1'] + j] = fsum_col(dz_cross[i][j] for i in range(n))
        grad_main[layout['W2'] + j] = fsum_col(dy[i] * acts[i][j] for i in range(n))
        grad_cross[layout['WC'] + j] = fsum_col(dy[i] * gate * acts[i][j]
                                                 for i in range(n))
        for k in range(d):
            grad_main[layout['W1'] + j * d + k] = fsum_col(
                dz_main[i][j] * data[i][1][k] for i in range(n))
            grad_cross[layout['W1'] + j * d + k] = fsum_col(
                dz_cross[i][j] * data[i][1][k] for i in range(n))
    grad_main[layout['b2']] = fsum_col(dy)
    grad_cross[layout['bc']] = fsum_col(dy[i] * gate for i in range(n))

    gradients = [grad_main[i] + grad_cross[i] for i in range(layout['total'])]
    loss = math.fsum((outputs[i] - data[i][2]) ** 2 for i in range(n)) / n

    ledger = []
    for i, (identity, _, target) in enumerate(data):
        m, c = main_logits[i], cross_logits[i]
        cg = 0.0 if gate == 0.0 else gate * c
        q = outputs[i]
        ledger.append({
            'sample_id': identity,
            'main_logit': m,
            'cross_logit_raw': c,
            'cross_gate': gate,
            'cross_contribution': cg,
            'merge_value': q,
            'output': q,
            'target': target,
            'residual': q - target,
            'upstream_grad': dy[i],
            'merge_grad_to_main': dy[i],
            'merge_grad_to_cross': dy[i] * gate,
            'shared_hidden_grad_main': dz_main[i],
            'shared_hidden_grad_cross': dz_cross[i],
            'shared_hidden_grad_total': [dz_main[i][j] + dz_cross[i][j]
                                         for j in range(h)],
        })

    return checked_result({
        'loss': loss, 'outputs': outputs, 'gradients': gradients,
        'parameters': [v - lr * g for v, g in zip(w, gradients)],
        'sample_ids': [row[0] for row in data],
        'cross_gate': gate,
        'gradient_contributions': {'main': grad_main, 'cross': grad_cross},
        'merge_ledger': ledger,
        'parameter_groups': parameter_groups(layout),
        'parameter_version': 0,
    })


def train_dual_path_step(p, data, microbatch=16, lr=.03, cross_gate=1.0):
    """Interleaved bounded-microbatch dual-path step with one sync update.

    Scheduling mirrors ``pipeline.train_pipeline_step``: stage-0 forward of
    microbatch i+1 is materialized while microbatch i is finished at the
    merge and backward, so at most two microbatches of activations are in
    flight regardless of the total sample count.  All chunks read the same
    parameter vector and the single parameter update happens after every
    sample's contribution has been reduced.
    """
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    layout = validate_dual(p, data, lr, cross_gate)
    w = p['values']
    d, h = layout['inputs'], layout['hidden']
    n = len(data)
    gate = float(cross_gate)
    chunks = [data[i:i + microbatch] for i in range(0, n, microbatch)]

    grad_main = [0.0] * layout['total']
    grad_cross = [0.0] * layout['total']
    outputs = []
    ledger = []
    events = []
    loss = 0.0
    pending = None
    max_inflight_microbatches = 0
    max_inflight_samples = 0

    def finish(index, chunk, activations):
        nonlocal loss
        records = []
        # ---- Forward: both paths, the branch meeting, one output per sample.
        for (identity, x, target), a in zip(chunk, activations):
            m = sum(w[layout['W2'] + j] * a[j] for j in range(h)) + w[layout['b2']]
            c = sum(w[layout['WC'] + j] * a[j] for j in range(h)) + w[layout['bc']]
            cg = 0.0 if gate == 0.0 else gate * c
            q = m + cg
            residual = q - target
            dy = 2.0 * residual / n
            outputs.append(q)
            loss += residual * residual / n
            entry = {
                'sample_id': identity,
                'main_logit': m,
                'cross_logit_raw': c,
                'cross_gate': gate,
                'cross_contribution': cg,
                'merge_value': q,
                'output': q,
                'target': target,
                'residual': residual,
                'upstream_grad': dy,
                'merge_grad_to_main': dy,
                'merge_grad_to_cross': dy * gate,
                'shared_hidden_grad_main': None,
                'shared_hidden_grad_cross': None,
                'shared_hidden_grad_total': None,
            }
            ledger.append(entry)
            records.append((entry, x, a, dy))
        events.append({'microbatch': index, 'path': 'main', 'stage': 1,
                       'phase': 'forward', 'parameter_version': 0})
        events.append({'microbatch': index, 'path': 'cross', 'stage': 1,
                       'phase': 'forward', 'parameter_version': 0})
        events.append({'microbatch': index, 'path': 'merge', 'stage': 1,
                       'phase': 'forward', 'parameter_version': 0})
        # ---- Backward through the meeting into the two branch heads.
        for entry, _x, a, dy in records:
            grad_main[layout['b2']] += dy
            grad_cross[layout['bc']] += dy * gate
            for j in range(h):
                grad_main[layout['W2'] + j] += dy * a[j]
                grad_cross[layout['WC'] + j] += dy * gate * a[j]
        events.append({'microbatch': index, 'path': 'merge', 'stage': 1,
                       'phase': 'backward', 'parameter_version': 0})
        events.append({'microbatch': index, 'path': 'main', 'stage': 1,
                       'phase': 'backward', 'parameter_version': 0})
        events.append({'microbatch': index, 'path': 'cross', 'stage': 1,
                       'phase': 'backward', 'parameter_version': 0})
        # ---- Backward through the shared stage-0 representation; the two
        # branch contributions are accumulated separately and added later.
        for entry, x, a, dy in records:
            dz_main = []
            dz_cross = []
            for j in range(h):
                deriv = 1.0 - a[j] * a[j]
                dzm = dy * w[layout['W2'] + j] * deriv
                dzc = dy * gate * w[layout['WC'] + j] * deriv
                dz_main.append(dzm)
                dz_cross.append(dzc)
                grad_main[layout['b1'] + j] += dzm
                grad_cross[layout['b1'] + j] += dzc
                for k in range(d):
                    grad_main[layout['W1'] + j * d + k] += dzm * x[k]
                    grad_cross[layout['W1'] + j * d + k] += dzc * x[k]
            entry['shared_hidden_grad_main'] = dz_main
            entry['shared_hidden_grad_cross'] = dz_cross
            entry['shared_hidden_grad_total'] = [
                dz_main[j] + dz_cross[j] for j in range(h)]
        events.append({'microbatch': index, 'path': 'shared', 'stage': 0,
                       'phase': 'backward', 'parameter_version': 0})

    for index, chunk in enumerate(chunks):
        activations = [
            [math.tanh(sum(w[layout['W1'] + j * d + k] * x[k]
                           for k in range(d)) + w[layout['b1'] + j])
             for j in range(h)]
            for _, x, _ in chunk
        ]
        events.append({'microbatch': index, 'path': 'shared', 'stage': 0,
                       'phase': 'forward', 'parameter_version': 0})
        max_inflight_microbatches = max(
            max_inflight_microbatches, 2 if pending is not None else 1)
        max_inflight_samples = max(
            max_inflight_samples,
            len(chunk) + (len(pending[1]) if pending is not None else 0))
        if pending is not None:
            finish(*pending)
        pending = (index, chunk, activations)
    finish(*pending)

    gradients = [grad_main[i] + grad_cross[i] for i in range(layout['total'])]
    return checked_result({
        'loss': loss,
        'outputs': outputs,
        'gradients': gradients,
        'parameters': [v - lr * g for v, g in zip(w, gradients)],
        'sample_ids': [row[0] for row in data],
        'microbatches': [[row[0] for row in chunk] for chunk in chunks],
        'events': events,
        'max_inflight_microbatches': max_inflight_microbatches,
        'max_inflight_samples': max_inflight_samples,
        'cross_gate': gate,
        'gradient_contributions': {'main': grad_main, 'cross': grad_cross},
        'merge_ledger': ledger,
        'parameter_groups': parameter_groups(layout),
        'parameter_version': 0,
        'update_step': 0,
    })


def verify_dual_ledger(result, data=None, expect_cancel=False):
    """Audit the branch meeting ledger and the sample/partition accounting.

    Returns a dict of named checks plus ``all_ok``.  Every invariant here is
    independent of the microbatch segmentation, so a partition change can
    neither hide a missing/double contribution nor break the books.
    """
    ledger = result.get('merge_ledger', [])
    gate = float(result.get('cross_gate', 1.0))
    checks = {}

    checks['ledger_count_matches_outputs'] = len(ledger) == len(result['outputs'])
    checks['ledger_count_matches_samples'] = (
        data is None or len(ledger) == len(data))
    ids = result.get('sample_ids', [])
    checks['sample_ids_in_order'] = (
        data is None or ids == [row[0] for row in data])

    partition_ids = [sid for chunk in result.get('microbatches', []) for sid in chunk]
    checks['partition_covers_each_id_once'] = (
        sorted(partition_ids) == sorted(ids) and len(set(partition_ids)) == len(partition_ids)
        and len(partition_ids) == len(ids))

    forward_residual = 0.0
    fanout_residual = 0.0
    for e in ledger:
        recomputed_merge = e['main_logit'] + e['cross_gate'] * e['cross_logit_raw']
        forward_residual = max(forward_residual,
                               abs(e['merge_value'] - recomputed_merge),
                               abs(e['output'] - e['merge_value']),
                               abs(e['cross_contribution']
                                   - e['cross_gate'] * e['cross_logit_raw']))
        fanout_residual = max(
            fanout_residual,
            abs(e['merge_grad_to_main'] - e['upstream_grad']),
            abs(e['merge_grad_to_cross'] - e['upstream_grad'] * e['cross_gate']))
    checks['forward_ledger_max_abs_residual'] = forward_residual
    checks['merge_gradient_fanout_max_abs'] = fanout_residual
    checks['forward_ledger_ok'] = forward_residual <= 1e-12
    checks['merge_fanout_ok'] = fanout_residual <= 1e-12

    contrib = result.get('gradient_contributions', {})
    gm = contrib.get('main', [])
    gc = contrib.get('cross', [])
    additivity = max((abs(result['gradients'][i] - (gm[i] + gc[i]))
                      for i in range(len(result['gradients']))), default=0.0)
    checks['gradient_additivity_max_abs'] = additivity
    checks['gradient_additivity_ok'] = additivity <= 1e-12

    cross_max = max([abs(v) for v in gc] + [0.0])
    cross_max = max(cross_max, max(
        abs(e['cross_contribution']) for e in ledger) if ledger else 0.0)
    checks['cross_branch_max_abs'] = cross_max
    # When the cross layer is switched off (gate exactly 0) its parameter
    # contributions and its merge contribution must be exactly silent.
    checks['closed_path_silent_ok'] = gate != 0.0 or cross_max == 0.0

    cancel_residual = max((abs(e['merge_value']) for e in ledger), default=0.0)
    checks['cancel_merge_max_abs'] = cancel_residual
    checks['cancel_ok'] = (not expect_cancel) or cancel_residual <= 1e-12

    inflight = result.get('max_inflight_microbatches')
    checks['inflight_bounded'] = inflight is None or inflight <= 2
    versions = {e.get('parameter_version') for e in result.get('events', [])}
    checks['single_parameter_version'] = versions <= {0}

    checks['all_ok'] = all(
        bool(v) for k, v in checks.items()
        if k.endswith('_ok') or k in (
            'ledger_count_matches_outputs', 'ledger_count_matches_samples',
            'sample_ids_in_order', 'partition_covers_each_id_once',
            'inflight_bounded', 'single_parameter_version'))
    return checks


def self_report():
    """Run the three regimes on fixed small inputs and print the ledger.

    Handy for a direct acceptance check: ``python3 native/dual_path.py``.
    Returns True only when every regime matches its whole-batch reference
    and every ledger check (including the exact cancellation) balances.
    """
    from training import samples

    p = initialize_dual(3, 5, seed=7)
    data = samples(11, 3, seed=9)
    regimes = [
        ('closed (cross off)', p, 0.0, False),
        ('open (cross on)', p, 1.0, False),
        ('cancel (mirror)', cancel_cross_to_main(p), 1.0, True),
    ]
    all_good = True
    for label, params, gate, expect_cancel in regimes:
        result = train_dual_path_step(params, data, microbatch=3, lr=.03,
                                      cross_gate=gate)
        reference = dual_reference_step(params, data, .03, gate)
        ledger = verify_dual_ledger(result, data, expect_cancel=expect_cancel)
        grad_err = max(abs(a - b) for a, b in zip(result['gradients'],
                                                 reference['gradients']))
        out_err = max(abs(a - b) for a, b in zip(result['outputs'],
                                                 reference['outputs']))
        good = ledger['all_ok'] and grad_err <= 1e-12 and out_err <= 1e-12
        all_good = all_good and good
        print(f'[{label}] ok={good} loss={result["loss"]:.10f} '
              f'out_err={out_err:.2e} grad_err={grad_err:.2e} '
              f'ledger_residual={ledger["forward_ledger_max_abs_residual"]:.2e} '
              f'cancel_merge={ledger["cancel_merge_max_abs"]:.2e} '
              f'inflight={result["max_inflight_microbatches"]}')
    fixture_p, fixture_data, expected = hand_cancel_fixture()
    exact = train_dual_path_step(fixture_p, fixture_data, 1, .25, 1.0)
    hand_ok = (exact['gradients'] == expected['gradients']
               and exact['parameters'] == expected['parameters_lr25'])
    all_good = all_good and hand_ok
    print(f'[hand-calculated cancellation oracle] exact={hand_ok} '
          f'gradients={exact["gradients"]}')
    print('DUAL-PATH LEDGER ACCEPTANCE:', 'PASS' if all_good else 'FAIL')
    return all_good


if __name__ == '__main__':
    import sys
    sys.exit(0 if self_report() else 1)
