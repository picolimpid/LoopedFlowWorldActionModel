#!/usr/bin/env python3
"""E4: a decider for the number of loops of the fixed LoopedWAM under perturbation, with the repaired budgets.

    python3 -m lwm.budget_decider run --gpu 5      # engine requests on a server03 card (offline costs and features)
    python3 -m lwm.budget_decider report           # tables (CPU)
    $LWM_PY -m lwm.budget_decider make-policy --low k1 --share 0.5 --random 0.5     # policy files for lwm.libero_eval --edit
    python3 -m lwm.budget_decider shares results/e4/closed/<row> ...                 # budgets chosen per query

Budgets (the ladder a decider chooses from; all with 2 denoising steps):
    k1  1 loop reading video loop 2, with the closed-form change of the tied feed-forward matrix (C1, lwm.armc_fit)
    k2  2 loops reading video loops 2 3, gain 1.75 (no weight changed)
    k3  3 loops reading video loops 1 2 3, gain 1.3 (no weight changed)
    k4  the model as released
`run` scores k1-k3 on the 11,464 saved observations of the 420 held-out LIBERO-Plus cases (data/plus_cases/guard.json,
observations of the 4-loop policy): mae to the 4-loop action chunk with the same noise, two noise seeds; and saves what
a decider could see before the core loops run (K/V similarity between video loops, action tokens after the pre blocks).
`report` relates these offline costs to the closed-loop outcomes of the same cases (results/plus_guard), which is
the check that the offline cost is a usable training target for a per-query decider.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOL = {'plus': str(ROOT / 'data/states/plus_guard_fixed_k4_n2')}
EDITS = {'k1': dict(loops=1, loop_slots=[2], file=str(ROOT / 'results/armc/offline_align/edits/A_C1_k1_full@k1.pt')),
         'k2': dict(loops=2, loop_slots=[2, 3], gain=1.75),
         'k3': dict(loops=3, loop_slots=[1, 2, 3], gain=1.3)}
ROWS = {'k1': 'A_C1_k1_full@k1_t1', 'k2': 'align_k2_23_g1.75_t1', 'k3': 'align_k3_123_g1.3_t1'}
MS = {'k1': 59.3, 'k2': 70.0, 'k3': 80.4, 'k4': 90.8}      # per query, results/latency/loopedwam_fixed.json


def run(a):
    from lwm.rewrite import records as rec
    from lwm.rewrite.remote import run_engine
    out = ROOT / a.out
    rows = rec.assign(rec.index_pool('plus', POOL['plus']))
    Path(str(out) + '.index.json').write_text(json.dumps(rows))
    ids = [r['id'] for r in rows]
    sides = [dict(name=name, **side) for name, side in EDITS.items()]
    requests = [dict(type='score', pools=POOL, records=ids, sides=sides, seeds=[42, 43], out=str(out) + '.score.npz'),
                dict(type='signals', pools=POOL, records=ids, out=str(out) + '.signals.npz'),
                dict(type='read', pools=POOL, records=ids, side=dict(name='original', loops=4), what=['pre'],
                     out=str(out) + '.pre.npz')]
    for r in run_engine(requests, Path(str(out) + '.req.json'), a.gpu, timeout=14400):
        print({k: v for k, v in r.items() if k not in ('arrays', 'records', 'sides', 'pools')})
        if not r['ok']:
            raise SystemExit(r['error'])


def auc(score, positive):
    """Probability that a positive case has a higher score than a negative one."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    if positive.all() or not positive.any():
        return float('nan')
    order = score.argsort()
    rank = np.empty(len(score)); rank[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):                      # mean rank for ties
        m = score == v
        rank[m] = rank[m].mean()
    n1, n0 = positive.sum(), (~positive).sum()
    return float((rank[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def closed(cases, folder):
    from lwm.plus_cases import load_row
    row = load_row(folder, cases)
    return np.array([np.nan if row.get(c) is None else row[c] for c in cases])


def policy_table(say, label, choose, score, cats):
    """Per category the budget with the highest success on `choose` (ties: the cheaper), scored on `score`."""
    names = list(MS)
    pick = {}
    for g in sorted(set(cats['choose'])):
        m = cats['choose'] == g
        means = [np.nanmean(choose[k][m]) for k in names]
        pick[g] = names[int(np.argmax(np.round(means, 6)))]           # argmax returns the first = cheapest of ties
    got = np.array([score[pick[g]][i] for i, g in enumerate(cats['score'])])
    ms = np.array([MS[pick[g]] for g in cats['score']])
    say(f'{label}: ' + ', '.join(f'{g} -> {k}' for g, k in pick.items()))
    say(f'    success {100 * np.nanmean(got):.1f}, {ms.mean():.1f} ms per query; always k3 {100 * np.nanmean(score["k3"]):.1f} '
        f'({MS["k3"]} ms), always k4 {100 * np.nanmean(score["k4"]):.1f} ({MS["k4"]} ms); '
        f'paired to k3 {100 * np.nanmean(got - score["k3"]):+.1f} (se {100 * np.nanstd(got - score["k3"], ddof=1) / np.sqrt(len(got)):.1f})')
    return pick


def report(a):
    from lwm.plus_cases import classification
    from lwm.skip_signal import kernel_ridge, ridge, spearman
    out = ROOT / a.out
    lines = []
    say = lambda *x: lines.append(' '.join(str(v) for v in x))
    classes = classification()
    sets = {}
    for name, path, k4 in (('pilot', 'data/plus_cases/pilot.json', 'results/plus_pilot/fixed_k4_n2_every_t1'),
                           ('guard', 'data/plus_cases/guard.json', 'results/collect/plus_guard_fixed_k4_n2')):
        cases = [tuple(c) for c in json.loads((ROOT / path).read_text())]
        group = 'results/plus_edits' if name == 'pilot' else 'results/plus_guard'
        X = {k: closed(cases, ROOT / group / ROWS[k]) for k in ROWS}
        X['k4'] = closed(cases, ROOT / k4)
        sets[name] = dict(cases=cases, X=X, cat=np.array([classes[c]['category'] for c in cases]))
    guard, pilot = sets['guard'], sets['pilot']
    retest = closed(guard['cases'], ROOT / 'results/plus_guard/fixed_k4_n2_every_t1_s43')

    say('1. Closed loop, success in percent (one episode per case). pilot: 280 cases, guard: 420 other cases.')
    say(f'{"":<24}' + ''.join(f'{f"{n} {k}":>10}' for n in sets for k in MS))
    for g in ['all'] + sorted(set(guard['cat'])):
        cells = []
        for s in sets.values():
            m = np.ones(len(s['cases']), bool) if g == 'all' else s['cat'] == g
            cells += [f'{100 * np.nanmean(s["X"][k][m]):>10.1f}' for k in MS]
        say(f'{g:<24}' + ''.join(cells))
    both = np.r_[pilot['X']['k1'] - pilot['X']['k3'], guard['X']['k1'] - guard['X']['k3']]
    cats = np.r_[pilot['cat'], guard['cat']]
    say('k1 minus k3 over the 700 cases, by category (se over cases): ' + '; '.join(
        f'{g} {100 * np.nanmean(both[cats == g]):+.1f} ({100 * np.nanstd(both[cats == g], ddof=1) / np.sqrt((cats == g).sum()):.1f})'
        for g in sorted(set(cats))))
    for k in ('k1', 'k2', 'k3'):
        d = guard['X'][k] - guard['X']['k4']
        say(f'guard, {k} minus k4: {100 * np.nanmean(d):+.2f} (se {100 * np.nanstd(d, ddof=1) / np.sqrt(len(d)):.2f})')
    if not np.isnan(retest).all():
        same = retest == guard['X']['k4']
        say(f'guard, k4 with another noise seed: {100 * np.nanmean(retest):.1f} (first seed {100 * np.nanmean(guard["X"]["k4"]):.1f}); '
            f'the two seeds agree on {100 * same.mean():.1f}% of the cases')

    say('\n2. One budget per perturbation category, chosen on one set of cases and scored on the other')
    policy_table(say, 'chosen on pilot, scored on guard', pilot['X'], guard['X'], dict(choose=pilot['cat'], score=guard['cat']))
    policy_table(say, 'chosen on guard, scored on pilot', guard['X'], pilot['X'], dict(choose=guard['cat'], score=pilot['cat']))

    index = Path(str(out) + '.index.json')
    if index.exists() and Path(str(out) + '.pre.npz').exists():
        rows = json.loads(index.read_text())
        score, sig, pre = (dict(np.load(str(out) + f'.{x}.npz')) for x in ('score', 'signals', 'pre'))
        C = np.stack([score['mae_' + k][:, 0] for k in ROWS], 1)
        C43 = np.stack([score['mae_' + k][:, 1] for k in ROWS], 1)
        file = np.array([r['file'] for r in rows])
        split = np.array([r['split'] for r in rows])
        query = np.array([r['query'] for r in rows])
        say(f'\n3. Offline cost (mae to the 4-loop chunk, same noise) on {len(rows)} observations of the 4-loop policy in the guard cases')
        say('mean cost: ' + ', '.join(f'{k} {C[:, i].mean():.4f}' for i, k in enumerate(ROWS)))
        stem = np.array([f'{s}_task{t}' for s, t in guard['cases']])
        case_cost = {k: np.array([C[file == f, i].mean() if (file == f).any() else np.nan for f in stem]) for i, k in enumerate(ROWS)}
        early = {k: np.array([C[(file == f) & (query < 5), i].mean() if (file == f).any() else np.nan for f in stem]) for i, k in enumerate(ROWS)}
        say('Does a case\'s mean offline cost of a budget tell that the budget fails in closed loop where 4 loops succeed?')
        say(f'{"budget":<8}{"needs more":>12}{"both succeed":>14}{"cost, needs":>13}{"cost, both":>12}{"AUC":>7}{"AUC, first 5 queries":>22}')
        for k in ROWS:
            ok4 = guard['X']['k4'] == 1
            need, fine = ok4 & (guard['X'][k] == 0), ok4 & (guard['X'][k] == 1)
            m = need | fine
            say(f'{k:<8}{need.sum():>12}{fine.sum():>14}{np.nanmean(case_cost[k][need]):>13.4f}{np.nanmean(case_cost[k][fine]):>12.4f}'
                f'{auc(case_cost[k][m], need[m]):>7.2f}{auc(early[k][m], need[m]):>22.2f}')
        say('by category, k1: mean offline cost and closed-loop k1 minus k4 on guard')
        for g in sorted(set(guard['cat'])):
            m = guard['cat'] == g
            say(f'    {g:<24}{np.nanmean(case_cost["k1"][m]):.4f}   {100 * np.nanmean(guard["X"]["k1"][m] - guard["X"]["k4"][m]):+.1f}')

        say('\n4. Predicting the offline cost before the core loops run (fitted on the cases of one half, scored on the other)')
        iu = np.triu_indices(4, 1)
        kv = np.c_[sig['kv_cos_k'][:, iu[0], iu[1]], sig['kv_cos_v'][:, iu[0], iu[1]]]
        state = pre['pre.s0'].astype(np.float32)
        fit, test = split == 'shift', split == 'guard'
        say(f'{"features":<52}' + ''.join(f'{k:>8}' for k in ROWS))
        P = {}
        P['K/V similarity between loops (12 numbers), ridge'] = ridge(kv[fit], C[fit], 1.0)(kv)
        P['action tokens after the pre blocks (512), ridge'] = ridge(state[fit], C[fit], 10.0)(state)
        sub = np.flatnonzero(fit)[::2]
        P['the same 512 numbers, kernel ridge'] = kernel_ridge(state[sub], C[sub], 16, 0.1)(state)
        for label, pred in P.items():
            say(f'{label:<52}' + ''.join(f'{spearman(pred[test, i], C[test, i]):>8.3f}' for i in range(3)))
        say(f'{"the cost with another noise seed (ceiling)":<52}' + ''.join(f'{spearman(C43[test, i], C[test, i]):>8.3f}' for i in range(3)))
        pred = P['the same 512 numbers, kernel ridge']
        case_pred = np.array([pred[(file == f), 0].mean() if (file == f).any() else np.nan for f in stem])
        half = np.array([split[file == f][0] == 'guard' if (file == f).any() else False for f in stem])
        ok4 = guard['X']['k4'] == 1
        need, fine = ok4 & (guard['X']['k1'] == 0) & half, ok4 & (guard['X']['k1'] == 1) & half
        m = need | fine
        say(f'case mean of the predicted k1 cost on the held-out half: AUC {auc(case_pred[m], need[m]):.2f} for "k1 fails where k4 succeeds" '
            f'({need.sum()} against {fine.sum()} cases)')
    text = '\n'.join(lines)
    Path(str(out) + '.txt').write_text(text + '\n')
    print(text)


def make_policy(a):
    """Policy files for the closed-loop evaluation (lwm.budget_policy): a decider between a low budget and 4 loops, and
    its control, which takes the low budget at random with the same probability.

    The decider is a Gaussian-kernel ridge regression from the action tokens after the pre blocks (512 numbers) to
    log(offline cost of the low budget), fitted on every second saved observation of the guard cases. The threshold
    is the --share quantile of its predictions on the other observations."""
    import torch
    from lwm.skip_signal import kernel_ridge, spearman
    out = ROOT / a.out
    score, pre = dict(np.load(str(out) + '.score.npz')), dict(np.load(str(out) + '.pre.npz'))
    state = pre['pre.s0'].astype(np.float32)
    y = np.log(score['mae_' + a.low][:, 0] + 1e-3)
    fit, rest = np.arange(len(state))[::2], np.arange(len(state))[1::2]
    gamma, lam = 16.0, 0.3
    mu, sd = state[fit].mean(0), state[fit].std(0) + 1e-8
    Z = ((state[fit] - mu) / sd).astype(np.float64)
    dist = (Z ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * Z @ Z.T
    g = gamma / state.shape[1]
    alpha = np.linalg.solve(np.exp(-g * dist) + lam * np.eye(len(Z)), y[fit] - y[fit].mean())
    check = kernel_ridge(state[fit], y[fit][:, None], gamma, lam)(state[rest])[:, 0]
    Zr = ((state[rest] - mu) / sd).astype(np.float64)
    mine = np.exp(-g * ((Zr ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * Zr @ Z.T)) @ alpha + y[fit].mean()
    assert np.allclose(mine, check, atol=1e-6), 'the saved decider does not reproduce lwm.skip_signal.kernel_ridge'
    # The threshold comes from predictions for cases the fit has not seen (two halves of the cases, each predicted
    # from the other): for an unseen case the kernel prediction falls back towards the mean, so a quantile of
    # predictions for observations of the fitted episodes would give the low budget far less often than --share
    # (decide_k1_k4_50, made that way, chose it on 15% of the queries of the pilot cases).
    split = np.array([r['split'] for r in json.loads(Path(str(out) + '.index.json').read_text())])
    oof = np.zeros(len(state))
    for one, other in (('shift', 'guard'), ('guard', 'shift')):
        sub = np.flatnonzero(split == one)[::2]
        oof[split == other] = kernel_ridge(state[sub], y[sub][:, None], gamma, lam)(state[split == other])[:, 0]
    threshold = float(np.quantile(oof, a.share))
    print(f'low budget {a.low}: {len(fit)} support observations; cases not in the fit: Spearman with the cost '
          f'{spearman(oof, y):.3f}, threshold {threshold:.4f} (log cost) at share {a.share}; a quantile of predictions for the '
          f'fitted episodes would have been {float(np.quantile(mine, a.share)):.4f}')
    side = EDITS[a.low]
    low = torch.load(side['file'], map_location='cpu', weights_only=False) if side.get('file') else None
    if low is None:
        from lwm.edits import plain
        low = plain(side['loops'], a.low)
        low.update(loop_slots=list(side['loop_slots']), gain=side.get('gain'))
    assert list(low['loop_slots']) == list(side['loop_slots']), (low['loop_slots'], side['loop_slots'])
    t = lambda x: torch.as_tensor(np.asarray(x, np.float64))
    decider = dict(mu=t(mu), sd=t(sd), support=t(Z), norm=t((Z ** 2).sum(1)), alpha=t(alpha), mean=float(y[fit].mean()), g=float(g))
    base = dict(low=low, high=None, low_name=a.low, high_name='k4', share=a.share, seed=0)
    folder = ROOT / 'results/e4/policies'
    folder.mkdir(parents=True, exist_ok=True)
    tag = f'{a.low}_k4_q{int(round(100 * a.share))}'
    torch.save(dict(name=f'decide_{tag}', choice=dict(base, kind='decide', threshold=threshold, decider=decider)), folder / f'decide_{tag}.pt')
    for spec in a.schedule:                                     # name:period:phase,phase,...[:decide]
        name, period, phases, *rest = spec.split(':')
        where = dict(period=int(period), phases=[int(x) for x in phases.split(',')])
        if rest == ['decide']:
            choice = dict(base, kind='decide', threshold=threshold, decider=decider, **where)
            name = f'decide_{tag}_{name}'
        else:
            choice = dict(base, kind='always', share=len(where['phases']) / where['period'], **where)
            name = f'sched_{a.low}_k4_{name}'
        torch.save(dict(name=name, choice=choice), folder / f'{name}.pt')
    for share in a.random:
        torch.save(dict(name=f'random_{a.low}_k4_{int(round(100 * share))}', choice=dict(base, kind='random', share=share)),
                   folder / f'random_{a.low}_k4_{int(round(100 * share))}.pt')
    print('written:', sorted(p.name for p in folder.glob(f'*{a.low}_k4_*.pt')))


def shares(a):
    """Share of queries on which each budget was chosen, from the server logs of result directories."""
    import collections
    for folder in a.rows:
        count = collections.Counter()
        for path in Path(folder).glob('server_gpu*.jsonl'):
            for line in path.read_text().splitlines():
                count.update(json.loads(line).get('chosen', []))
        total = sum(count.values())
        ms = sum(MS[k] * n for k, n in count.items()) / max(total, 1)
        print(f'{folder}: ' + ', '.join(f'{k} {n / max(total, 1):.3f}' for k, n in sorted(count.items())) + f' | {total} queries, {ms:.1f} ms per query')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('run', 'report', 'make-policy', 'shares'))
    p.add_argument('rows', nargs='*', help='shares: result directories')
    p.add_argument('--low', default='k1', choices=tuple(EDITS))
    p.add_argument('--share', type=float, default=0.5, help='make-policy: share of observations given the low budget')
    p.add_argument('--random', type=float, nargs='*', default=[], help='make-policy: shares of the random controls')
    p.add_argument('--schedule', nargs='*', default=[],
                   help='make-policy: name:period:phases[:decide], the low budget only on queries with index %% period in phases '
                        "(alt:2:1 = every other query; alt:2:1:decide = the decider, never on two queries in a row)")
    p.add_argument('--out', default='results/e4/decider')
    p.add_argument('--gpu', type=int, default=5)
    a = p.parse_args()
    {'run': run, 'report': report, 'make-policy': make_policy, 'shares': shares}[a.command](a)


if __name__ == '__main__':
    main()
