#!/usr/bin/env python3
"""Question 2, offline: can a loop of the fixed LoopedWAM's action pass be skipped where the cached video keys and
values of neighbouring loops are nearly the same ("the loop would mostly reuse K/V")?

    $LWM_PY -m lwm.skip_signal run --gpu 5 --out results/q2/skip      # engine requests on a server03 card
    $LWM_PY -m lwm.skip_signal report --out results/q2/skip           # tables (CPU)
    $LWM_PY -m lwm.skip_signal decide-run --gpu 5 ; ... decide-report  # question 1 offline: how many loops per record

For every saved observation the engine runs the unedited model with every subset of the 4 core loops (the r-th
executed loop reads the video cache of the r-th kept loop) and reports mae: the mean absolute difference to the
4-loop action chunk over the 10 executed actions, same noise. It also saves the signals a decider could see
(lwm.rewrite.engine, request "signals"): similarity of the video keys/values between loops, which is known before the
action pass starts, and the relative size of each loop's update of the action tokens, which is known only after
running that loop.

Deciders are fitted on the select split (episode 5 of every task) and scored on the report split (episodes 6-7) and
on perturbed LIBERO-Plus observations; standard errors are clustered by episode.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from lwm.rewrite import records as rec
from lwm.rewrite.stats import clustered

ROOT = Path(__file__).resolve().parents[1]
POOLS = {'lib': 'data/states/fixed_k4_n2_reset7', 'plus': 'data/states/plus_guard_fixed_k4_n2'}
PATTERNS = [c for k in (3, 2, 1) for c in itertools.combinations((1, 2, 3, 4), k)]
LATE = {3: (2, 3, 4), 2: (3, 4), 1: (4,)}


def tag(pattern):
    return 's' + ''.join(map(str, pattern))


def run(a):
    from lwm.rewrite.remote import run_engine
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pools = {n: f for n, f in POOLS.items() if (ROOT / f).is_dir()}
    rows = rec.assign([r for name, folder in pools.items() for r in rec.index_pool(name, str(ROOT / folder))])
    plus = rec.sample_episodes([r for r in rows if r["split"] == "guard"], a.plus_records, 0)
    keep = [r for r in rows if r['split'] in ('select', 'report')] + plus
    (out.parent / (out.name + '.index.json')).write_text(json.dumps(keep))
    ids = [r['id'] for r in keep]
    full = {n: str(ROOT / f) for n, f in pools.items()}
    sides = [dict(name=tag(p), loops=len(p), loop_slots=list(p)) for p in PATTERNS]
    requests = [dict(type='score', pools=full, records=ids, sides=sides, seeds=[42, 43], out=str(out) + '.score.npz'),
                dict(type='signals', pools=full, records=ids, out=str(out) + '.signals.npz')]
    for r in run_engine(requests, Path(str(out) + '.req.json'), a.gpu):
        print(r)
        if not r['ok']:
            raise SystemExit(r['error'])


def ranks(x):
    order = np.argsort(x, kind='stable')
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def ridge(X, Y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ Y)
    return lambda Xn: np.c_[(Xn - mu) / sd, np.ones(len(Xn))] @ W


def kernel_ridge(X, Y, gamma, lam):
    """Gaussian-kernel ridge regression on standardized features; gamma is per feature."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z, mean = ((X - mu) / sd).astype(np.float64), Y.mean(0)
    dist = lambda A, B: (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    g = gamma / X.shape[1]
    alpha = np.linalg.solve(np.exp(-g * dist(Z, Z)) + lam * np.eye(len(Z)), Y - mean)
    return lambda Xn: np.exp(-g * dist(((Xn - mu) / sd).astype(np.float64), Z)) @ alpha + mean


def pm(d, clusters):
    m, se = clustered(d, clusters)
    return f'{m:.4f} ({se:.4f})'


def report(a):
    out = Path(a.out)
    rows = json.loads((out.parent / (out.name + '.index.json')).read_text())
    score, sig = dict(np.load(str(out) + '.score.npz')), dict(np.load(str(out) + '.signals.npz'))
    assert list(score['ids']) == [r['id'] for r in rows] == list(sig['ids'])
    split = np.array([r['split'] for r in rows])
    cluster = score['cluster']
    cost = {p: score['mae_' + tag(p)][:, 0] for p in PATTERNS}          # noise seed 42
    cost43 = {p: score['mae_' + tag(p)][:, 1] for p in PATTERNS}
    iu = np.triu_indices(4, 1)
    before = np.c_[sig['kv_cos_k'][:, iu[0], iu[1]], sig['kv_cos_v'][:, iu[0], iu[1]],
                   sig['kv_rel_k'][:, iu[0], iu[1]], sig['kv_rel_v'][:, iu[0], iu[1]]]
    after = np.c_[before, sig['update'].reshape(len(rows), -1)]
    lines = []
    say = lambda *x: lines.append(' '.join(str(v) for v in x))
    parts = [('select', split == 'select'), ('report', split == 'report'), ('plus', split == 'guard')]
    say(f'records: ' + ', '.join(f'{n} {int(m.sum())}' for n, m in parts),
        f'| noise gap (two 4-loop chunks, seeds 42 and 43): {score["noise_gap"].mean():.4f}')

    say('\n1. Cost of every subset of loops: mae to the 4-loop chunk, mean (clustered se)')
    say(f'{"kept loops":<12}' + ''.join(f'{n:>20}' for n, _ in parts))
    for p in PATTERNS:
        mark = '  <- late alignment' if LATE[len(p)] == p else ''
        say(f'{"".join(map(str, p)):<12}' + ''.join(f'{pm(cost[p][m], cluster[m]):>20}' for _, m in parts) + mark)

    say('\n2. How similar are the video keys/values of two loops (cosine, mean over records; report split)')
    m = split == 'report'
    for name in ('kv_cos_k', 'kv_cos_v'):
        say(name, ' '.join(f'{i + 1}-{j + 1}: {sig[name][m][:, i, j].mean():.4f} (sd {sig[name][m][:, i, j].std():.4f})'
                           for i, j in zip(*iu)))
    say('relative update of the action tokens by loop (step 1 | step 2):',
        ' | '.join(' '.join(f'{sig["update"][m][:, s, r].mean():.3f}' for r in range(4)) for s in range(2)))

    say('\n3. Does a signal rank the records by the cost of skipping? Spearman correlation with the cost (report | plus)')
    names = [f'cos_k {i + 1}-{j + 1}' for i, j in zip(*iu)] + [f'cos_v {i + 1}-{j + 1}' for i, j in zip(*iu)]
    feats = np.c_[sig['kv_cos_k'][:, iu[0], iu[1]], sig['kv_cos_v'][:, iu[0], iu[1]]]
    upd = sig['update']
    for p in [c for c in PATTERNS if len(c) == 3]:
        skipped = ({1, 2, 3, 4} - set(p)).pop()
        best = max(range(feats.shape[1]), key=lambda f: abs(spearman(feats[split == 'select', f], cost[p][split == 'select'])))
        text = [f'skip loop {skipped}: strongest K/V signal on select = {names[best]}:']
        for n, mk in parts[1:]:
            text.append(f'{n} {spearman(feats[mk, best], cost[p][mk]):+.3f}')
        text.append('| own update of that loop (step 1):')
        for n, mk in parts[1:]:
            text.append(f'{n} {spearman(upd[mk, 0, skipped - 1], cost[p][mk]):+.3f}')
        text.append('| cost with the other noise seed (ceiling):')
        for n, mk in parts[1:]:
            text.append(f'{n} {spearman(cost43[p][mk], cost[p][mk]):+.3f}')
        say(' '.join(text))

    fit = split == 'select'
    for k in (3, 2):
        pats = [c for c in PATTERNS if len(c) == k]
        C = np.stack([cost[p] for p in pats], 1)
        C43 = np.stack([cost43[p] for p in pats], 1)
        fixed = int(C[fit].mean(0).argmin())
        late = pats.index(LATE[k])
        say(f'\n4.{4 - k} Which {k} loops to keep: mae on the evaluation records, mean (clustered se); '
            f'difference to late alignment in brackets')
        choosers = {'late alignment ' + ''.join(map(str, LATE[k])): lambda X, c: np.full(len(c), late),
                    'best fixed subset on select ' + ''.join(map(str, pats[fixed])): lambda X, c: np.full(len(c), fixed),
                    'ridge on K/V similarity (known before the pass)': None, 'ridge on K/V + loop updates (needs the 4-loop pass)': None,
                    'chosen with the other noise seed': None, 'oracle per record': None}
        for n, mk in parts[1:]:
            say(f'  {n}')
            for label, chooser in choosers.items():
                if label.startswith('ridge on K/V sim'):
                    pick = ridge(before[fit], C[fit], a.lam)(before[mk]).argmin(1)
                elif label.startswith('ridge on K/V +'):
                    pick = ridge(after[fit], C[fit], a.lam)(after[mk]).argmin(1)
                elif label.startswith('chosen with'):
                    pick = C43[mk].argmin(1)
                elif label.startswith('oracle'):
                    pick = C[mk].argmin(1)
                else:
                    pick = chooser(None, C[mk])
                got = C[mk][np.arange(mk.sum()), pick]
                share = ' '.join(f'{"".join(map(str, pats[i]))}:{(pick == i).mean() * 100:.0f}%' for i in range(len(pats)) if (pick == i).any())
                say(f'    {label:<52} {pm(got, cluster[mk])}  [{pm(got - C[mk][:, late], cluster[mk])}]  picks {share}')

    say('\n5. Skip or not: run 3 loops (late alignment) on the share of records a decider ranks cheapest, 4 loops on the rest.'
        '\n   Mean mae over all records (4 loops cost 0 by definition); a random choice at the same share costs share x mean.')
    c3 = cost[LATE[3]]
    models = {'K/V similarity (before the pass)': ridge(before[fit], c3[fit], a.lam), 'K/V + loop updates': ridge(after[fit], c3[fit], a.lam)}
    for n, mk in parts[1:]:
        say(f'  {n}: mean cost of always 3 loops {c3[mk].mean():.4f}')
        say(f'    {"share skipped":<34}' + ''.join(f'{s:>10.0%}' for s in (0.25, 0.5, 0.75)))
        orders = {'random': None, **{name: f(mk_feats).argsort() for name, f, mk_feats in
                                     ((nm, fn, (before if nm.startswith('K/V sim') else after)[mk]) for nm, fn in models.items())},
                  'other noise seed': cost43[LATE[3]][mk].argsort(), 'oracle': c3[mk].argsort()}
        for name, order in orders.items():
            cells = []
            for s in (0.25, 0.5, 0.75):
                take = int(round(s * mk.sum()))
                cells.append(s * c3[mk].mean() if order is None else c3[mk][order[:take]].sum() / mk.sum())
            say(f'    {name:<34}' + ''.join(f'{c:>10.4f}' for c in cells))
    text = '\n'.join(lines)
    Path(str(out) + '.txt').write_text(text + '\n')
    print(text)


LADDER = [(2,), (2, 3), (2, 3, 4), (1, 2, 3, 4)]     # the cheapest subset found for 1, 2 and 3 loops, then all 4


def decide_run(a):
    """Costs of the ladder of budgets and the features of a decider, for the fit, select and report records."""
    from lwm.rewrite.remote import run_engine
    out = Path(a.out + '_decide')
    rows = [r for r in rec.assign(rec.index_pool('lib', str(ROOT / POOLS['lib']))) if r['split'] in ('fit', 'select', 'report')]
    (out.parent / (out.name + '.index.json')).write_text(json.dumps(rows))
    ids = [r['id'] for r in rows]
    full = {'lib': str(ROOT / POOLS['lib'])}
    sides = [dict(name=tag(p), loops=len(p), loop_slots=list(p)) for p in LADDER[:3]]
    requests = [dict(type='score', pools=full, records=ids, sides=sides, seeds=[42, 43], out=str(out) + '.score.npz'),
                dict(type='signals', pools=full, records=ids, out=str(out) + '.signals.npz'),
                dict(type='read', pools=full, records=ids, side=dict(name='original', loops=4), what=['pre'],
                     out=str(out) + '.pre.npz')]
    for r in run_engine(requests, Path(str(out) + '.req.json'), a.gpu):
        print({k: v for k, v in r.items() if k != 'arrays'})
        if not r['ok']:
            raise SystemExit(r['error'])


def decide_report(a):
    """How many loops does an observation need? A ridge decider on features known before the core loops run."""
    out = Path(a.out + '_decide')
    rows = json.loads((out.parent / (out.name + '.index.json')).read_text())
    score, sig, pre = (dict(np.load(str(out) + f'.{x}.npz')) for x in ('score', 'signals', 'pre'))
    split, cluster = np.array([r['split'] for r in rows]), score['cluster']
    n = len(rows)
    C = np.c_[np.stack([score['mae_' + tag(p)][:, 0] for p in LADDER[:3]], 1), np.zeros(n)]      # cost of 1, 2, 3, 4 loops
    C43 = np.c_[np.stack([score['mae_' + tag(p)][:, 1] for p in LADDER[:3]], 1), np.zeros(n)]
    iu = np.triu_indices(4, 1)
    kv = np.c_[sig['kv_cos_k'][:, iu[0], iu[1]], sig['kv_cos_v'][:, iu[0], iu[1]]]
    state = pre['pre.s0'].astype(np.float32)
    task = np.array([f"{r['suite']}/{r['task']}" for r in rows])
    names = sorted(set(task))
    onehot = (task[:, None] == np.array(names)[None]).astype(np.float32)
    query = np.array([[r['query'], r['query'] ** 2] for r in rows], np.float32)
    feature_sets = {'K/V similarity between loops (12 numbers)': kv,
                    'task identity and query index': np.c_[onehot, query],
                    'action tokens after the 3 pre blocks (512 numbers)': state,
                    'all of these': np.c_[kv, onehot, query, state]}
    fit, sel, rep = split == 'fit', split == 'select', split == 'report'
    lines = []
    say = lambda *x: lines.append(' '.join(str(v) for v in x))
    say(f'records: fit {fit.sum()}, select {sel.sum()}, report {rep.sum()} | ladder: ' +
        ', '.join(f'{len(p)} loops = video loops {"".join(map(str, p))}' for p in LADDER))
    say('mean cost on report (mae to the 4-loop chunk): ' + ', '.join(f'{k + 1} loops {C[rep, k].mean():.4f}' for k in range(3)))
    predictors = {}
    say('\n1. Predicting the cost of a budget per record (report split): Spearman of prediction and cost')
    say(f'{"features":<52}' + ''.join(f'{f"{k} loops":>10}' for k in (1, 2, 3)))
    for label, X in feature_sets.items():
        lam = min(a.lams, key=lambda l: ((ridge(X[fit], C[fit, :3], l)(X[sel]) - C[sel, :3]) ** 2).mean())
        predictors[label] = ridge(X[fit | sel], C[fit | sel, :3], lam)(X)
        say(f'{label:<52}' + ''.join(f'{spearman(predictors[label][rep, k], C[rep, k]):>10.3f}' for k in range(3)) + f'   (lambda {lam:g})')
    label = 'the same 512 numbers, kernel ridge'
    grid = [(g, l) for g in (1, 4, 16, 64) for l in (0.01, 0.1, 1)]
    g, l = min(grid, key=lambda gl: ((kernel_ridge(state[fit], C[fit, :3], *gl)(state[sel]) - C[sel, :3]) ** 2).mean())
    predictors[label] = kernel_ridge(state[fit | sel], C[fit | sel, :3], g, l)(state)
    feature_sets[label] = state
    say(f'{label:<52}' + ''.join(f'{spearman(predictors[label][rep, k], C[rep, k]):>10.3f}' for k in range(3)) + f'   (gamma {g:g}, lambda {l:g})')
    say(f'{"the cost with another noise seed (ceiling)":<52}' + ''.join(f'{spearman(C43[rep, k], C[rep, k]):>10.3f}' for k in range(3)))

    say('\n2. Skip or not: 3 loops on the share of records ranked cheapest, 4 loops on the rest; mean mae over all report records')
    shares = (0.25, 0.5, 0.75)
    say(f'{"ranking":<52}' + ''.join(f'{s:>10.0%}' for s in shares) + '   share of the oracle gain at 50%')
    c3 = C[rep, 2]
    def curve(order):
        return [c3[order[:int(round(s * rep.sum()))]].sum() / rep.sum() for s in shares]
    random_, oracle = [s * c3.mean() for s in shares], curve(c3.argsort())
    say(f'{"random":<52}' + ''.join(f'{c:>10.4f}' for c in random_))
    for label in feature_sets:
        got = curve(predictors[label][rep, 2].argsort())
        say(f'{label:<52}' + ''.join(f'{c:>10.4f}' for c in got) + f'   {(random_[1] - got[1]) / (random_[1] - oracle[1]):.0%}')
    say(f'{"another noise seed":<52}' + ''.join(f'{c:>10.4f}' for c in curve(C43[rep, 2].argsort())))
    say(f'{"oracle":<52}' + ''.join(f'{c:>10.4f}' for c in oracle))

    say('\n3. How many loops: the smallest budget whose predicted cost is under a threshold (4 loops if none); report split.'
        '\n   "static" is the cost of mixing the two neighbouring fixed budgets at random to the same mean number of loops.')
    static = lambda loops: float(np.interp(loops, [1, 2, 3, 4], C[rep].mean(0)))
    say(f'{"decider":<52}{"threshold":>10}{"loops":>8}{"mae":>9}{"static":>9}{"saved":>8}')
    for label in list(feature_sets)[3:] + ['oracle']:
        P = C[rep, :3] if label == 'oracle' else predictors[label][rep]
        for q in (0.03, 0.04, 0.05, 0.06):
            pick = np.where((P <= q).any(1), (P <= q).argmax(1), 3)
            loops, got = pick.mean() + 1, C[rep][np.arange(rep.sum()), pick]
            m, se = clustered(got, cluster[rep])
            say(f'{label:<52}{q:>10.2f}{loops:>8.2f}{m:>9.4f}{static(loops):>9.4f}{1 - m / static(loops):>8.0%}')
    text = '\n'.join(lines)
    Path(str(out) + '.txt').write_text(text + '\n')
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('run', 'report', 'decide-run', 'decide-report'))
    p.add_argument('--lams', type=lambda x: [float(v) for v in x.split(',')], default=[1, 10, 100, 1000, 10000])
    p.add_argument('--out', default='results/q2/skip')
    p.add_argument('--gpu', type=int, default=5)
    p.add_argument('--plus-records', type=int, default=1500)
    p.add_argument('--lam', type=float, default=10.0)
    a = p.parse_args()
    {'run': run, 'report': report, 'decide-run': decide_run, 'decide-report': decide_report}[a.command](a)


if __name__ == '__main__':
    main()
