#!/usr/bin/env python3
"""Arm C, offline part: fit gradient-free edits that let the fixed LoopedWAM run with fewer action loops, and
measure how close the edited model's actions are to its own 4-loop actions.

    CUDA_VISIBLE_DEVICES=8 $LWM_PY -m lwm.armc_fit --states data/states/fixed_k4_n2_reset7 --out results/armc/offline

Data: query observations saved by `lwm.libero_eval --init reset --save-queries` (initial states drawn by the task's
placement sampler, none of the 50 official evaluation states). Split by episode within every task:
episodes 0-4 fit, 5 select hyperparameters, 6-7 test. Everything is at 2 denoising steps.

Rows (k = executed core loops):
    unedited     pre -> last k loops -> coda (LoopedWAM-E's late alignment), no change
    B1 gain      state after the core <- pre + g (core - pre); g from a grid on the select split
    B2 one-loop  first k-1 loops, ridge map to the state before the last loop of the 4-loop pass, then loop 4
    B3 end map   last k loops, then a ridge map to the state after loop 4 (full rank and reduced rank)
    C1 tied      one change of the last feed-forward matrix of the tied core (and its bias), active in every loop,
                 fitted so that the state after the core matches the 4-loop state for every loop count of an
                 objective (--objectives, e.g. "2" or "1,2,3,4"). Forms: full matrix, rank r, and a constant shift
                 (bias only), the forms of Unifiedmodel-Rewrite step 8. B2 and B3 add matrices next to the model;
                 C1 adds none.
    B5 random    a random matrix of the same rank and norm as C1 in the same place
Metric: mean absolute difference between the edited chunk and the fixed model's (4 loops, 2 steps) chunk over the 10
executed actions, in normalized action units, with the same noise; "x noise" divides by the difference between two
4-loop chunks from different noise draws; "grip" is the agreement of the binarized gripper command.

The video cache is the expensive part of a batch, so the script passes over the data as few times as possible:
one pass over fit for all maps and round 1 of every C1 edit, one pass over select, then for each further C1 round one
pass over fit and one over select, and one pass over test.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from lwm.budget_policy import BudgetPolicy
from lwm.edits import LAST_CORE, FixedContext, late, plain

STEPS = 2
EXECUTED = 10
FF = f'blocks.{LAST_CORE}.ffn.2'


def load_states(folder):
    """-> list of dicts(image uint8 [3, 224, 448], state, instruction, split)."""
    items = []
    for path in sorted(glob.glob(os.path.join(folder, '*.npz'))):
        with np.load(path, allow_pickle=False) as d:    # read each array once: indexing an NpzFile reloads it
            episode, image, state, instruction = d['episode'], d['image'], d['state'], str(d['instruction'])
        for i, e in enumerate(episode.tolist()):
            items.append(dict(image=image[i], state=state[i], instruction=instruction,
                              split='fit' if e <= 4 else 'select' if e == 5 else 'test'))
    return items


class Bench:
    def __init__(self, policy, items, batch=32):
        self.policy, self.items, self.batch = policy, items, batch
        self.model = policy.models['fixed']

    def batches(self, split):
        """-> (context, noise, second noise draw) per batch of the split."""
        chosen = [x for x in self.items if x['split'] == split]
        for lo in range(0, len(chosen), self.batch):
            part = chosen[lo:lo + self.batch]
            images = np.stack([x['image'] for x in part]).astype(np.float32) / 127.5 - 1
            image, proprio, context, mask, noise = self.policy.inputs(
                'fixed', images, [x['state'] for x in part], [x['instruction'] for x in part], [42] * len(part))
            other = torch.stack([self.policy.noise(43, self.model.action_dim)] * len(part)).to(noise.device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ctx = FixedContext(self.model, self.model.encode_image(image), proprio, context, mask)
            yield ctx, noise, other

    def gripper(self, z):
        """Binarized gripper command of the executed actions (LIBERO: sign(1 - 2 g) of the denormalized action)."""
        return self.policy.norm['fixed']['action'].backward(z[:, :EXECUTED].cpu())[..., 6] > 0.5

    def reference(self, ctx, noise):
        """The 4-loop pass with one trace per step."""
        traces = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = ctx.rollout(noise, STEPS, plain(4), traces=traces)
        return z.float(), traces

    def run(self, ctx, noise, edit, traces=None, inputs=None):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return ctx.rollout(noise, STEPS, edit, traces=traces, inputs=inputs).float()

    def evaluate(self, edits, split='test'):
        """({name: dict(mae, x_noise, grip)}, number of queries) for a dict of edits, in one pass over the split."""
        sums = {name: [0.0, 0.0] for name in edits}
        noise_gap, n = 0.0, 0
        for ctx, noise, other in self.batches(split):
            ref, _ = self.reference(ctx, noise)
            alt, _ = self.reference(ctx, other)
            noise_gap += float((alt[:, :EXECUTED] - ref[:, :EXECUTED]).abs().mean((1, 2)).sum())
            grip = self.gripper(ref)
            for name, edit in edits.items():
                out = self.run(ctx, noise, edit)
                sums[name][0] += float((out[:, :EXECUTED] - ref[:, :EXECUTED]).abs().mean((1, 2)).sum())
                sums[name][1] += float((self.gripper(out) == grip).float().mean(1).sum())
            n += len(noise)
        return {name: dict(mae=s[0] / n, x_noise=s[0] / max(noise_gap, 1e-12), grip=s[1] / n)
                for name, s in sums.items()}, n


# ------------------------------------------------------------------------------------------------- fitting
class Moments:
    """Streaming second moments for a ridge regression y ~ [x, 1]."""

    def __init__(self, d_in, d_out, device):
        self.xx = torch.zeros(d_in + 1, d_in + 1, dtype=torch.float64, device=device)
        self.xy = torch.zeros(d_in + 1, d_out, dtype=torch.float64, device=device)

    def add(self, x, y):
        x = x.float().reshape(-1, x.shape[-1]).double()
        y = y.float().reshape(-1, y.shape[-1]).double()
        x = torch.cat((x, torch.ones(len(x), 1, dtype=x.dtype, device=x.device)), 1)
        self.xx += x.T @ x
        self.xy += x.T @ y

    def solve(self, lam, rank=None):
        """Ridge solution W [d_in + 1, d_out] (last row: bias) with penalty lam * mean diagonal on the weights;
        reduced-rank regression if `rank` is given."""
        d = self.xx.shape[0] - 1
        reg = torch.zeros_like(self.xx)
        reg[:d, :d] = torch.eye(d, dtype=torch.float64, device=self.xx.device) * lam * self.xx.diagonal()[:d].mean()
        W = torch.linalg.solve(self.xx + reg, self.xy)
        if rank is not None and rank < W.shape[1]:
            _, vectors = torch.linalg.eigh(W.T @ self.xx @ W)       # second moment of the fitted values
            V = vectors[:, -rank:]
            W = W @ V @ V.T
        return W


def affine(W):
    """W [d + 1, d] of a residual fit (y - x ~ [x, 1]) -> (M, b) with y = x @ M + b."""
    d = W.shape[1]
    return (torch.eye(d, dtype=torch.float64, device=W.device) + W[:d]).float().cpu(), W[d].float().cpu()


def map_edit(kind, k, lam, rank, moments):
    """B2 (kind 'one-loop') or B3 (kind 'end') for k executed loops from per-step moments: one map per step.

    end:       source = state after the k late-aligned loops, target = state after loop 4, map after loop k.
    one-loop:  the first k-1 loops are those of the 4-loop pass, so source = its state after loop k-1 (after the
               pre blocks for k = 1), target = its state after loop 3; the map is followed by loop 4.
    """
    if kind == 'end':
        edit = dict(name=f'B3_end_k{k}_' + (f'r{rank}' if rank else 'full'), loops=k, loop_slots=late(k), maps={},
                    gain=None, weights={}, lam=lam)
        at = k
    else:
        edit = dict(name=f'B2_oneloop_k{k}', loops=k, loop_slots=list(range(1, k)) + [4], maps={}, gain=None,
                    weights={}, lam=lam)
        at = k - 1
    for j in range(STEPS):
        edit['maps'][(j, at)] = affine(moments[j].solve(lam, rank))
    return edit


class TiedMoments:
    """Moments for one update of the tied feed-forward matrix. For every counted application (the last one of a
    pass with k loops, at step j) with layer input a, gate g_j and block output `out`, the update D solves
    g_j * (a D) ~ target - out, channel by channel: only the direct effect of the last application is counted, so
    the fit is repeated (rounds) from the edited model."""

    def __init__(self, d_in, d_out, device):
        self.d_in, self.d_out = d_in, d_out
        self.xx = torch.zeros(STEPS, d_in + 1, d_in + 1, dtype=torch.float64, device=device)
        self.xr = torch.zeros(STEPS, d_in + 1, d_out, dtype=torch.float64, device=device)
        self.gate = torch.zeros(STEPS, d_out, dtype=torch.float64, device=device)

    def add(self, j, last, target):
        a = last['a'].float().reshape(-1, self.d_in).double()
        a = torch.cat((a, torch.ones(len(a), 1, dtype=a.dtype, device=a.device)), 1)
        self.xx[j] += a.T @ a
        self.xr[j] += a.T @ (target.float() - last['out'].float()).reshape(-1, self.d_out).double()
        self.gate[j] = last['gate'].float().reshape(-1, self.d_out)[0].double()   # the same for all items and tokens

    def solve(self, lam):
        """D [d_in + 1, d_out] (last row: bias). For channel c: (sum_j g_jc^2 (XX_j + ridge)) w_c = sum_j g_jc XR_j[:, c].
        With two steps the two matrices are diagonalized together once (XX_0 + ridge = L L^T,
        L^-1 (XX_1 + ridge) L^-T = Q diag(e) Q^T), which replaces one 2049 x 2049 solve per channel."""
        assert STEPS == 2
        d, g, xx, xr = self.d_in, self.gate, self.xx, self.xr
        ridge = torch.zeros_like(xx[0])
        ridge[:d, :d] = torch.eye(d, dtype=torch.float64, device=xx.device) * lam * xx[:, :d, :d].diagonal(dim1=1, dim2=2).mean()
        ridge[d, d] = 1e-9 * xx[:, d, d].mean()
        L = torch.linalg.cholesky(xx[0] + ridge)
        C = torch.linalg.solve_triangular(L, xx[1] + ridge, upper=False)
        C = torch.linalg.solve_triangular(L, C.T, upper=False).T
        e, Q = torch.linalg.eigh((C + C.T) / 2)
        y = Q.T @ torch.linalg.solve_triangular(L, g[0][None, :] * xr[0] + g[1][None, :] * xr[1], upper=False)
        y = y / (g[0][None, :] ** 2 + g[1][None, :] ** 2 * e[:, None])
        return torch.linalg.solve_triangular(L.T, Q @ y, upper=True)

    def shift(self):
        """The bias-only update: b_c = sum_j g_jc sum(r_c) / sum_j g_jc^2 n_j."""
        d = self.d_in
        return (self.gate * self.xr[:, d, :]).sum(0) / (self.gate ** 2 * self.xx[:, d, d][:, None]).sum(0)

    def input_cov(self):
        return self.xx.sum(0)[:self.d_in, :self.d_in]


def tied_edit(name, objective, form, lam):
    layer_in, layer_out = 2048, 512
    return dict(name=name, objective=list(objective), form=form, lam=lam, loops=None, loop_slots=None, maps={},
                gain=None, rounds=0,
                weights={f'{FF}.weight': torch.zeros(layer_out, layer_in), f'{FF}.bias': torch.zeros(layer_out)})


def tied_update(edit, moments, step_size=1.0):
    """One round: the edit plus the closed-form update from `moments` (collected with this edit applied), then the
    projection onto the edit's form ('full', 'shift' or a rank)."""
    dev = moments.xx.device
    w = edit['weights'][f'{FF}.weight'].to(dev).double()
    b = edit['weights'][f'{FF}.bias'].to(dev).double()
    if edit['form'] == 'shift':
        b = b + step_size * moments.shift()
    else:
        delta = moments.solve(edit['lam'])
        w = w + step_size * delta[:moments.d_in].T
        b = b + step_size * delta[moments.d_in]
        if edit['form'] != 'full':
            _, vectors = torch.linalg.eigh(w @ moments.input_cov() @ w.T)   # second moment of the change's output
            V = vectors[:, -int(edit['form']):]
            w = V @ V.T @ w
    return dict(edit, rounds=edit['rounds'] + 1,
                weights={f'{FF}.weight': w.float().cpu(), f'{FF}.bias': b.float().cpu()})


def random_like(edit, seed=0):
    """B5: a random change of the same rank and Frobenius norm in the same place (bias change kept at zero)."""
    w = edit['weights'][f'{FF}.weight']
    rank = w.shape[0] if edit['form'] == 'full' else int(edit['form'])
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(w.shape[0], rank, generator=g) @ torch.randn(rank, w.shape[1], generator=g)
    r = r * (w.norm() / r.norm())
    return dict(edit, name='B5_random_like_' + edit['name'],
                weights={f'{FF}.weight': r, f'{FF}.bias': torch.zeros_like(edit['weights'][f'{FF}.bias'])})


def at_loops(edit, k):
    return dict(edit, name=f"{edit['name']}@k{k}", loops=k, loop_slots=late(k))


def collect_tied(bench, ctx, noise, ref, edit, moments):
    """Add one batch to the moments of a tied edit: one teacher-forced pass per loop count of its objective."""
    inputs = [t['z'] for t in ref]
    for k in edit['objective']:
        traces = []
        bench.run(ctx, noise, at_loops(edit, k), traces=traces, inputs=inputs)
        for j in range(STEPS):
            moments.add(j, traces[j]['last'][-1], ref[j]['loop'][3])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--states', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--models', default=os.environ.get('LWM_MODELS', 'models'))
    p.add_argument('--text-cache', default='data/text_cache')
    p.add_argument('--loops', default='1,2,3', help='loop counts for the unedited rows and the maps')
    p.add_argument('--objectives', default='2;1;1,2,3,4', help='loop counts each C1 edit is fitted for, ";" between edits')
    p.add_argument('--forms', default='full,16,1,shift')
    p.add_argument('--map-ranks', default='16,1')
    p.add_argument('--lams', default='1e-3,1e-2,1e-1,1,10')
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--align', default='', help='video loops read with k executed loops in place of the last k, '
                                               'e.g. "2:2,3;1:2" (found cheaper by lwm.skip_signal)')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--every', type=int, default=1, help='use every n-th query (for a quick run)')
    a = p.parse_args()
    if a.align:
        import lwm.edits
        lwm.edits.ALIGN.update({int(k): [int(x) for x in v.split(',')]
                                for k, v in (item.split(':') for item in a.align.split(';'))})
    out = Path(a.out)
    (out / 'edits').mkdir(parents=True, exist_ok=True)
    models = Path(a.models)
    policy = BudgetPolicy(str(models / 'Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'), a.text_cache,
                          fixed=str(models / 'LoopedWAM/libero/LoopedWAM/policy.pt'))
    items = load_states(a.states)[::a.every]
    bench = Bench(policy, items, a.batch)
    counts = {s: sum(x['split'] == s for x in items) for s in ('fit', 'select', 'test')}
    start = time.time()

    def say(**kw):
        print(json.dumps(dict(minutes=round((time.time() - start) / 60, 1), **kw)), flush=True)

    say(queries=counts)
    ks = [int(k) for k in a.loops.split(',')]
    lams = [float(x) for x in a.lams.split(',')]
    map_ranks = [None] + [int(r) for r in a.map_ranks.split(',') if r]
    objectives = [tuple(int(k) for k in o.split(',')) for o in a.objectives.split(';')]
    forms = a.forms.split(',')
    dev = policy.device
    tag = lambda o: 'k' + ''.join(map(str, o))

    # ---- pass 1 over fit: moments of all maps and of round 1 of every objective (all start from the unedited model)
    end = {k: [Moments(512, 512, dev) for _ in range(STEPS)] for k in ks}
    one = {k: [Moments(512, 512, dev) for _ in range(STEPS)] for k in ks}
    first = {o: TiedMoments(2048, 512, dev) for o in objectives}
    needed = sorted(set(ks) | {k for o in objectives for k in o})
    for ctx, noise, _ in bench.batches('fit'):
        _, ref = bench.reference(ctx, noise)
        inputs = [t['z'] for t in ref]
        for k in needed:
            if k == 4:
                traces = ref
            else:
                traces = []
                bench.run(ctx, noise, plain(k), traces=traces, inputs=inputs)
            for j in range(STEPS):
                if k in ks:
                    source = traces[j]['loop'][-1].float()
                    end[k][j].add(source, ref[j]['loop'][3].float() - source)
                    source = (ref[j]['pre'] if k == 1 else ref[j]['loop'][k - 2]).float()
                    one[k][j].add(source, ref[j]['loop'][2].float() - source)
                for o in objectives:
                    if k in o:
                        first[o].add(j, traces[j]['last'][-1], ref[j]['loop'][3])
    say(done='fit pass 1')

    # ---- candidates; one pass over select picks every hyperparameter
    groups = {}                                           # row name -> list of candidate edits
    for k in ks:
        groups[f'B1_gain_k{k}'] = [dict(plain(k, f'B1_gain_k{k}'), gain=g) for g in (1.25, 1.5, 1.75, 2.0, 3.0, 4.0)]
        groups[f'B2_oneloop_k{k}'] = [map_edit('one-loop', k, lam, None, one[k]) for lam in lams]
        for rank in map_ranks:
            c = [map_edit('end', k, lam, rank, end[k]) for lam in lams]
            groups[c[0]['name']] = c
    for o in objectives:
        groups[f'C1_{tag(o)}_full'] = [tied_update(tied_edit(f'C1_{tag(o)}_full', o, 'full', lam), first[o]) for lam in lams]
    del end, one
    runs = {}
    for name, candidates in groups.items():
        for i, c in enumerate(candidates):
            for k in (c.get('objective') or [c['loops']]):
                runs[f'{name}#{i}@{k}'] = at_loops(c, k) if c.get('objective') else c
    scores, _ = bench.evaluate(runs, split='select')
    chosen, selection = {}, {}
    for name, candidates in groups.items():
        per = [float(np.mean([scores[f'{name}#{i}@{k}']['mae'] for k in (c.get('objective') or [c['loops']])]))
               for i, c in enumerate(candidates)]
        chosen[name] = candidates[int(np.argmin(per))]
        selection[name] = dict(select_mae=[round(x, 5) for x in per], picked=int(np.argmin(per)),
                               lam=chosen[name].get('lam'), gain=chosen[name].get('gain'))
    say(done='select pass 1', selection={n: (s['lam'] if s['lam'] is not None else s['gain']) for n, s in selection.items()})

    # ---- C1 families: every form at the objective's chosen ridge strength. A round moves an edit only if the
    # select error falls (step 1 or 0.5 of the closed-form update); otherwise the edit is final.
    def objective_score(scores, name, edit):
        return float(np.mean([scores[f'{name}@{k}']['mae'] for k in edit['objective']]))

    family = {}                                           # name -> dict(edit, score, final, log)
    for o in objectives:
        full = chosen.pop(f'C1_{tag(o)}_full')
        for form in forms:
            name = f'C1_{tag(o)}_' + (form if form in ('full', 'shift') else f'r{form}')
            edit = dict(full, name=name) if form == 'full' else tied_update(tied_edit(name, o, form, full['lam']), first[o])
            family[name] = dict(edit=edit, score=None, final=False, log=[])
    del first
    scores, _ = bench.evaluate({f'{n}@{k}': at_loops(f['edit'], k) for n, f in family.items()
                                for k in f['edit']['objective']}, split='select')
    for n, f in family.items():
        f['score'] = objective_score(scores, n, f['edit'])
        f['log'].append(round(f['score'], 5))
    say(done='round 1', select={n: f['log'] for n, f in family.items()})
    for r in range(2, a.rounds + 1):
        active = {n: f for n, f in family.items() if not f['final']}
        if not active:
            break
        moments = {n: TiedMoments(2048, 512, dev) for n in active}
        for ctx, noise, _ in bench.batches('fit'):
            _, ref = bench.reference(ctx, noise)
            for n, f in active.items():
                collect_tied(bench, ctx, noise, ref, f['edit'], moments[n])
        candidates = {(n, step): tied_update(f['edit'], moments[n], step) for n, f in active.items() for step in (1.0, 0.5)}
        del moments
        scores, _ = bench.evaluate({f'{n}/{step}@{k}': at_loops(c, k) for (n, step), c in candidates.items()
                                    for k in c['objective']}, split='select')
        for n, f in active.items():
            values = {step: objective_score(scores, f'{n}/{step}', candidates[n, step]) for step in (1.0, 0.5)}
            step = min(values, key=values.get)
            f['log'].append({str(k): round(v, 5) for k, v in values.items()})
            if values[step] < f['score']:
                f['edit'], f['score'] = candidates[n, step], values[step]
            else:
                f['final'] = True
        say(done=f'round {r}', select={n: f['log'] for n, f in family.items()})

    # ---- test
    final = {}
    for k in ks:
        final[f'unedited_k{k}'] = plain(k)
    for name, edit in chosen.items():
        final[name] = edit
        torch.save(edit, out / 'edits' / f'{name}.pt')
    for n, f in family.items():
        best = f['edit']
        selection[n] = dict(rounds=f['log'], picked_round=best['rounds'], lam=best['lam'], select_mae=round(f['score'], 5),
                            norm=round(float(best['weights'][f'{FF}.weight'].norm()), 3))
        for k in (1, 2, 3, 4):
            final[f'{n}@k{k}'] = at_loops(best, k)
            if k in best['objective']:
                torch.save(final[f'{n}@k{k}'], out / 'edits' / f'{n}@k{k}.pt')
        if best['form'] != 'shift':
            k = best['objective'][0]
            final[f'B5_random_like_{n}@k{k}'] = at_loops(random_like(best), k)
            torch.save(final[f'B5_random_like_{n}@k{k}'], out / 'edits' / f'B5_random_like_{n}@k{k}.pt')
    results, n = bench.evaluate(final, split='test')
    layer_norm = float(bench.model.action_expert.blocks[LAST_CORE].ffn[2].weight.norm())
    (out / 'offline.json').write_text(json.dumps(dict(test_queries=n, queries=counts, layer_norm=layer_norm,
                                                      results=results, selection=selection), indent=1))
    print(f'\ntest split, {n} queries; reference = fixed model, 4 loops, {STEPS} steps; layer norm {layer_norm:.1f}')
    print(f"{'row':34s} {'mae':>8s} {'x noise':>8s} {'grip':>6s}")
    for name, r in results.items():
        print(f"{name:34s} {r['mae']:8.4f} {r['x_noise']:8.2f} {r['grip']:6.3f}")
    say(done='test')


if __name__ == '__main__':
    with torch.inference_mode():
        main()
