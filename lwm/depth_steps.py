#!/usr/bin/env python3
"""The executed loops as integration steps in depth: a step size per loop (offline).

    python -m lwm.depth_steps run    [--gpu 5] [--out results/loopflow/depth_steps]
    python -m lwm.depth_steps report [--out results/loopflow/depth_steps]

The fixed LoopedWAM with fewer loops needs its core update scaled (one gain: 1.75 at 2 loops, 1.3 at 3). Here every
executed loop gets its own factor, in two forms (lwm.edits): `steps`, where a loop's scaled output is what the next
loop reads, and `mix`, where the loops run unchanged and their updates are summed with weights at the end. Scored on
the select split (the records of results/q2/align_gain2.req.json) as mae to the unedited 4-loop chunk.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOLS = {'lib': str(ROOT / 'data/states/fixed_k4_n2_reset7'), 'plus': str(ROOT / 'data/states/plus_guard_fixed_k4_n2')}
GRID2 = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
GRID3 = (1.0, 1.3, 1.6)


def sides():
    out = []
    for form in ('steps', 'mix'):
        for a, b in itertools.product(GRID2, GRID2):
            out.append({'name': f's23_{form}_{a}_{b}', 'loops': 2, 'loop_slots': [2, 3], form: [a, b]})
        for a, b in itertools.product(GRID2, GRID2):
            if form == 'mix' and a in (1.0, 1.5, 2.0, 2.5) and b in (1.0, 1.5, 2.0, 2.5):
                out.append({'name': f's24_{form}_{a}_{b}', 'loops': 2, 'loop_slots': [2, 4], form: [a, b]})
        for g in itertools.product(GRID3, GRID3, GRID3):
            out.append({'name': f's123_{form}_' + '_'.join(map(str, g)), 'loops': 3, 'loop_slots': [1, 2, 3], form: list(g)})
    return out


def clustered(x, cluster):
    groups = {}
    for v, c in zip(x, cluster):
        groups.setdefault(c, []).append(v)
    sums = np.array([np.sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    mean = sums.sum() / counts.sum()
    g = len(groups)
    se = np.sqrt(g / (g - 1) * np.sum((sums - mean * counts) ** 2)) / counts.sum()
    return mean, se


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('run', 'report'))
    p.add_argument('--out', default='results/loopflow/depth_steps')
    p.add_argument('--gpu', type=int, default=5)
    a = p.parse_args()
    out = ROOT / a.out
    if a.command == 'run':
        from lwm.rewrite.remote import run_engine
        records = json.load(open(ROOT / 'results/q2/align_gain2.req.json'))[0]['records']
        request = {'type': 'score', 'pools': POOLS, 'records': records, 'sides': sides(), 'seeds': [42],
                   'out': str(out) + '.npz'}
        for r in run_engine([request], Path(str(out) + '.req.json'), a.gpu):
            print({k: v for k, v in r.items() if k not in ('records', 'sides', 'pools')})
        return
    d = np.load(str(out) + '.npz', allow_pickle=True)
    cluster = d['cluster']
    rows = []
    for key in d.files:
        if key.startswith('mae_'):
            name = key[4:]
            mean, se = clustered(d[key][:, 0], cluster)
            rows.append((name, mean, se, float(d['grip_' + name][:, 0].mean())))
    lines = [f'select split, {len(cluster)} records: mae to the 4-loop chunk, mean (clustered se); gripper agreement']
    for prefix in ('s23_steps', 's23_mix', 's24_mix', 's123_steps', 's123_mix'):
        part = sorted((r for r in rows if r[0].startswith(prefix + '_')), key=lambda r: r[1])
        equal = [r for r in part if len(set(r[0].split('_')[2:])) == 1]
        lines.append(f'\n{prefix}: best 6 of {len(part)}, then the best with one factor for all loops')
        for name, mean, se, grip in part[:6] + sorted(equal, key=lambda r: r[1])[:1]:
            lines.append(f'{name:28s} {mean:.4f} ({se:.4f})  grip {grip:.4f}')
    text = '\n'.join(lines)
    Path(str(out) + '.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
