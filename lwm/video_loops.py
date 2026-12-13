#!/usr/bin/env python3
"""E2: can the video branch of the fixed LoopedWAM run fewer of its 4 core loops?

    $LWM_PY -m lwm.video_loops run --gpu 6          # offline scores and latency on a server03 card
    $LWM_PY -m lwm.video_loops report               # tables (CPU)
    $LWM_PY -m lwm.video_loops edits                # edit files for closed loop: results/e2/edits/<action>_<video>.pt

The video expert runs once per observation (3 pre blocks, 4 loops of the 6 tied core blocks, 3 coda blocks) and the
action pass reads its cached keys/values. A video setting lists, for each of the 4 loop positions of that cache, the
executed video loop that fills it (lwm.edits.video_cache): 1233 runs 3 loops and position 4 reuses loop 3; 1222 runs
2; 1122 runs 2 and repeats each; 1111 runs 1. The coda always runs, on the state after the last executed loop.
Each action budget of the ladder (k4 unedited; k3 and k2 with alignment and gain; k1 with the closed-form rewrite)
is scored with each video setting: mae to the chunk of the unedited model with 4 action and 4 video loops over the
10 executed actions, same noise; standard errors clustered by episode. Records as in lwm.skip_signal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lwm.rewrite import records as rec
from lwm.rewrite.stats import clustered
from lwm.skip_signal import POOLS

ROOT = Path(__file__).resolve().parents[1]
ACTION = {'k4': dict(loops=4),
          'k3': dict(loops=3, file='results/q2/edits/align_k3_123_g1.3.pt'),
          'k2': dict(loops=2, file='results/q2/edits/align_k2_23_g1.75.pt'),
          'k1': dict(loops=1, file='results/armc/offline_align/edits/A_C1_k1_full@k1.pt')}
VIDEO = {'v4': None, 'v3': [1, 2, 3, 3], 'v2': [1, 2, 2, 2], 'v2r': [1, 1, 2, 2], 'v1': [1, 1, 1, 1]}


def sides():
    out = []
    for a, spec in ACTION.items():
        for v, video in VIDEO.items():
            side = dict(name=f'{a}_{v}', loops=spec['loops'])
            if spec.get('file'):
                side['file'] = str(ROOT / spec['file'])
            if video:
                side['video'] = video
            out.append(side)
    return out


def run(a):
    from lwm.rewrite.remote import run_engine
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pools = {n: f for n, f in POOLS.items() if (ROOT / f).is_dir()}
    rows = rec.assign([r for name, folder in pools.items() for r in rec.index_pool(name, str(ROOT / folder))])
    plus = rec.sample_episodes([r for r in rows if r['split'] == 'guard'], a.plus_records, 0)
    keep = [r for r in rows if r['split'] in ('select', 'report')] + plus
    (out.parent / (out.name + '.index.json')).write_text(json.dumps(keep))
    ids = [r['id'] for r in keep]
    full = {n: str(ROOT / f) for n, f in pools.items()}
    requests = [dict(type='score', pools=full, records=ids, sides=sides(), seeds=[42], out=str(out) + '.score.npz'),
                dict(type='latency', pools=full, records=ids[:8], repeats=20, steps=[2],
                     video=[v for v in VIDEO.values() if v], out=str(out) + '.latency.json')]
    for r in run_engine(requests, Path(str(out) + '.req.json'), a.gpu, timeout=6 * 3600):
        print(r)
        if not r['ok']:
            raise SystemExit(r['error'])


def report(a):
    out = Path(a.out)
    rows = json.loads((out.parent / (out.name + '.index.json')).read_text())
    score = dict(np.load(str(out) + '.score.npz'))
    assert list(score['ids']) == [r['id'] for r in rows]
    split, cluster = np.array([r['split'] for r in rows]), score['cluster']
    parts = [('select', split == 'select'), ('report', split == 'report'), ('plus', split == 'guard')]
    lines = []
    say = lambda *x: lines.append(' '.join(str(v) for v in x))
    say('records: ' + ', '.join(f'{n} {int(m.sum())}' for n, m in parts))
    cell = lambda d, m: '%.4f (%.4f)' % clustered(d[m], cluster[m])
    for what, key in (('mae to the chunk of 4 action + 4 video loops', 'mae_'), ('gripper agreement', 'grip_')):
        say(f'\n{what}, mean (se clustered by episode)')
        say(f'{"side":<10}' + ''.join(f'{n:>20}' for n, _ in parts))
        for name in (f'{x}_{v}' for x in ACTION for v in VIDEO):
            say(f'{name:<10}' + ''.join(f'{cell(score[key + name][:, 0], m):>20}' for _, m in parts))
    say('\nmae of a video setting minus mae of the same action budget with 4 video loops (paired)')
    say(f'{"side":<10}' + ''.join(f'{n:>20}' for n, _ in parts))
    for x in ACTION:
        for v in list(VIDEO)[1:]:
            d = score[f'mae_{x}_{v}'][:, 0] - score[f'mae_{x}_v4'][:, 0]
            say(f'{x + "_" + v:<10}' + ''.join(f'{cell(d, m):>20}' for _, m in parts))
    latency = Path(str(out) + '.latency.json')
    if latency.exists():
        t = json.loads(latency.read_text())
        say(f"\nseconds per observation (batch 1, median; {t['gpu']}): image encoding {1e3 * t['encode']:.1f} ms; "
            f"observing with 4 video loops {1e3 * t['observe']:.1f} ms; "
            + '; '.join(f'{k} {1e3 * s:.1f} ms' for k, s in t['observe_video'].items()))
        say('action pass, 2 steps: ' + '; '.join(f'{k} {1e3 * s:.1f} ms' for k, s in t['act'].items()))
    text = '\n'.join(lines)
    Path(str(out) + '.txt').write_text(text + '\n')
    print(text)


def edits(a):
    """Edit files for lwm.libero_eval --edit: an action budget of the ladder with a video setting."""
    import torch
    plain = lambda k: dict(name=f'unedited_k{k}', loops=k, loop_slots=list(range(1, k + 1)), maps={}, gain=None, weights={})
    folder = ROOT / 'results/e2/edits'
    folder.mkdir(parents=True, exist_ok=True)
    for x, spec in ACTION.items():
        base = torch.load(ROOT / spec['file'], map_location='cpu', weights_only=False) if spec.get('file') else plain(4)
        for v, video in VIDEO.items():
            if video:
                torch.save({**base, 'name': f'{x}_{v}', 'video': video}, folder / f'{x}_{v}.pt')
    print(sorted(p.name for p in folder.glob('*.pt')))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('run', 'report', 'edits'):
        s = sub.add_parser(name)
        s.add_argument('--out', default='results/e2/offline')
        s.add_argument('--gpu', type=int, default=6)
        s.add_argument('--plus-records', type=int, default=1500)
    a = p.parse_args()
    dict(run=run, report=report, edits=edits)[a.command](a)


if __name__ == '__main__':
    main()
