#!/usr/bin/env python3
"""Apply the pass rule of the rewrite lab to edits outside a session: scripted edits of lwm.armc_fit (.pt) and
edits submitted by sessions (.safetensors or .pt), on the same reserved records.

    $LWM_PY -m lwm.rewrite.judge --loops 2 --split select --out results/armc/judge/select_k2.json \\
        C1_full=results/armc/offline/edits/C1_k2_full@k2.pt astra_a=runs/astra_k2_a/submitted.safetensors

--split select: the records of a session's reserved check; report: the records read once per kept edit. The guard
records (LIBERO-Plus) are scored whenever the --plus directory exists. Run on server01; the forward passes go to a
server03 card (--gpu).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lwm.rewrite import records as rec
from lwm.rewrite import stats
from lwm.rewrite.remote import run_engine
from lwm.rewrite.session import POOLS, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('edits', nargs='+', help='name=path')
    p.add_argument('--loops', type=int, default=2)
    p.add_argument('--split', default='select', choices=('select', 'report', 'fit'))
    p.add_argument('--gain', type=float, required=True, help='the gain reference (a session reports the one it chose on FIT)')
    p.add_argument('--plus', default=POOLS['plus'])
    p.add_argument('--guard-split', default='guard', choices=('guard', 'shift'))
    p.add_argument('--gpu', type=int, default=5)
    p.add_argument('--slots', default='', help='video loops read by original and gain, e.g. 2,3 (default: the last k); '
                                               'an edit file carries its own')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pools = {'lib': POOLS['lib'], **({'plus': a.plus} if a.plus and (ROOT / a.plus).is_dir() else {})}
    rows = rec.assign([r for name, folder in pools.items() for r in rec.index_pool(name, str(ROOT / folder))])
    category = {r['id']: r['category'] for r in rows if 'category' in r}
    k = a.loops
    slots = dict(loop_slots=[int(x) for x in a.slots.split(',')]) if a.slots else {}
    sides = [dict(name='original', loops=k, **slots), dict(name='gain', loops=k, gain=a.gain, **slots)]
    for item in a.edits:
        name, path = item.split('=', 1)
        sides.append(dict(name=name, loops=k, file=str((ROOT / path).resolve())))
    names = [s['name'] for s in sides]
    full = {n: str(ROOT / f) for n, f in pools.items()}
    requests = [dict(type='score', pools=full, records=[r['id'] for r in rows if r['split'] == a.split], sides=sides,
                     seeds=[42, 43], out=str(out.with_suffix('.rows.npz')))]
    guard_ids = [r['id'] for r in rows if r['split'] == a.guard_split]
    if guard_ids:
        requests.append(dict(type='score', pools=full, records=guard_ids, sides=sides, seeds=[42],
                             out=str(out.with_suffix('.guard.npz'))))
    results = run_engine(requests, out.with_suffix('.req.json'), a.gpu)
    for r in results:
        if not r['ok']:
            raise SystemExit(r['error'])
    main_rows = dict(np.load(out.with_suffix('.rows.npz')))
    tab = stats.table(main_rows, names, base='original', ref='gain')
    other = stats.table(main_rows, names, base='original', ref='gain', seed=1, group=lambda i: 'all')
    print(stats.render(tab, 'original', 'gain', title=f'{a.split}: {len(main_rows["ids"])} records, {k} loops, noise seed 42'))
    print(stats.render(other, 'original', 'gain', title='noise seed 43'))
    gtab = None
    if guard_ids:
        gtab = stats.table(dict(np.load(out.with_suffix('.guard.npz'))), names, base='original', ref='gain',
                           group=lambda i: category[i][:15])
        print(stats.render(gtab, 'original', 'gain', title=f'{a.guard_split}: {len(guard_ids)} perturbed records'))
    verdicts = {}
    for n in names[2:]:
        verdicts[n] = stats.verdict(tab['all'][n], gtab['all'][n] if gtab else None)
        v = verdicts[n]
        print(n, ' '.join(f"({t}){'pass' if v[t] else 'FAIL'}" for t in 'abcd' if v[t] is not None), 'PASSES' if v['passed'] else 'does not pass')
    out.write_text(json.dumps(dict(loops=k, split=a.split, gain=a.gain, records=len(main_rows['ids']), guard=len(guard_ids),
                                   table=tab, seed43=other, guard_table=gtab, verdicts=verdicts), indent=1))


if __name__ == '__main__':
    main()
