#!/usr/bin/env python3
"""Closed-loop rows as one table, on the same episodes.

    python scripts/closed_table.py [--first 20] [--base DIR] [--markdown] label=DIR [label=DIR ...]

Each DIR is an output directory of lwm.libero_eval (<suite>/task<i>.json with one entry per episode). --first N keeps
the first N episodes of every task, so that a 50-trial row can stand beside 20-trial rows. DIR1+DIR2 pools the same
row over disjoint sets of cases. With --base the last
columns are the difference to that row over the episodes both rows have, in points, with a standard error clustered
by task (episodes of a task share scene and instruction).
"""
import argparse
import glob
import json
import os

import numpy as np

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


def load(folder, first):
    out = {}
    for one in folder.split('+'):                 # DIR1+DIR2 pools rows over disjoint sets of cases
        for path in glob.glob(os.path.join(one, '*', 'task*.json')):
            d = json.load(open(path))
            for e in d['episodes']:
                if first is None or e['episode'] < first:
                    key = (d['suite'], d['task'], e['episode'])
                    assert key not in out, f'{key} is in two of the pooled directories'
                    out[key] = float(e['success'])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rows', nargs='+')
    p.add_argument('--first', type=int)
    p.add_argument('--base')
    p.add_argument('--markdown', action='store_true')
    a = p.parse_args()
    base = load(a.base, a.first) if a.base else None
    suites = sorted({k[0] for item in a.rows for k in load(item.split('=', 1)[1], a.first)}, key=lambda s: (s not in SUITES, s))
    head = ['row', 'episodes'] + [s.replace('libero_', '') for s in suites] + ['average'] + (['vs base', 'se'] if base else [])
    table = []
    for item in a.rows:
        label, folder = item.split('=', 1)
        r = load(folder, a.first)
        if not r:
            table.append([label, '0'] + ['-'] * (len(head) - 2))
            continue
        per = [100 * np.mean([v for k, v in r.items() if k[0] == s]) if any(k[0] == s for k in r) else float('nan') for s in suites]
        cells = [label, str(len(r))] + [f'{x:.1f}' for x in per] + [f'{np.nanmean(per):.2f}']
        if base:
            keys = sorted(set(r) & set(base))
            tasks = sorted({k[:2] for k in keys})
            d = np.array([np.sum([r[k] - base[k] for k in keys if k[:2] == t]) for t in tasks])
            n = np.array([sum(k[:2] == t for k in keys) for t in tasks])
            mean = d.sum() / n.sum()
            se = np.sqrt(len(tasks) / (len(tasks) - 1) * np.sum((d - mean * n) ** 2)) / n.sum() if len(tasks) > 1 else float('nan')
            cells += [f'{100 * mean:+.2f}', f'{100 * se:.2f}']
        table.append(cells)
    if a.markdown:
        print('| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head))
        for row in table:
            print('| ' + ' | '.join(row) + ' |')
    else:
        width = max(len(r[0]) for r in table + [head]) + 2
        for row in [head] + table:
            print(row[0].ljust(width) + ''.join(c.rjust(10) for c in row[1:]))


if __name__ == '__main__':
    main()
