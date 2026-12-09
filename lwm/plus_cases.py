#!/usr/bin/env python3
"""LIBERO-Plus case lists and per-category results.

    $LWM_PY -m lwm.plus_cases make --per-category 40 --seed 0 --out data/plus_cases/pilot.json
    LWM_LIBERO=plus; source env.sh; $LWM_PY -m lwm.plus_cases prompts data/plus_cases/pilot.json > tmp/prompts.txt
    $LWM_PY -m lwm.plus_cases table data/plus_cases/pilot.json results/plus/<row> [<row> ...]

A case is [suite, task index]; the index is the task's id in LIBERO-Plus's task_classification.json minus one, which
is its position in the suite (`prompts` checks the names). `make` draws the same number of cases per perturbation
category, spread evenly over the four suites, and can leave out the cases of earlier lists (--exclude), so that a
pilot, a development set and a final set never share a case.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
from pathlib import Path

ROOT = Path(os.environ.get('LWM_ROOT', Path(__file__).resolve().parents[1]))
CLASSES = ROOT / 'ext/LIBERO-plus/libero/libero/benchmark/task_classification.json'
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


def classification():
    """{(suite, index): dict(name, category, difficulty)}"""
    table = {}
    for suite, tasks in json.loads(CLASSES.read_text()).items():
        for t in tasks:
            table[suite, t['id'] - 1] = dict(name=t['name'], category=t['category'], difficulty=t.get('difficulty_level'))
    return table


def make(a):
    table = classification()
    used = {tuple(c) for path in a.exclude for c in json.loads(Path(path).read_text())}
    rng = random.Random(a.seed)
    pools = collections.defaultdict(list)
    for (suite, index), info in sorted(table.items()):
        if (suite, index) not in used and suite in SUITES:
            pools[info['category'], suite].append(index)
    cases = []
    for category in sorted({c for c, _ in pools}):
        for i, suite in enumerate(SUITES):
            n = a.per_category // len(SUITES) + (i < a.per_category % len(SUITES))
            cases += [[suite, index] for index in sorted(rng.sample(pools[category, suite], n))]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases))
    count = collections.Counter(table[s, i]['category'] for s, i in cases)
    print(json.dumps(dict(cases=len(cases), per_category=dict(count), out=str(out))))


def prompts(a):
    from libero.libero import benchmark
    table = classification()
    cases = json.loads(Path(a.cases).read_text())
    seen = []
    for suite_name in SUITES:
        indices = [i for s, i in cases if s == suite_name]
        if not indices:
            continue
        suite = benchmark.get_benchmark_dict()[suite_name]()
        for i in indices:
            task = suite.get_task(i)
            assert task.name == table[suite_name, i]['name'], (suite_name, i, task.name, table[suite_name, i]['name'])
            if task.language not in seen:
                seen.append(task.language)
    print('\n'.join(seen))


def load_row(folder, cases):
    """{(suite, index): success or None (missing or error)} for one result directory."""
    row = {}
    for suite, index in cases:
        path = Path(folder) / suite / f'task{index}.json'
        if path.exists():
            r = json.loads(path.read_text())
            row[suite, index] = None if r.get('error') or not r['trials'] else r['successes'] / r['trials']
    return row


def table(a):
    info = classification()
    cases = [tuple(c) for c in json.loads(Path(a.cases).read_text())]
    rows = {Path(f).name: load_row(f, cases) for f in a.rows}
    common = [c for c in cases if all(r.get(c) is not None for r in rows.values())]
    categories = sorted({info[c]['category'] for c in cases})
    print(f'{len(common)} of {len(cases)} cases have a result in every row; success rate in % on those')
    print(f"{'row':34s}" + ''.join(f'{c.split()[0][:10]:>11s}' for c in categories) + f"{'all':>8s}")
    for name, row in rows.items():
        cells = []
        for c in categories:
            values = [row[x] for x in common if info[x]['category'] == c]
            cells.append(f'{100 * sum(values) / len(values):11.1f}' if values else f"{'-':>11s}")
        values = [row[x] for x in common]
        print(f'{name:34s}' + ''.join(cells) + (f'{100 * sum(values) / len(values):8.1f}' if values else ''))
    errors = {name: sum(1 for c in cases if c in row and row[c] is None) for name, row in rows.items()}
    if any(errors.values()):
        print('cases with an error:', errors)
    if len(rows) > 1 and common:    # what choosing the row per case could give at best
        best = sum(max(r[c] for r in rows.values()) for c in common) / len(common)
        print(f'best row per case (upper bound, no cost constraint): {100 * best:.1f}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('make')
    q.add_argument('--per-category', type=int, required=True)
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--exclude', nargs='*', default=[])
    q.add_argument('--out', required=True)
    q = sub.add_parser('prompts')
    q.add_argument('cases')
    q = sub.add_parser('table')
    q.add_argument('cases')
    q.add_argument('rows', nargs='+')
    a = p.parse_args()
    dict(make=make, prompts=prompts, table=table)[a.command](a)


if __name__ == '__main__':
    main()
