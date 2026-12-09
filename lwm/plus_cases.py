#!/usr/bin/env python3
"""LIBERO-Plus case lists and per-category results.

    $LWM_PY -m lwm.plus_cases make --per-category 40 --seed 0 --out data/plus_cases/pilot.json
    LWM_LIBERO=plus; source env.sh; $LWM_PY -m lwm.plus_cases prompts data/plus_cases/pilot.json > tmp/prompts.txt
    $LWM_PY -m lwm.plus_cases table data/plus_cases/pilot.json results/plus/<row> [<row> ...]
    $LWM_PY -m lwm.plus_cases headroom data/plus_cases/pilot.json results/plus_pilot <row> ... --default <row>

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


def stock_tasks():
    """{suite: [task names of stock LIBERO]}, read from its source without importing it."""
    import ast
    source = (ROOT / 'ext/LIBERO/libero/libero/benchmark/libero_suite_task_map.py').read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == 'libero_task_map':
            return ast.literal_eval(node.value)
    raise ValueError('libero_task_map not found')


def base_instruction(suite, name, _cache={}):
    """The stock LIBERO instruction of a perturbed task (the released policies were trained on it): LIBERO-Plus names
    a task <stock task name>_<perturbation>, and its own task.language keeps the perturbation suffix as words."""
    if not _cache:
        _cache.update(stock_tasks())
    base = max((t for t in _cache[suite] if name == t or name.startswith(t + '_')), key=len)
    if base[0].isupper():                     # LIBERO-10: <ROOM>_SCENE<n>_<instruction>
        base = base[base.find('SCENE') + (8 if 'SCENE10' in base else 7):]
    return ' '.join(base.split('_'))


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
            pool = pools[category, suite]
            cases += [[suite, index] for index in (pool if a.per_category == 0 else sorted(rng.sample(pool, n)))]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases))
    count = collections.Counter(table[s, i]['category'] for s, i in cases)
    print(json.dumps(dict(cases=len(cases), per_category=dict(count), out=str(out))))


def prompts(a):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import bddl_utils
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
            if '_language_' in task.name:     # a rewritten instruction, stored in the BDDL
                path = Path(get_libero_path('bddl_files')) / task.problem_folder / (task.name.split('_view_')[0] + '.bddl')
                language = bddl_utils.get_problem_info(str(path))['language_instruction']
            else:
                language = base_instruction(suite_name, task.name)
            if language not in seen:
                seen.append(language)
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


def headroom(a):
    """Arm A's gate: what choosing the budget per case could add, estimated without reusing an outcome for both the
    choice and the score. Rows come in pairs `<row>` and `<row>_s<seed>` (the same budget, two noise seeds). The
    choice is made on one seed (the first listed budget that succeeded there, else --default) and scored on the
    other seed. `best per case` within one seed is printed beside it: that number also counts lucky draws."""
    info = classification()
    cases = [tuple(c) for c in json.loads(Path(a.cases).read_text())]
    rows = {name: (load_row(Path(a.group) / name, cases), load_row(Path(a.group) / f'{name}_s{a.seed}', cases))
            for name in a.rows}
    common = [c for c in cases if all(r.get(c) is not None for pair in rows.values() for r in pair)]
    n = len(common)
    print(f'{n} of {len(cases)} cases have both seeds of every row; success rate in %')
    print(f"{'row':30s}{'seed A':>8s}{'seed B':>8s}{'same':>8s}{'both ok':>9s}")
    for name, (x, y) in rows.items():
        print(f'{name:30s}{100 * sum(x[c] for c in common) / n:8.1f}{100 * sum(y[c] for c in common) / n:8.1f}'
              f'{100 * sum(x[c] == y[c] for c in common) / n:8.1f}{100 * sum(x[c] and y[c] for c in common) / n:9.1f}')
    for i, label in ((0, 'seed A'), (1, 'seed B')):
        best = sum(max(pair[i][c] for pair in rows.values()) for c in common) / n
        print(f'best row per case within {label} (counts lucky draws): {100 * best:.1f}')
    order = list(rows)
    for choose, score, label in ((0, 1, 'chosen on A, scored on B'), (1, 0, 'chosen on B, scored on A')):
        total, picks = 0.0, collections.Counter()
        for c in common:
            pick = next((name for name in order if rows[name][choose][c]), a.default)
            picks[pick] += 1
            total += rows[pick][score][c]
        fixed = 100 * sum(rows[a.default][score][c] for c in common) / n
        print(f'{label}: {100 * total / n:.1f} (always {a.default}: {fixed:.1f}); choices {dict(picks)}')
    x, y = rows[a.default]
    lost = [c for c in common if not x[c] and not y[c]]
    print(f'{a.default} fails on both seeds in {len(lost)} cases; another row succeeds on both seeds in: ' + ', '.join(
        f'{name} {sum(1 for c in lost if u[c] and v[c])}' for name, (u, v) in rows.items() if name != a.default))
    by = collections.Counter(info[c]['category'] for c in lost)
    print('those cases by category:', dict(by))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('make')
    q.add_argument('--per-category', type=int, required=True, help='0: every case')
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--exclude', nargs='*', default=[])
    q.add_argument('--out', required=True)
    q = sub.add_parser('prompts')
    q.add_argument('cases')
    q = sub.add_parser('table')
    q.add_argument('cases')
    q.add_argument('rows', nargs='+')
    q = sub.add_parser('headroom')
    q.add_argument('cases')
    q.add_argument('group', help='directory of the result rows, e.g. results/plus_pilot')
    q.add_argument('rows', nargs='+', help='row names in the order of preference (cheapest first)')
    q.add_argument('--seed', type=int, default=43, help='suffix of the second-seed rows')
    q.add_argument('--default', required=True, help='the row used when no row succeeded on the choosing seed')
    a = p.parse_args()
    dict(make=make, prompts=prompts, table=table, headroom=headroom)[a.command](a)


if __name__ == '__main__':
    main()
