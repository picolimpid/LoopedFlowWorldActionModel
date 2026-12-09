"""Records of the rewrite lab and their splits (CPU only, no model imports).

A record is one saved query observation; id "<pool>:<file stem>/e<episode>/q<query>", cluster (an episode)
"<pool>:<file stem>/e<episode>". Pool "lib": stock LIBERO episodes of the 4-loop policy, split by episode within a
task: 0-4 fit, 5 select (a session's reserved check), 6-7 report (read once per kept edit). Pool "plus": LIBERO-Plus
cases (one episode each), split by case within a perturbation category: every second case "shift" (the editor may
measure on it), the others "guard" (reserved)."""
from __future__ import annotations

import glob
import os
import random
from pathlib import Path

import numpy as np


def index_pool(name, folder):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, '*.npz'))):
        stem = Path(path).stem
        with np.load(path, allow_pickle=False) as d:
            episode, query, instruction = d['episode'], d['query'], str(d['instruction'])
            suite, task = str(d['suite']), int(d['task'])
        for e, q in zip(episode.tolist(), query.tolist()):
            rows.append(dict(id=f'{name}:{stem}/e{e}/q{q}', cluster=f'{name}:{stem}/e{e}', pool=name, file=stem,
                             suite=suite, task=task, episode=e, query=q, instruction=instruction))
    return rows


def assign(rows):
    """Adds 'split' (and 'category' for LIBERO-Plus records) in place."""
    from lwm.plus_cases import classification
    classes = None
    order = {}
    for r in rows:
        if r['pool'] == 'lib':
            r['split'] = 'fit' if r['episode'] <= 4 else 'select' if r['episode'] == 5 else 'report'
            continue
        classes = classes or classification()
        r['category'] = classes[r['suite'], r['task']]['category']
        order.setdefault(r['category'], {}).setdefault(r['file'], len(order[r['category']]))
        r['split'] = 'shift' if order[r['category']][r['file']] % 2 == 0 else 'guard'
    return rows


def sample_episodes(rows, n, seed):
    """Whole episodes in a seeded random order until about n records."""
    clusters = sorted({r['cluster'] for r in rows})
    random.Random(seed).shuffle(clusters)
    sizes = {}
    for r in rows:
        sizes[r['cluster']] = sizes.get(r['cluster'], 0) + 1
    chosen, total = set(), 0
    for c in clusters:
        if total >= n:
            break
        chosen.add(c)
        total += sizes[c]
    return [r for r in rows if r['cluster'] in chosen]
