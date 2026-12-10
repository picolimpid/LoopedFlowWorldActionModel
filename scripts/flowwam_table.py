#!/usr/bin/env python3
"""FlowWAM on RoboTwin: success per task and configuration from the logs of scripts/run_flowwam.sh.

    python scripts/flowwam_table.py [--base TAG] [--markdown] TAG [TAG ...]

A TAG is a configuration name given to scripts/run_flowwam_config.sh (TAG1+TAG2 pools two runs with different seeds); its logs are logs/flowwam/<TAG>_s*/<task>.log.
RoboTwin prints "Success rate: k/n" after every episode, so episode n succeeded if k grew. The seeds of a task are
the same in every configuration (the first seeds from 100000 on that pass the expert check), so with --base the last
columns are the paired difference in points over the episodes both have, with a standard error clustered by task.
Unfinished tasks are shown with the number of episodes they have so far.
"""
import argparse
import glob
import os
import re

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
LINE = re.compile(r'Success rate: (?:\x1b\[[0-9;]*m)?(\d+)/(\d+)')


def load(tags):
    """Episodes per task; "a+b" appends the episodes of configuration b (other seeds) to those of a."""
    out = {}
    for tag in tags.split('+'):
        for task, episodes in load_one(tag).items():
            out.setdefault(task, []).extend(episodes)
    return out


def load_one(tag):
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, 'logs', 'flowwam', tag + '_s*', '*.log'))):
        task = os.path.basename(path)[:-4]
        if task == 'server':
            continue
        last, episodes = 0, []
        for k, n in LINE.findall(open(path, errors='replace').read()):
            k, n = int(k), int(n)
            if n == len(episodes) + 1:
                episodes.append(float(k > last))
                last = k
        out[task] = episodes
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('tags', nargs='+')
    p.add_argument('--base')
    p.add_argument('--markdown', action='store_true')
    a = p.parse_args()
    rows = {t: load(t) for t in a.tags}
    base = load(a.base) if a.base else None
    tasks = sorted({k for r in rows.values() for k in r})
    head = ['configuration', 'episodes'] + tasks + ['average'] + (['vs base', 'se'] if base else [])
    table = []
    for tag, r in rows.items():
        cells = [tag, str(sum(len(v) for v in r.values()))]
        cells += [f'{100 * np.mean(r[t]):.0f} ({len(r[t])})' if r.get(t) else '-' for t in tasks]
        every = [x for v in r.values() for x in v]
        cells.append(f'{100 * np.mean(every):.2f}' if every else '-')
        if base:
            sums, counts = [], []
            for t in tasks:
                n = min(len(r.get(t, [])), len(base.get(t, [])))
                if n:
                    sums.append(100 * (np.sum(r[t][:n]) - np.sum(base[t][:n])))
                    counts.append(n)
            if len(sums) > 1:
                sums, counts = np.array(sums), np.array(counts)
                mean = sums.sum() / counts.sum()
                g = len(sums)
                se = np.sqrt(g / (g - 1) * np.sum((sums - mean * counts) ** 2)) / counts.sum()
                cells += [f'{mean:+.2f}', f'{se:.2f}']
            else:
                cells += ['-', '-']
        table.append(cells)
    if a.markdown:
        print('| ' + ' | '.join(head) + ' |'); print('|' + '---|' * len(head))
        for c in table:
            print('| ' + ' | '.join(c) + ' |')
    else:
        short = [h[:14] for h in head]
        print('  '.join(f'{h:>14s}' for h in short))
        for c in table:
            print('  '.join(f'{x[:14]:>14s}' for x in c))


if __name__ == '__main__':
    main()
