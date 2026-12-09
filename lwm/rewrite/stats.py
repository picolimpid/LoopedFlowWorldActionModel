"""Paired statistics of a score pass and the pass rule of the rewrite lab (CPU only).

A pass (lwm.rewrite.engine, type "score") has one row per record and noise seed for every side. Differences are
paired: side minus reference on the same record, noise and batch. The standard error clusters records by episode
(the queries of one episode are not independent): with cluster sums s_g of (d_i - mean d) over G clusters and n
records, se = sqrt(G / (G - 1) * sum_g s_g^2) / n.

The pass rule (version 1; the four tests of jev-rewrite's rule 2 carried over to an action model), for an edit that
runs k loops, on records the editor never saw:
    (a) d.mae against the unedited k-loop pass            < -2 se
    (b) d.mae against the gain reference                  < -2 se   (one scalar on the core's update, fitted on FIT:
                                                                     the cheapest "edit", as start x T is there)
    (c) d.grip against the unedited k-loop pass           >= -1 se  (>= 0 if the se is 0 or not finite)
    (d) guard: on perturbed observations (LIBERO-Plus)    d.mae against the unedited k-loop pass <= 0,
        and no non-finite action anywhere.
mae is the mean absolute difference to the unedited 4-loop chunk (10 executed actions, normalized units); grip is
the agreement of the binarized gripper command with the 4-loop chunk.
"""
from __future__ import annotations

import math

import numpy as np

SE_LOSS, SE_GRIP = 2.0, 1.0


def clustered(d, clusters):
    """(mean, standard error with records clustered)."""
    d = np.asarray(d, dtype=np.float64)
    mean = float(d.mean())
    sums = np.bincount(np.unique(clusters, return_inverse=True)[1], weights=d - mean)
    g = len(sums)
    se = math.sqrt(g / (g - 1) * float((sums ** 2).sum())) / len(d) if g > 1 else float('nan')
    return mean, se


def suite_of(record_id):
    """'lib:libero_10_task3/e5/q2' -> 'libero_10'."""
    return record_id.split(':', 1)[1].split('/')[0].rsplit('_task', 1)[0]


def table(rows, sides, base=None, ref=None, seed=0, group=suite_of):
    """{group or 'all': {side: dict(n, mae, grip, d_mae, d_mae_se, d_grip, d_grip_se, r_mae, r_mae_se)}} from the
    arrays of a pass. d_*: side minus `base`; r_mae: side minus `ref`."""
    ids, cluster = rows['ids'], rows['cluster']
    groups = np.array([group(i) for i in ids.tolist()])
    out = {}
    for g in sorted(set(groups.tolist())) + ['all']:
        m = np.ones(len(ids), bool) if g == 'all' else groups == g
        out[g] = {}
        for s in sides:
            mae, grip = rows['mae_' + s][m, seed], rows['grip_' + s][m, seed]
            r = dict(n=int(m.sum()), mae=float(mae.mean()), grip=float(grip.mean()))
            if base and s != base:
                r['d_mae'], r['d_mae_se'] = clustered(mae - rows['mae_' + base][m, seed], cluster[m])
                r['d_grip'], r['d_grip_se'] = clustered(grip - rows['grip_' + base][m, seed], cluster[m])
            if ref and s not in (ref, base):
                r['r_mae'], r['r_mae_se'] = clustered(mae - rows['mae_' + ref][m, seed], cluster[m])
            out[g][s] = r
    return out


def pm(x, se, digits=4):
    return f'{x:+.{digits}f}({se:.{digits}f})'


def render(tab, base=None, ref=None, title=None):
    """A text table: one block per group."""
    lines = [title] if title else []
    head = f"{'group':<16}{'side':<22}{'n':>6}{'mae':>9}{'grip':>8}"
    if base:
        head += f"{'d.mae(se)':>18}{'d.grip(se)':>18}"
    if ref:
        head += f"{'dG.mae(se)':>18}"
    lines.append(head)
    for g, sides in tab.items():
        for s, r in sides.items():
            line = f"{g:<16}{s:<22}{r['n']:>6}{r['mae']:>9.4f}{r['grip']:>8.4f}"
            if base:
                line += f"{pm(r['d_mae'], r['d_mae_se']):>18}{pm(r['d_grip'], r['d_grip_se']):>18}" if 'd_mae' in r else ' ' * 36
            if ref:
                line += f"{pm(r['r_mae'], r['r_mae_se']):>18}" if 'r_mae' in r else ' ' * 18
            lines.append(line)
    return '\n'.join(lines)


def verdict(check, guard=None):
    """check: the 'all' row of the edit on the reserved records (d_* against the unedited k-loop pass, r_mae against
    the gain reference); guard: the same row on the reserved perturbed records, or None when there are none.
    -> dict(a, b, c, d, passed) with the numbers of every test."""
    def below(x, se):
        return bool(math.isfinite(x) and math.isfinite(se) and x < -SE_LOSS * se)
    a = below(check['d_mae'], check['d_mae_se'])
    b = below(check['r_mae'], check['r_mae_se'])
    se = check['d_grip_se']
    c = bool(check['d_grip'] >= (-SE_GRIP * se if math.isfinite(se) and se > 0 else 0.0))
    d = None if guard is None else bool(math.isfinite(guard['d_mae']) and guard['d_mae'] <= 0.0)
    return dict(a=a, b=b, c=c, d=d, passed=bool(a and b and c and d is not False), guard_measured=guard is not None,
                numbers=dict(d_mae=check['d_mae'], d_mae_se=check['d_mae_se'], r_mae=check['r_mae'],
                             r_mae_se=check['r_mae_se'], d_grip=check['d_grip'], d_grip_se=check['d_grip_se'],
                             guard_d_mae=None if guard is None else guard['d_mae'],
                             guard_d_mae_se=None if guard is None else guard['d_mae_se']))
