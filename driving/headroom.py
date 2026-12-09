#!/usr/bin/env python3
"""How much could a per-scene choice of LoopDrive's encoder loop count gain on navhard? (needs pandas, numpy)

    python headroom.py oracle --root <output dir of run_depths.sh>
    python headroom.py allocation --root <same> --alloc alloc.csv [--draws 2000]

Units. A *group* is one entry of the official two-stage mapping: a stage-one scene, its previous frame, and the
stage-two scenes that follow them. The official score `extended_pdm_score_combined` is the mean over groups of
    0.5 * [ s1(scene) * wavg s2(follow-ups of scene) + s1(previous) * wavg s2(follow-ups of previous) ]
where the stage-two weights depend on where the stage-one plan ended. A group's score is therefore exact only when
all its scenes are planned with the same loop count, so loop counts are chosen per group here. (To mix counts
inside a group, build a submission with mix_submission.py and score it with the official scorer.)

`oracle` prints, for each fixed loop count: its score, its cost, and the best score any per-group choice could reach
at the same mean cost, in hindsight. The planner is deterministic, so this upper bound has no sampling noise, but
no decider can be expected to reach it. `allocation` scores a given per-group choice against the fixed counts and
against random choices with the same count frequencies (a placebo: same compute, no information).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

# GFLOPs of the whole planner at each encoder loop count, from the LoopDrive README ("Encoder loop counts").
GFLOPS = {8: 234.9, 10: 292.4, 12: 350.0, 15: 436.3}


def _wavg(scores, weights):
    """The official calculate_weighted_average_score for one column."""
    if len(scores) == 0:
        return np.nan
    total = weights.sum()
    if total == 0:
        return np.nan
    return float((scores * weights).sum() / total)


def group_scores(per_token, mapping, column="score"):
    """One score per group, computed as the official calculate_individual_mapping_scores does."""
    df = per_token.set_index("token")
    score, weight = df[column].to_dict(), df["weight"].to_dict()

    def part(tokens):
        tokens = [t for t in tokens if t in score]
        return _wavg(np.array([score[t] for t in tokens], dtype=float), np.array([weight[t] for t in tokens], dtype=float))

    out = {}
    for orig, prev, pairs in mapping:
        first = [p[0] for p in pairs if len(p) > 0]
        second = [p[1] for p in pairs if len(p) > 1]
        out[(orig, prev)] = (part([orig]) * part(first) + part([prev]) * part(second)) / 2
    return pd.Series(out)


def load(root):
    """-> DataFrame [group x loop count] of group scores, dict count -> official combined score (or None)."""
    table, official = {}, {}
    for path in sorted(glob.glob(os.path.join(root, "enc*", "dump", "per_token.csv"))):
        run = os.path.dirname(os.path.dirname(path))
        count = int(os.path.basename(run)[3:])
        mapping = json.load(open(os.path.join(run, "dump", "mapping.json")))
        table[count] = group_scores(pd.read_csv(path, dtype={"token": str}), mapping)
        official[count] = None
        for report in glob.glob(os.path.join(run, "scores", "*.csv")) + glob.glob(os.path.join(run, "dump", "2*.csv")):
            rows = pd.read_csv(report, dtype={"token": str})
            hit = rows.loc[rows["token"] == "extended_pdm_score_combined", "score"]
            if len(hit):
                official[count] = float(hit.iloc[0])
    if not table:
        sys.exit(f"no enc*/dump/per_token.csv under {root}")
    table = pd.DataFrame(table).sort_index(axis=1)
    for count in table.columns:
        ours = float(np.nanmean(table[count]))
        if official[count] is not None and abs(ours - official[count]) > 1e-6:
            sys.exit(f"enc{count}: group scores average to {ours:.6f} but the official combined score is "
                     f"{official[count]:.6f}; the dump does not match this NAVSIM version")
    return table, official


def frontier(table, costs):
    """Hindsight-optimal per-group choices for a sweep of prices per GFLOP -> list of (mean cost, mean score, choice).
    Used only to draw the cost-score curve; the table uses the exact `best_at`."""
    s = table.to_numpy(dtype=float)
    s = np.where(np.isnan(s), -np.inf, s)
    c = np.array([costs[k] for k in table.columns], dtype=float)
    gaps = (s.max(1) - s.min(1))
    top = float(np.nanmax(np.where(np.isfinite(gaps), gaps, np.nan))) / max(np.diff(np.sort(c)).min(), 1e-9)
    prices = np.concatenate([[0.0], np.geomspace(1e-7, max(top, 1e-6) * 2, 4000)])
    points = []
    for price in prices:
        choice = np.argmax(s - price * c[None, :] - 1e-12 * c[None, :], axis=1)   # ties go to the cheaper count
        value = s[np.arange(len(s)), choice]
        points.append((float(c[choice].mean()), float(value[np.isfinite(value)].mean()), choice))
    return points


def best_at(table, costs, budget, unit=0.5):
    """The best per-group choice whose mean cost does not exceed `budget` -> (mean cost, mean score, choice).

    A multiple-choice knapsack solved exactly by dynamic programming over the extra cost above the cheapest count,
    in steps of `unit` GFLOPs with every cost rounded up (so the true mean cost never exceeds the budget).
    """
    s = table.to_numpy(dtype=float)
    s = np.where(np.isnan(s), -1e9, s)
    c = np.array([costs[k] for k in table.columns], dtype=float)
    extra = np.ceil((c - c.min()) / unit - 1e-9).astype(int)
    groups = len(s)
    capacity = int(np.floor(groups * (budget - c.min()) / unit + 1e-9))
    if capacity < 0:
        return None
    capacity = min(capacity, int(groups * extra.max()))
    value = np.zeros(capacity + 1)
    picks = np.zeros((groups, capacity + 1), dtype=np.int8)
    for g in range(groups):
        best = np.full(capacity + 1, -np.inf)
        for j, e in enumerate(extra):
            cand = np.full(capacity + 1, -np.inf)
            cand[e:] = value[:capacity + 1 - e] + s[g, j]
            better = cand > best
            best[better] = cand[better]
            picks[g][better] = j
        value = best
    at = int(np.argmax(value))
    choice = np.zeros(groups, dtype=int)
    for g in range(groups - 1, -1, -1):
        choice[g] = picks[g, at]
        at -= extra[choice[g]]
    return float(c[choice].mean()), float(s[np.arange(groups), choice].mean()), choice


def bootstrap(diff, draws, rng):
    diff = diff[np.isfinite(diff)]
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(draws)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def oracle(args):
    table, official = load(args.root)
    costs = {k: GFLOPS[k] for k in table.columns}
    rng = np.random.default_rng(0)
    s = table.to_numpy(dtype=float)
    valid = np.isfinite(s).all(1)
    print(f"{len(table)} groups, {int(valid.sum())} with a score at every loop count; scores are EPDMS in [0, 1]\n")
    spread = s[valid].max(1) - s[valid].min(1)
    print(f"groups whose score changes with the loop count at all: {100 * (spread > 1e-6).mean():.1f}%; "
          f"by more than 0.05: {100 * (spread > 0.05).mean():.1f}%")
    cheapest_ok = (s[valid][:, 0] >= s[valid].max(1) - 1e-6).mean()
    print(f"groups where the smallest count ({table.columns[0]}) is already as good as the best: {100 * cheapest_ok:.1f}%")
    best = pd.Series(table.columns[np.argmax(s[valid], axis=1)]).value_counts(normalize=True).sort_index()
    print("share of groups by their best count (ties to the smaller): " +
          ", ".join(f"{k}: {100 * v:.1f}%" for k, v in best.items()) + "\n")
    points = frontier(table.loc[valid], costs)
    rows = []
    for j, count in enumerate(table.columns):
        fixed = float(s[valid][:, j].mean())
        cost, score, choice = best_at(table.loc[valid], costs, costs[count])
        gain = s[valid][np.arange(valid.sum()), choice] - s[valid][:, j]
        lo, hi = bootstrap(gain, args.draws, rng)
        rows.append(dict(loops=count, gflops=costs[count], fixed=fixed, official=official[count],
                         oracle_same_cost=score, oracle_cost=cost, headroom=score - fixed, ci_low=lo, ci_high=hi))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    unconstrained = float(s[valid].max(1).mean())
    print(f"\nbest count per group regardless of cost: {unconstrained:.4f} "
          f"(+{unconstrained - float(s[valid].mean(0).max()):.4f} over the best fixed count)")
    print("the interval is a bootstrap over groups with the hindsight choice held fixed; it shows that the gain is "
          "spread over many groups, not that a decider can find it")
    if args.out:
        out.to_csv(args.out, index=False)
        pd.DataFrame(points, columns=["gflops", "score", "choice"]).drop(columns="choice").drop_duplicates().to_csv(
            os.path.splitext(args.out)[0] + "_frontier.csv", index=False)


def allocation(args):
    table, _ = load(args.root)
    costs = np.array([GFLOPS[k] for k in table.columns])
    alloc = pd.read_csv(args.alloc, dtype={"token": str})
    wanted = dict(zip(alloc["token"], alloc["loops"].astype(int)))
    s = table.to_numpy(dtype=float)
    keep = np.isfinite(s).all(1) & np.array([orig in wanted for orig, _ in table.index])
    missing = int((~np.array([orig in wanted for orig, _ in table.index])).sum())
    if missing:
        print(f"warning: {missing} groups have no entry in {args.alloc} and are left out of every number below")
    s = s[keep]
    column = {k: j for j, k in enumerate(table.columns)}
    choice = np.array([column[wanted[orig]] for (orig, _), k in zip(table.index, keep) if k])
    rng = np.random.default_rng(0)
    mine = s[np.arange(len(s)), choice]
    print(f"{len(s)} groups; allocation: mean {costs[choice].mean():.1f} GFLOPs, score {mine.mean():.4f}")
    for j, count in enumerate(table.columns):
        lo, hi = bootstrap(mine - s[:, j], args.draws, rng)
        print(f"  against fixed {count:2d} loops ({costs[j]:.1f} GFLOPs, score {s[:, j].mean():.4f}): "
              f"difference {mine.mean() - s[:, j].mean():+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}]")
    placebo = np.array([s[np.arange(len(s)), rng.permutation(choice)].mean() for _ in range(args.draws)])
    print(f"  placebo (the same counts given to random groups, {args.draws} draws): mean {placebo.mean():.4f}, "
          f"95% range [{np.percentile(placebo, 2.5):.4f}, {np.percentile(placebo, 97.5):.4f}]; "
          f"share of draws at or above the allocation: {(placebo >= mine.mean()).mean():.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("oracle")
    a.add_argument("--root", required=True)
    a.add_argument("--draws", type=int, default=2000)
    a.add_argument("--out", help="CSV for the table (a second file holds the cost-score frontier)")
    b = sub.add_parser("allocation")
    b.add_argument("--root", required=True)
    b.add_argument("--alloc", required=True, help="CSV with columns token (stage-one scene of the group), loops")
    b.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    oracle(args) if args.command == "oracle" else allocation(args)


if __name__ == "__main__":
    main()
