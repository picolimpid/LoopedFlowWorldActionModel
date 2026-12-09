#!/usr/bin/env python3
"""Build one navhard submission from the per-loop-count submissions of run_depths.sh, scene by scene.

    python mix_submission.py --root <output dir of run_depths.sh> --alloc alloc_tokens.csv --out mixed.pkl
    bash score_submission.sh mixed.pkl mixed_scores/

--alloc: CSV token, loops with one row per scene (stage-one and stage-two tokens). Use this when loop counts differ
inside a group, where headroom.py cannot give an exact score; the official scorer then recomputes the weights.
Scenes missing from --alloc take --default loops.
"""
import argparse
import csv
import pickle
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--alloc", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--default", type=int, default=10)
    a = p.parse_args()
    wanted = {row["token"]: int(row["loops"]) for row in csv.DictReader(open(a.alloc, newline=""))}
    subs = {}
    for count in sorted(set(wanted.values()) | {a.default}):
        with open(Path(a.root) / f"enc{count}" / "submission.pkl", "rb") as handle:
            subs[count] = pickle.load(handle)
    base = subs[a.default]
    mixed, used = {}, {}
    for stage in ("first_stage_predictions", "second_stage_predictions"):
        merged = {}
        for token in base[stage][0]:
            count = wanted.get(token, a.default)
            merged[token] = subs[count][stage][0][token]
            used[count] = used.get(count, 0) + 1
        mixed[stage] = [merged]
    for key in base:
        mixed.setdefault(key, base[key])
    with open(a.out, "wb") as handle:
        pickle.dump(mixed, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print("scenes per loop count: " + ", ".join(f"{k}: {v}" for k, v in sorted(used.items())) + f" -> {a.out}")


if __name__ == "__main__":
    main()
