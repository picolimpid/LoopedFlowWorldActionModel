#!/usr/bin/env python3
"""Turn per-scene scores into a per-scene loop count at a given mean cost.

    python allocate.py --scores scores.csv --out alloc.csv --low 8 --high 15 --match 10

The scenes with the highest scores get `--high` loops and the rest `--low`, with the share chosen so that the mean
GFLOPs equal those of running every scene at `--match` loops (or give the share directly with --share).
--scores may also be `random:<seed>` (an information-free baseline) or `image:<frames dir>` (mean brightness and
edge density of the frame, no model). Output: CSV token, loops, for `headroom.py allocation`.
"""
import argparse
import csv

import numpy as np

from headroom import GFLOPS


def image_scores(frames):
    from pathlib import Path

    from PIL import Image
    rows = list(csv.DictReader(open(Path(frames) / "index.csv", newline="")))
    out = {}
    for row in rows:
        grey = np.asarray(Image.open(Path(frames) / row["file"]).convert("L").resize((256, 144)), dtype=float)
        edges = np.abs(np.diff(grey, axis=0)).mean() + np.abs(np.diff(grey, axis=1)).mean()
        out[row["token"]] = edges - 0.05 * abs(grey.mean() - 128)   # busy or badly lit frames score higher
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", required=True)
    p.add_argument("--tokens", help="CSV with a token column; needed with random:<seed>")
    p.add_argument("--out", required=True)
    p.add_argument("--low", type=int, default=8)
    p.add_argument("--high", type=int, default=15)
    p.add_argument("--match", type=int, default=10)
    p.add_argument("--share", type=float, help="share of scenes that get --high (overrides --match)")
    a = p.parse_args()
    if a.scores.startswith("random:"):
        rng = np.random.default_rng(int(a.scores.split(":")[1]))
        tokens = [row["token"] for row in csv.DictReader(open(a.tokens, newline=""))]
        scores = dict(zip(tokens, rng.random(len(tokens))))
    elif a.scores.startswith("image:"):
        scores = image_scores(a.scores.split(":", 1)[1])
    else:
        scores = {row["token"]: float(row["score"]) for row in csv.DictReader(open(a.scores, newline=""))}
    share = a.share
    if share is None:
        share = (GFLOPS[a.match] - GFLOPS[a.low]) / (GFLOPS[a.high] - GFLOPS[a.low])
    if not 0 <= share <= 1:
        raise SystemExit(f"share {share:.3f} is outside [0, 1]: --match must lie between --low and --high")
    order = sorted(scores, key=lambda t: (-scores[t], t))
    n_high = round(share * len(order))
    with open(a.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("token", "loops"))
        for i, token in enumerate(order):
            writer.writerow((token, a.high if i < n_high else a.low))
    mean = (n_high * GFLOPS[a.high] + (len(order) - n_high) * GFLOPS[a.low]) / len(order)
    print(f"{len(order)} scenes: {n_high} at {a.high} loops, {len(order) - n_high} at {a.low}; mean {mean:.1f} GFLOPs "
          f"(fixed {a.match} loops: {GFLOPS[a.match]:.1f}) -> {a.out}")


if __name__ == "__main__":
    main()
