"""Per-task differences between KIWI's routing settings, from Table 10 of arXiv 2612.08995.

Usage: python3 analysis/kiwi_table10_paired.py   (needs lit/txt/2612.08995.txt; see scripts/fetch_arxiv.py)

Question: is the benefit of running the world expert concentrated in some tasks (so that routing by task would
pay), or spread evenly? The table gives success over 100 trials per task for KIWI (learned gate), Always On and
Always Off, on RoboTwin 2.0 Clean and Randomized.
"""
import math
import pathlib
import re
import statistics as st

TXT = pathlib.Path(__file__).resolve().parents[1] / "lit" / "txt" / "2612.08995.txt"
ROW = re.compile(r"^([A-Z][A-Za-z0-9 ]+?)\s{2,}((?:\d+\s+){15}\d+)\s*$")
COLS = ["kiwi", "on", "off", "pi0", "pi05", "4dwam", "gigabrain", "fastwam"]


def load():
    lines = TXT.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Table 10. Per-task success rates"))
    rows = {}
    for l in lines[start:start + 80]:
        m = ROW.match(l)
        if m:
            v = [int(x) for x in m.group(2).split()]
            rows[m.group(1).strip()] = {c: (v[2 * i], v[2 * i + 1]) for i, c in enumerate(COLS)}
    return rows


def main():
    rows = load()
    print(f"tasks parsed: {len(rows)}")
    for s, name in enumerate(["clean", "rand"]):
        kiwi = [r["kiwi"][s] for r in rows.values()]
        on = [r["on"][s] for r in rows.values()]
        off = [r["off"][s] for r in rows.values()]
        n = len(on)
        print(f"[{name}] mean: kiwi {st.mean(kiwi):.2f}  always-on {st.mean(on):.2f}  always-off {st.mean(off):.2f}  "
              f"per-task oracle(on|off) {st.mean(max(a, b) for a, b in zip(on, off)):.2f}")
        for label, a, b in [("on - off", on, off), ("kiwi - on", kiwi, on), ("kiwi - off", kiwi, off)]:
            d = [x - y for x, y in zip(a, b)]
            # SD of the difference if the two columns were independent runs of 100 trials each
            indep = math.sqrt(st.mean(x / 100 * (1 - x / 100) / 100 + y / 100 * (1 - y / 100) / 100
                                      for x, y in zip(a, b))) * 100
            print(f"   {label:10s} mean {st.mean(d):+.2f}  sd over tasks {st.pstdev(d):.2f}  min {min(d):+d}  max {max(d):+d}  "
                  f"tasks<0: {sum(x < 0 for x in d)}/{n}   (sd expected from independent rollouts: {indep:.1f})")
        d = [x - y for x, y in zip(on, off)]
        var, mean = st.pvariance(d), st.mean(d)
        # If rollouts are paired by seed and an episode flips fail->success with q_plus and success->fail with
        # q_minus when the world expert is switched on, then E[d] = 100 (q+ - q-) and Var[d] ~ 100 (q+ + q-).
        qp, qm = (var + mean) / 200, (var - mean) / 200
        print(f"   implied flip rates if paired by seed: helped {100 * qp:.1f}% of episodes, hurt {100 * max(qm, 0):.1f}%")


if __name__ == "__main__":
    main()
