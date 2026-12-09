#!/usr/bin/env python3
"""Task-level routing headroom in Fast-WAM's own per-task table (arXiv 2603.16666v2, Table 3).

Fast-WAM (no test-time imagination), Fast-WAM-Joint and Fast-WAM-IDM are three separately trained
variants on the same backbone. If a router could pick the best variant per task, how much would
average RoboTwin 2.0 success rise? This is an upper bound on task-level routing only, read from
published numbers (100 rollouts per task and setting), not a result of ours.
"""
import pathlib
import re

TXT = pathlib.Path(__file__).resolve().parent.parent / "lit" / "txt" / "2603.16666.txt"
lines = TXT.read_text().splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("Adjust Bottle"))
rows = []
for l in lines[start:]:
    m = re.match(r"^([A-Z][A-Za-z0-9 ]+?)\s{2,}((?:\d+\s+){13}\d+)\s*$", l)
    if not m:
        if l.startswith("Average"):
            break
        continue
    v = [int(x) for x in m.group(2).split()]
    rows.append((m.group(1).strip(), v))
assert len(rows) == 50, len(rows)
names = ["fast", "joint", "idm", "no_cotrain", "lingbot", "pi05", "motus"]
col = {n: (2 * i, 2 * i + 1) for i, n in enumerate(names)}


def avg(sel):
    return sum(sel) / len(sel)


for setting, k in (("clean", 0), ("rand", 1)):
    fast = [v[col["fast"][k]] for _, v in rows]
    joint = [v[col["joint"][k]] for _, v in rows]
    idm = [v[col["idm"][k]] for _, v in rows]
    best = [max(a, b, c) for a, b, c in zip(fast, joint, idm)]
    best2 = [max(a, c) for a, c in zip(fast, idm)]
    print(f"[{setting}] fast {avg(fast):.2f}  joint {avg(joint):.2f}  idm {avg(idm):.2f}  "
          f"oracle(fast|idm) {avg(best2):.2f}  oracle(all 3) {avg(best):.2f}")
    need = sum(1 for a, c in zip(fast, idm) if c - a >= 5)
    hurt = sum(1 for a, c in zip(fast, idm) if a - c >= 5)
    print(f"   tasks where IDM (imagination) is >=5 points better: {need}; >=5 points worse: {hurt}; "
          f"within 5: {50 - need - hurt}")

print("\nLargest gaps, IDM minus Fast-WAM (clean/rand):")
gap = sorted(rows, key=lambda r: (r[1][4] - r[1][0]) + (r[1][5] - r[1][1]))
for name, v in gap[:6] + gap[-8:]:
    print(f"   {name:26s} fast {v[0]:3d}/{v[1]:3d}  joint {v[2]:3d}/{v[3]:3d}  idm {v[4]:3d}/{v[5]:3d}")
