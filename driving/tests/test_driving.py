#!/usr/bin/env python3
"""Tests of the analysis side of the hand-off on synthetic data (no NAVSIM data, no GPU).

    python tests/test_driving.py [path to a NAVSIM v2 checkout]

With the checkout, group scores are compared with the official `calculate_individual_mapping_scores`, whose source
is read from the checkout (the function needs only numpy and pandas). Also covered: the same-cost oracle against
brute force, allocate.py, the placebo, mix_submission.py, and judge.py against a local mock endpoint.
"""
import ast
import csv
import http.server
import json
import pickle
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import headroom  # noqa: E402

COUNTS = (8, 10, 12, 15)


def official_function(checkout):
    source = (Path(checkout) / "navsim/planning/script/run_pdm_score_from_submission.py").read_text()
    wanted = ("calculate_weighted_average_score", "calculate_individual_mapping_scores")
    body = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert len(body) == 2
    space = dict(np=np, pd=pd, Dict=Dict, List=List, Tuple=Tuple)
    exec(compile(ast.Module(body=body, type_ignores=[]), "official", "exec"), space)
    return space["calculate_individual_mapping_scores"]


def synthetic(root, rng, groups=60, pairs=7):
    mapping, tokens = [], []
    for g in range(groups):
        second = [[f"a{g}_{j}", f"b{g}_{j}"] for j in range(pairs)]
        mapping.append([f"o{g}", f"p{g}", second])
        tokens += [f"o{g}", f"p{g}"] + [t for pair in second for t in pair]
    need = rng.integers(0, len(COUNTS), groups)          # the smallest count at which a group does well
    for c, count in enumerate(COUNTS):
        rows = []
        for g, (orig, prev, second) in enumerate(mapping):
            good = c >= need[g]
            for token in (orig, prev):
                rows.append(dict(token=token, weight=1.0, score=float(np.clip(rng.normal(0.8 if good else 0.4, 0.1), 0, 1)),
                                 no_at_fault_collisions=1.0))
            for side in (0, 1):
                w = rng.random(pairs) ** 4
                w = w / w.sum()
                for j, pair in enumerate(second):
                    rows.append(dict(token=pair[side], weight=float(w[j]), no_at_fault_collisions=1.0,
                                     score=float(np.clip(rng.normal(0.7 if good else 0.3, 0.2), 0, 1))))
        run = Path(root) / f"enc{count}"
        (run / "dump").mkdir(parents=True)
        pd.DataFrame(rows).to_csv(run / "dump" / "per_token.csv", index=False)
        (run / "dump" / "mapping.json").write_text(json.dumps(mapping))
        with open(run / "submission.pkl", "wb") as handle:
            first = {t: (count, t) for t in tokens if t[0] in "op"}
            pickle.dump(dict(first_stage_predictions=[first],
                             second_stage_predictions=[{t: (count, t) for t in tokens if t[0] in "ab"}]), handle)
    return mapping, tokens, need


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        mapping, tokens, need = synthetic(tmp, rng)

        # 1. group scores equal the official aggregation
        if len(sys.argv) > 1:
            official = official_function(sys.argv[1])
            for count in COUNTS:
                df = pd.read_csv(Path(tmp) / f"enc{count}/dump/per_token.csv", dtype={"token": str})
                as_dict = {(o, p): [tuple(x) for x in s] for o, p, s in mapping}
                combined, _, _ = official(df[["score", "no_at_fault_collisions", "token", "weight"]], as_dict)
                ours = float(np.nanmean(headroom.group_scores(df, mapping)))
                assert abs(ours - combined["score"]) < 1e-9, (count, ours, combined["score"])
                scores = Path(tmp) / f"enc{count}/scores"
                scores.mkdir()
                pd.DataFrame([dict(token="extended_pdm_score_combined", valid=True, score=combined["score"])]).to_csv(
                    scores / "2026.01.01.csv")
            print("1. group scores match the official aggregation at every loop count")
        else:
            print("1. skipped (no NAVSIM checkout given)")

        # 2. the same-cost oracle is feasible, not below the fixed count, and optimal on a brute-forced subset
        table, _ = headroom.load(tmp)
        costs = {k: headroom.GFLOPS[k] for k in table.columns}
        for j, count in enumerate(table.columns):
            cost, score, _ = headroom.best_at(table, costs, costs[count])
            assert cost <= costs[count] + 1e-9 and score >= table[count].mean() - 1e-12
        small = table.iloc[:7]
        s, c = small.to_numpy(), np.array([costs[k] for k in small.columns])
        best = -1.0
        for code in range(len(COUNTS) ** len(small)):
            choice = [(code // len(COUNTS) ** i) % len(COUNTS) for i in range(len(small))]
            if c[choice].mean() <= costs[10] + 1e-9:
                best = max(best, s[np.arange(len(small)), choice].mean())
        exact = headroom.best_at(small, costs, costs[10])[1]
        assert abs(exact - best) < 1e-9, (best, exact)
        assert len(headroom.frontier(table, costs)) > 0
        print(f"2. same-cost oracle: feasible at every budget and never below the fixed count; on 7 groups it equals "
              f"the brute-force optimum ({best:.4f})")

        # 3. allocate.py + headroom.py allocation: an informed score beats the placebo, a random one does not
        stage_one = [m[0] for m in mapping]
        with open(Path(tmp) / "informed.csv", "w", newline="") as handle:
            csv.writer(handle).writerows([("token", "score")] + [(t, float(n)) for t, n in zip(stage_one, need)])
        with open(Path(tmp) / "tokens.csv", "w", newline="") as handle:
            csv.writer(handle).writerows([("token",)] + [(t,) for t in stage_one])
        run = lambda *a: subprocess.run([sys.executable, *a], check=True, capture_output=True, text=True, cwd=HERE).stdout
        run("allocate.py", "--scores", str(Path(tmp) / "informed.csv"), "--out", str(Path(tmp) / "a1.csv"))
        run("allocate.py", "--scores", "random:1", "--tokens", str(Path(tmp) / "tokens.csv"), "--out", str(Path(tmp) / "a2.csv"))
        share = lambda text: float(text.strip().split("at or above the allocation: ")[1])
        informed = run("headroom.py", "allocation", "--root", tmp, "--alloc", str(Path(tmp) / "a1.csv"), "--draws", "500")
        random_ = run("headroom.py", "allocation", "--root", tmp, "--alloc", str(Path(tmp) / "a2.csv"), "--draws", "500")
        assert share(informed) < 0.01 < share(random_), (informed, random_)
        print(f"3. allocation check: informed scores beat the placebo (share of placebo draws at or above: "
              f"{share(informed):.3f}); random scores do not ({share(random_):.3f})")
        print(run("headroom.py", "oracle", "--root", tmp, "--draws", "200").strip().splitlines()[-4])

        # 4. mix_submission.py takes every scene from the requested loop count
        with open(Path(tmp) / "tok_alloc.csv", "w", newline="") as handle:
            csv.writer(handle).writerows([("token", "loops")] + [(t, COUNTS[i % 4]) for i, t in enumerate(tokens)])
        run("mix_submission.py", "--root", tmp, "--alloc", str(Path(tmp) / "tok_alloc.csv"), "--out", str(Path(tmp) / "mixed.pkl"))
        mixed = pickle.load(open(Path(tmp) / "mixed.pkl", "rb"))
        got = {**mixed["first_stage_predictions"][0], **mixed["second_stage_predictions"][0]}
        assert len(got) == len(tokens) and all(got[t] == (COUNTS[i % 4], t) for i, t in enumerate(tokens))
        print("4. mixed submission holds each scene's trajectory from the requested loop count")

        # 5. judge.py against a mock OpenAI-compatible endpoint
        from PIL import Image
        frames = Path(tmp) / "frames"
        frames.mkdir()
        for i in range(4):
            Image.new("RGB", (64, 36), (60 * i, 0, 0)).save(frames / f"s{i}.jpg")
        with open(frames / "index.csv", "w", newline="") as handle:
            csv.writer(handle).writerows([("token", "file")] + [(f"s{i}", f"s{i}.jpg") for i in range(4)])

        class Mock(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
                top = [dict(token=" Yes", logprob=float(np.log(0.6))), dict(token="No", logprob=float(np.log(0.2))),
                       dict(token="Maybe", logprob=float(np.log(0.2)))]
                reply = json.dumps(dict(choices=[dict(logprobs=dict(content=[dict(top_logprobs=top)]))])).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *a):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        run("judge.py", "--frames", str(frames), "--out", str(Path(tmp) / "scores.csv"),
            "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--model", "mock")
        server.shutdown()
        rows = list(csv.DictReader(open(Path(tmp) / "scores.csv", newline="")))
        assert len(rows) == 4 and all(abs(float(r["score"]) - 0.75) < 1e-6 for r in rows), rows
        print("5. judge client: 4 scenes scored, P(yes) = 0.6 / (0.6 + 0.2) = 0.75 as expected")
    print("all tests passed")


if __name__ == "__main__":
    main()
