#!/usr/bin/env python3
"""Ask a vision-language model one yes/no question per scene and keep P(yes) as the scene's score.

    python judge.py --frames frames/ --out scores.csv --base-url http://localhost:8000/v1 --model <served name>

Works with any OpenAI-compatible chat endpoint that returns token log-probabilities (vLLM serving an open
vision-language or decision model; api.openai.com). The key is read from the environment variable named by
--key-env (default OPENAI_API_KEY; "EMPTY" is sent if it is unset, which vLLM accepts). Standard library only.
P(yes) = p(yes) / (p(yes) + p(no)) from the first answer token's top log-probabilities; 0.5 if neither appears.
Scenes already in --out are skipped, so the command can be rerun after an interruption.

Jev (TypeSafe's System One API) is not an OpenAI-compatible endpoint and is not implemented here: it needs its
own request (a `noul` question with the image in `state`), written by someone who can test it with a key.
"""
import argparse
import base64
import concurrent.futures
import csv
import json
import math
import os
import urllib.request
from pathlib import Path

QUESTION = ("This is the front camera of a car that is driving itself. Does the next few seconds of driving here "
            "need unusual care, for example because of a tight turn, an obstacle or road user close to the path, "
            "an unclear lane, or bad visibility? Answer with one word: yes or no.")


def p_yes(top):
    """top: [{'token': str, 'logprob': float}] of the first answer token."""
    yes = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() in ("yes", "y"))
    no = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() in ("no", "n"))
    return yes / (yes + no) if yes + no > 0 else 0.5


def ask(path, a, key):
    image = base64.b64encode(Path(path).read_bytes()).decode()
    body = dict(model=a.model, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20,
                messages=[dict(role="user", content=[
                    dict(type="image_url", image_url=dict(url=f"data:image/jpeg;base64,{image}")),
                    dict(type="text", text=a.question)])])
    request = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for attempt in range(a.retries):
        try:
            with urllib.request.urlopen(request, timeout=a.timeout) as response:
                reply = json.load(response)
            return p_yes(reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"])
        except Exception as error:   # network errors and malformed replies are retried, then reported
            last = error
    raise RuntimeError(f"{path}: {last}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", required=True, help="directory written by export_frames.py")
    p.add_argument("--out", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--key-env", default="OPENAI_API_KEY")
    p.add_argument("--question", default=QUESTION)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--timeout", type=float, default=120)
    a = p.parse_args()
    key = os.environ.get(a.key_env, "EMPTY")
    frames = Path(a.frames)
    with open(frames / "index.csv", newline="") as handle:
        index = list(csv.DictReader(handle))
    done = set()
    if os.path.exists(a.out):
        with open(a.out, newline="") as handle:
            done = {row["token"] for row in csv.DictReader(handle)}
    todo = [row for row in index if row["token"] not in done]
    print(f"{len(index)} scenes, {len(todo)} to ask")
    with open(a.out, "a", newline="") as handle, concurrent.futures.ThreadPoolExecutor(a.parallel) as pool:
        writer = csv.writer(handle)
        if not done:
            writer.writerow(("token", "score"))
        futures = {pool.submit(ask, frames / row["file"], a, key): row["token"] for row in todo}
        for future in concurrent.futures.as_completed(futures):
            writer.writerow((futures[future], f"{future.result():.6f}"))
            handle.flush()
    print(f"scores -> {a.out}")


if __name__ == "__main__":
    main()
