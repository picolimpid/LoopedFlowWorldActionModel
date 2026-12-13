#!/usr/bin/env python3
"""The GPU side of the rewrite lab: one process serves the requests of one file and exits, so no card is held
between requests (server03's rule).

    CUDA_VISIBLE_DEVICES=5 $LWM_PY -m lwm.rewrite.engine <request.json>

The file holds one request or a list of them; each names its output file. Every forward pass is the fixed LoopedWAM
at 2 denoising steps on saved query observations (lwm.libero_eval --save-queries); a record is one observation.

Requests
    {"type": "index", "pools": {"lib": dir, ...}, "out": index.json}
        every record of the pools: id "<pool>:<file stem>/e<episode>/q<query>", cluster "<pool>:<file stem>/e<episode>".
    {"type": "export", "out": original.safetensors}
        the action expert's parameters as float32 (what an edit may replace).
    {"type": "score", "pools": {...}, "records": [ids], "sides": [side, ...], "seeds": [42], "chunks": false, "out": x.npz}
        for every record, noise seed and side: mae (mean absolute difference between the side's action chunk and the
        unedited 4-loop chunk over the 10 executed actions, normalized units, same noise) and grip (share of the 10
        actions whose binarized gripper command agrees). Arrays ids, cluster, seeds, mae_<side> [n, seeds],
        grip_<side> [n, seeds], noise_gap [n] (4-loop chunks of the first two seeds, if two are given), and with
        "chunks" the chunks themselves: target [n, seeds, 10, A], chunk_<side>.
    {"type": "read", "pools": {...}, "records": [ids], "side": side, "what": [...], "tokens": "mean" | "all",
     "seed": 42, "teacher": false, "out": x.npz}
        hidden states of one side. what: "pre" (after the 3 pre blocks), "loop" (after each executed loop),
        "core_out", "coda_out", "z" (the noisy action chunk entering a step), "chunk" (the side's final chunk),
        "target" (the unedited 4-loop chunk), and for a block b in 0..11 (0-2 pre, 3-8 the tied core, 9-11 coda):
        "out.b" (block output), "mid.b" (residual stream before its feed-forward part), "a.b" (input of the last
        feed-forward matrix, 2048 wide), "gate.b" (the per-channel factor on the feed-forward output; one row).
        Keys "<what>.s<step>" plus ".r<executed loop>" for core blocks and "loop"; arrays [n, d] (token mean) or
        [n, 32, d], float16. "teacher": every step starts from the 4-loop pass's own input of that step.
    {"type": "signals", "pools": {...}, "records": [ids], "seed": 42, "out": x.npz}
        what a decider could look at before choosing which loops to run, from the unedited 4-loop pass:
        kv_cos_k, kv_cos_v [n, 4, 4]: cosine similarity (per token, then mean over tokens and the 6 core blocks) of
        the cached video keys / values of loop i and loop j; kv_rel_k, kv_rel_v [n, 4, 4]: |K_i - K_j| / |K_j|;
        update [n, steps, 4]: |x_r - x_(r-1)| / |x_(r-1)| of the action tokens over executed loop r (x_0: after pre).
    {"type": "latency", "pools": {...}, "records": [ids], "repeats": 30, "steps": [2, 10], "video": [], "out": x.json}
        wall-clock seconds for one observation at a time (batch 1, after warm-up; median over records x repeats):
        "observe" (image encoding, the video pass that fills the key/value cache, text keys/values) and "act" for
        every number of loops and of denoising steps; "observe_video" the same as "observe" for each video setting
        in "video" (lwm.edits.video_cache), "encode" the image encoding alone. Meaningful only on a card that runs
        nothing else.
A side is {"name", "loops": k, "loop_slots": optional list, "gain": optional g, "video": optional video setting, "steps" / "mix": optional lists with
one number per executed loop (see lwm.edits), "file": optional path}. The file is
either an edit of lwm.edits (torch .pt: maps, gain, weight deltas) or replacement tensors for parameters of the
action expert (.safetensors), which become weight deltas against the checkpoint.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lwm.edits import FixedContext, plain
from lwm.rewrite.records import index_pool

STEPS, EXECUTED, BATCH = 2, 10, 32
SCALARS = ('pre', 'loop', 'core_out', 'coda_out', 'z', 'chunk', 'target')
PARTS = ('out', 'mid', 'a', 'gate')


def load_records(pools, ids):
    """Observations of the ids, in the given order; each file is read once."""
    by_file = {}
    for i in ids:
        pool, rest = i.split(':', 1)
        by_file.setdefault((pool, rest.split('/')[0]), []).append(i)
    found = {}
    for (pool, stem), wanted in by_file.items():
        with np.load(os.path.join(pools[pool], stem + '.npz'), allow_pickle=False) as d:
            episode, query, image, state, instruction = d['episode'], d['query'], d['image'], d['state'], str(d['instruction'])
        rows = {f'{pool}:{stem}/e{e}/q{q}': n for n, (e, q) in enumerate(zip(episode.tolist(), query.tolist()))}
        for i in wanted:
            n = rows[i]
            found[i] = dict(id=i, image=image[n], state=state[n], instruction=instruction)
    return [found[i] for i in ids]


class Engine:
    def __init__(self, models=None, text_cache='data/text_cache'):
        from lwm.budget_policy import BudgetPolicy
        models = Path(models or os.environ.get('LWM_MODELS', 'models'))
        self.policy = BudgetPolicy(str(models / 'Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'), text_cache,
                                   fixed=str(models / 'LoopedWAM/libero/LoopedWAM/policy.pt'))
        self.model = self.policy.models['fixed']
        self.params = dict(self.model.action_expert.named_parameters())

    # ---------------------------------------------------------------------------------------------- pieces
    def edit_of(self, side):
        k = int(side['loops'])
        edit = plain(k, side['name'])
        path = side.get('file')
        if path and path.endswith('.safetensors'):
            from safetensors.torch import load_file
            for name, tensor in load_file(path).items():
                original = self.params[name].data
                if tuple(tensor.shape) != tuple(original.shape):
                    raise ValueError(f'{name}: shape {tuple(tensor.shape)}, the parameter has {tuple(original.shape)}')
                edit['weights'][name] = tensor.float() - original.float().cpu()
        elif path:
            loaded = torch.load(path, map_location='cpu', weights_only=False)
            edit.update(maps=loaded.get('maps', {}), gain=loaded.get('gain'), weights=loaded.get('weights', {}),
                        steps=loaded.get('steps'), mix=loaded.get('mix'), video=loaded.get('video'))
            if loaded.get('loops') == k:
                edit['loop_slots'] = loaded['loop_slots']
            elif edit['maps']:
                raise ValueError(f"{path} has maps for {loaded.get('loops')} loops and cannot run with {k}")
        if side.get('loop_slots'):
            edit['loop_slots'] = [int(x) for x in side['loop_slots']]
            edit['loops'] = len(edit['loop_slots'])
        if side.get('gain') is not None:
            edit['gain'] = float(side['gain'])
        if side.get('video'):       # video loops executed, see lwm.edits.video_cache
            edit['video'] = [int(x) for x in side['video']]
        for key in ('steps', 'mix'):
            if side.get(key):
                edit[key] = [float(x) for x in side[key]]
            if edit.get(key) and len(edit[key]) != len(edit['loop_slots']):
                raise ValueError(f"{side['name']}: {key} needs one number per executed loop")
        return edit

    def batches(self, pools, ids):
        for lo in range(0, len(ids), BATCH):
            part = load_records(pools, ids[lo:lo + BATCH])
            images = np.stack([x['image'] for x in part]).astype(np.float32) / 127.5 - 1
            image, proprio, context, mask, _ = self.policy.inputs(
                'fixed', images, [x['state'] for x in part], [x['instruction'] for x in part], [42] * len(part))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                yield FixedContext(self.model, self.model.encode_image(image), proprio, context, mask), len(part)

    def noise(self, seed, n):
        return torch.stack([self.policy.noise(seed, self.model.action_dim)] * n).to(self.policy.device)

    def run(self, ctx, noise, edit, **kw):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return ctx.rollout(noise, STEPS, edit, **kw).float()

    def gripper(self, z):
        return self.policy.norm['fixed']['action'].backward(z[:, :EXECUTED].cpu())[..., 6] > 0.5

    # ---------------------------------------------------------------------------------------------- requests
    def export(self, req):
        from safetensors.torch import save_file
        save_file({n: p.data.float().cpu().contiguous() for n, p in self.params.items()}, req['out'])
        return dict(tensors=len(self.params), dtype=str(next(iter(self.params.values())).dtype))

    def score(self, req):
        ids, seeds = list(req['records']), [int(s) for s in req.get('seeds', [42])]
        edits = {s['name']: self.edit_of(s) for s in req['sides']}
        mae = {n: [] for n in edits}
        grip = {n: [] for n in edits}
        chunks = {n: [] for n in edits} if req.get('chunks') else None
        targets, gap = [], []
        for ctx, n in self.batches(req['pools'], ids):
            rows = {name: ([], [], []) for name in edits}
            refs = []
            for seed in seeds:
                noise = self.noise(seed, n)
                ref = self.run(ctx, noise, plain(4))[:, :EXECUTED]
                refs.append(ref)
                hold = self.gripper(ref)
                for name, edit in edits.items():
                    out = self.run(ctx, noise, edit)
                    if not torch.isfinite(out).all():
                        raise ValueError(f'side {name}: non-finite action chunk')
                    rows[name][0].append((out[:, :EXECUTED] - ref).abs().mean((1, 2)).cpu())
                    rows[name][1].append((self.gripper(out) == hold).float().mean(1))
                    rows[name][2].append(out[:, :EXECUTED].cpu())
            for name in edits:
                mae[name].append(torch.stack(rows[name][0], 1))
                grip[name].append(torch.stack(rows[name][1], 1))
                if chunks is not None:
                    chunks[name].append(torch.stack(rows[name][2], 1))
            if chunks is not None:
                targets.append(torch.stack([r.cpu() for r in refs], 1))
            if len(seeds) > 1:
                gap.append((refs[1] - refs[0]).abs().mean((1, 2)).cpu())
        out = dict(ids=np.array(ids), cluster=np.array([i.rsplit('/', 1)[0] for i in ids]), seeds=np.array(seeds))
        for name in edits:
            out['mae_' + name] = torch.cat(mae[name]).numpy().astype(np.float32)
            out['grip_' + name] = torch.cat(grip[name]).numpy().astype(np.float32)
            if chunks is not None:
                out['chunk_' + name] = torch.cat(chunks[name]).numpy().astype(np.float32)
        if chunks is not None:
            out['target'] = torch.cat(targets).numpy().astype(np.float32)
        if gap:
            out['noise_gap'] = torch.cat(gap).numpy().astype(np.float32)
        np.savez(req['out'], **out)
        return dict(records=len(ids), sides=list(edits), seeds=seeds)

    def signals(self, req):
        from lwm.edits import CORE, LOOPS, PRE
        ids, seed = list(req['records']), int(req.get('seed', 42))
        store = {k: [] for k in ('kv_cos_k', 'kv_cos_v', 'kv_rel_k', 'kv_rel_v', 'update')}
        for ctx, n in self.batches(req['pools'], ids):
            for tag, cache in (('k', ctx.keys), ('v', ctx.values)):
                cos, rel = torch.zeros(n, LOOPS, LOOPS), torch.zeros(n, LOOPS, LOOPS)
                for b in range(CORE):
                    x = [cache[PRE + CORE * loop + b].float() for loop in range(LOOPS)]
                    for i in range(LOOPS):
                        for j in range(LOOPS):
                            c = torch.nn.functional.cosine_similarity(x[i], x[j], dim=-1)
                            cos[:, i, j] += c.reshape(n, -1).mean(1).cpu() / CORE
                            rel[:, i, j] += ((x[i] - x[j]).reshape(n, -1).norm(dim=1)
                                             / x[j].reshape(n, -1).norm(dim=1)).cpu() / CORE
                store['kv_cos_' + tag].append(cos)
                store['kv_rel_' + tag].append(rel)
            traces = []
            self.run(ctx, self.noise(seed, n), plain(4), traces=traces)
            steps = []
            for t in traces:
                states = [t['pre'].float()] + [x.float() for x in t['loop']]
                steps.append(torch.stack([(b - a).reshape(n, -1).norm(dim=1) / a.reshape(n, -1).norm(dim=1)
                                          for a, b in zip(states, states[1:])], 1).cpu())
            store['update'].append(torch.stack(steps, 1))
        out = {k: torch.cat(v).numpy().astype(np.float32) for k, v in store.items()}
        np.savez(req['out'], ids=np.array(ids), cluster=np.array([i.rsplit('/', 1)[0] for i in ids]), **out)
        return dict(records=len(ids), arrays={k: list(v.shape) for k, v in out.items()})

    def latency(self, req):
        ids, repeats = list(req['records']), int(req.get('repeats', 30))
        clock = lambda: (torch.cuda.synchronize(), time.perf_counter())[1]
        observe, act, observe_video, encode = [], {}, {}, []
        for i in ids:
            part = load_records(req['pools'], [i])
            images = np.stack([x['image'] for x in part]).astype(np.float32) / 127.5 - 1
            image, proprio, context, mask, _ = self.policy.inputs(
                'fixed', images, [x['state'] for x in part], [x['instruction'] for x in part], [42])
            for rep in range(repeats + 3):
                t0 = clock()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ctx = FixedContext(self.model, self.model.encode_image(image), proprio, context, mask)
                if rep >= 3:
                    observe.append(clock() - t0)
            for video in req.get('video', []):       # observing with fewer video loops (lwm.edits.video_cache)
                for rep in range(repeats + 3):
                    t0 = clock()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        FixedContext(self.model, self.model.encode_image(image), proprio, context, mask, video=video)
                    if rep >= 3:
                        observe_video.setdefault(''.join(map(str, video)), []).append(clock() - t0)
            for rep in range(repeats + 3):           # image encoding alone
                t0 = clock()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    self.model.encode_image(image)
                if rep >= 3:
                    encode.append(clock() - t0)
            noise = self.noise(42, 1)
            for steps in req.get('steps', [2, 10]):
                for k in (1, 2, 3, 4):
                    for rep in range(repeats + 3):
                        t0 = clock()
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            ctx.rollout(noise, int(steps), plain(k))
                        if rep >= 3:
                            act.setdefault(f'k{k}_n{steps}', []).append(clock() - t0)
        result = dict(observe=float(np.median(observe)), act={k: float(np.median(v)) for k, v in act.items()},
                      observe_video={k: float(np.median(v)) for k, v in observe_video.items()},
                      encode=float(np.median(encode)),
                      records=len(ids), repeats=repeats, gpu=torch.cuda.get_device_name(0))
        Path(req['out']).write_text(json.dumps(result, indent=1))
        return result

    def read(self, req):
        ids, what, seed = list(req['records']), list(req['what']), int(req.get('seed', 42))
        every = req.get('tokens', 'mean') == 'all'
        edit = self.edit_of(req['side'])
        blocks = sorted({int(w.split('.')[1]) for w in what if '.' in w})
        for w in what:
            if w not in SCALARS and not (w.split('.')[0] in PARTS and w.split('.')[1].isdigit() and 0 <= int(w.split('.')[1]) < 12):
                raise ValueError(f'unknown item {w!r}')
        store = {}

        def put(key, x):
            x = x.float()
            if x.dim() == 3 and not every and x.shape[-1] > 64:     # action chunks keep their 32 steps
                x = x.mean(1)
            store.setdefault(key, []).append(x.to(torch.float16).cpu())

        for ctx, n in self.batches(req['pools'], ids):
            noise = self.noise(seed, n)
            teacher = []
            target = self.run(ctx, noise, plain(4), traces=teacher)
            traces = []
            out = self.run(ctx, noise, edit, traces=traces, want=blocks,
                           inputs=[t['z'] for t in teacher] if req.get('teacher') else None)
            for w in what:
                if w == 'chunk':
                    put('chunk', out)
                elif w == 'target':
                    put('target', target)
            for j, t in enumerate(traces):
                for w in what:
                    if w in ('pre', 'core_out', 'coda_out', 'z'):
                        put(f'{w}.s{j}', t[w])
                    elif w == 'loop':
                        for r, x in enumerate(t['loop'], start=1):
                            put(f'loop.s{j}.r{r}', x)
                    elif '.' in w:
                        part, b = w.split('.')
                        for (index, r), rec in t['tape'].items():
                            if index == int(b):
                                x = rec[part]
                                if part == 'gate':      # the same for every record and token: keep one row
                                    x = x.float().reshape(-1, x.shape[-1])[:1].expand(n, -1)
                                put(f'{w}.s{j}' + (f'.r{r}' if r else ''), x)
        out = {k: torch.cat(v).numpy() for k, v in store.items()}
        np.savez(req['out'], ids=np.array(ids), **out)
        return dict(records=len(ids), arrays={k: list(v.shape) for k, v in out.items()})


def main():
    path = Path(sys.argv[1])
    requests = json.loads(path.read_text())
    requests = requests if isinstance(requests, list) else [requests]
    start, engine, done = time.time(), None, []
    for req in requests:
        t0 = time.time()
        try:
            if req['type'] == 'index':
                rows = [r for name, folder in req['pools'].items() for r in index_pool(name, folder)]
                Path(req['out']).write_text(json.dumps(rows))
                info = dict(records=len(rows))
            else:
                if engine is None:
                    engine = Engine()
                with torch.inference_mode():
                    info = getattr(engine, req['type'])(req)
            done.append(dict(type=req['type'], out=req['out'], ok=True, seconds=round(time.time() - t0, 1), **info))
        except Exception as error:      # the caller reads the message; later requests of the file still run
            done.append(dict(type=req.get('type'), out=req.get('out'), ok=False, error=f'{type(error).__name__}: {error}'))
        path.with_suffix('.done.json').write_text(json.dumps(dict(seconds=round(time.time() - start, 1), requests=done)))
    print(json.dumps(dict(seconds=round(time.time() - start, 1), ok=[d['ok'] for d in done])))


if __name__ == '__main__':
    main()
