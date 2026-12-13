#!/usr/bin/env python3
"""LIBERO evaluation of LoopedWAM / LoopedWAM-E at a chosen budget: simulators on CPU, one batched policy server per GPU.

    source env.sh
    $LWM_PY -m lwm.libero_eval --model elastic --loops 2 --steps 2 --gpus 8 --workers 20 --out results/stage0/E_k2_n2

Protocol: the released one (experiments/libero/eval_libero.py of LoopedWAM): 4 suites x 10 tasks x the 50 official
initial states, one environment per task, 30 settling steps, at most 400 (Spatial, Object, Goal) or 700 (Long)
policy steps, 10 of 32 actions executed per query, noise seed 42 at every query.
--render query renders the two cameras only at the steps where the policy is queried (several times cheaper with
software rendering); --render every is the released behaviour.
Each finished task is written to <out>/<suite>/task<k>.json and skipped when the command is run again.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import queue as queue_module
import time
from pathlib import Path

import numpy as np

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
PLUS = os.environ.get('LWM_LIBERO') == 'plus'      # env.sh then puts LIBERO-Plus on the path in place of LIBERO
MAX_STEPS = {'libero_spatial': 400, 'libero_object': 400, 'libero_goal': 400, 'libero_10': 700}
SETTLING_STEPS = 30
EXECUTED_ACTIONS = 10
NOOP = [0., 0., 0., 0., 0., 0., -1.]
RESOLUTION = 256
CAMERAS = ('agentview_image', 'robot0_eye_in_hand_image')


# ---------------------------------------------------------------------------------------------- policy server
def server(gpu, copy, args, requests, replies):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    from lwm.budget_policy import BudgetPolicy
    models = Path(args.models)
    policy = BudgetPolicy(str(models / 'Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'), args.text_cache,
                          fixed=str(models / 'LoopedWAM/libero/LoopedWAM/policy.pt') if args.model == 'fixed' else None,
                          elastic=str(models / 'LoopedWAM/libero/LoopedWAM-E/policy.pt') if args.model == 'elastic' else None,
                          edit=args.edit)
    log = open(Path(args.out) / f'server_gpu{gpu}_{copy}.jsonl', 'a')
    while True:
        item = requests.get()
        if item is None:
            break
        batch = [item]
        while len(batch) < args.max_batch:
            try:
                item = requests.get_nowait()
            except queue_module.Empty:
                break
            if item is None:
                requests.put(None)
                break
            batch.append(item)
        groups = {}
        for r in batch:
            groups.setdefault((r['loops'], r['steps']), []).append(r)
        for (loops, steps), rs in groups.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            policy.query = [r.get('query', 0) for r in rs]    # index of each query in its episode, for schedules
            actions = policy.act(args.model, loops, steps, [r['image'] for r in rs], [r['state'] for r in rs],
                                 [r['instruction'] for r in rs], [r['seed'] for r in rs])
            torch.cuda.synchronize()
            log.write(json.dumps(dict(loops=loops, steps=steps, batch=len(rs), seconds=time.perf_counter() - t0,
                                      **({'chosen': list(policy.chosen), 'worker': [r['worker'] for r in rs],
                                          'query': policy.query, 'time': time.time()} if policy.choice else {}))) + '\n')
            for r, a in zip(rs, actions):
                replies[r['worker']].put(a)
        log.flush()


# ---------------------------------------------------------------------------------------------- simulator worker
def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64, copy=True)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def observation(obs):
    """-> image float32 [3, 224, 448] in [-1, 1] (agent view | wrist, both rotated by 180 degrees), raw 8-D state."""
    import torch
    from torchvision.transforms.functional import resize
    views = [resize(torch.from_numpy(np.ascontiguousarray(obs[c][::-1, ::-1])).permute(2, 0, 1).float() / 255,
                    [224, 224], antialias=True) for c in CAMERAS]
    image = (torch.cat(views, dim=-1) * 2 - 1).contiguous().numpy()
    state = np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']])
    return image, state


def to_libero_actions(chunk):
    actions = np.array(chunk, dtype=np.float32, copy=True)
    actions[:, -1] = np.sign(-(2 * actions[:, -1] - 1))
    return actions


def set_cameras(env, on):
    for c in CAMERAS:
        env.env.modify_observable(c, 'enabled', on)
        env.env.modify_observable(c, 'active', on)


def sensor_noise(level, obs):
    """LIBERO-Plus degrades the agent-view image inside ControlEnv.step and reset (noise level 1-50, five kinds of
    ten severities). With render-at-query the cameras are off during steps, so the wrapper's own noise is switched
    off and the same per-image operation is applied here to the observations that are rendered."""
    if not level:
        return obs
    from PIL import Image
    from libero.libero.envs import env_wrapper as w
    image = Image.fromarray(np.ascontiguousarray(obs['agentview_image']))
    kind = (w.motion_blur, w.gaussian_blur, w.zoom_blur, w.fog, w.glass_blur)[(level - 1) // 10]
    obs = dict(obs)
    obs['agentview_image'] = np.asarray(kind(image, severity=level - 10 * ((level - 1) // 10))).astype(np.uint8)
    return obs


def run_task(ask, suite_name, task_id, args):
    import random

    import torch
    if not hasattr(np, 'float_'):       # LIBERO-Plus still uses this alias, which NumPy 2 removed
        np.float_ = np.float64
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    if PLUS:    # LIBERO-Plus maps a perturbed task to its base task's initial states inside this method
        load = torch.load
        torch.load = lambda path, **kw: load(path, map_location='cpu', weights_only=False)
        try:
            initial_states = suite.get_task_init_states(task_id)
        finally:
            torch.load = load
    else:
        initial_states = torch.load(Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file,
                                    map_location='cpu', weights_only=False)
    env = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files')) / task.problem_folder /
                                                task.bddl_file),
                             camera_heights=RESOLUTION, camera_widths=RESOLUTION)
    env.seed(args.seed)
    instruction = task.language
    if PLUS:    # its task.language keeps the perturbation suffix of the file name as words
        from lwm.plus_cases import base_instruction
        instruction = env.language_instruction if '_language_' in task.name else base_instruction(suite_name, task.name)
    sparse = args.render == 'query'
    noise_level = getattr(env, 'noise', 0) if sparse else 0
    if noise_level:
        env.noise = 0
    episodes, records = [], []
    try:
        for episode in range(args.trials):
            if sparse:
                set_cameras(env, True)
            if args.init == 'official':
                env.reset()
                obs = env.set_init_state(initial_states[episode])
            else:   # a new initial state drawn by the task's own placement sampler, not one of the 50 official ones
                env.seed(args.init_seed + 100000 * SUITES.index(suite_name) + 1000 * task_id + episode)
                obs = env.reset()
            if sparse:
                set_cameras(env, False)
            for _ in range(SETTLING_STEPS):
                obs, _, done, _ = env.step(NOOP)
            pending, steps, queries, done = [], 0, 0, False
            t0 = time.perf_counter()
            while steps < MAX_STEPS[suite_name]:
                if not pending:
                    if sparse:
                        set_cameras(env, True)
                        obs = sensor_noise(noise_level, env.env._get_observations(force_update=True))
                        set_cameras(env, False)
                    image, state = observation(obs)
                    chunk = ask(dict(image=image, state=state, instruction=instruction, seed=args.seed,
                                     loops=args.loops, steps=args.steps, query=queries))
                    pending = to_libero_actions(chunk)[:args.executed].tolist()
                    if args.save_queries:
                        records.append((episode, queries, np.round((image + 1) * 127.5).astype(np.uint8),
                                        state.astype(np.float32)))
                    queries += 1
                obs, _, done, _ = env.step(pending.pop(0))
                steps += 1
                if done:
                    break
            episodes.append(dict(episode=episode, success=bool(done), steps=steps, queries=queries,
                                 seconds=round(time.perf_counter() - t0, 2)))
    finally:
        env.close()
    if args.save_queries:
        path = Path(args.save_queries) / f'{suite_name}_task{task_id}.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, episode=np.array([r[0] for r in records]), query=np.array([r[1] for r in records]),
                            image=np.stack([r[2] for r in records]), state=np.stack([r[3] for r in records]),
                            success=np.array([e['success'] for e in episodes]), instruction=instruction,
                            suite=suite_name, task=task_id)
    return dict(suite=suite_name, task=task_id, name=task.name, instruction=instruction, seed=args.seed, model=args.model,
                loops=args.loops, steps=args.steps, render=args.render,
                successes=sum(e['success'] for e in episodes), trials=len(episodes), episodes=episodes)


def worker(index, args, todo, requests, reply):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if os.environ.get('MUJOCO_GL') == 'egl':    # render on one of this run's cards, never on another one
        gpus = args.gpus.split(',')
        os.environ['MUJOCO_EGL_DEVICE_ID'] = gpus[index % len(gpus)]
    import torch
    torch.set_num_threads(1)

    def ask(request):
        request['worker'] = index
        requests.put(request)
        return reply.get()

    while (item := todo.get()) is not None:
        suite_name, task_id = item
        try:
            result = run_task(ask, suite_name, task_id, args)
        except Exception as error:      # LIBERO-Plus has thousands of generated scenes: record a broken one, go on
            if not PLUS:
                raise
            result = dict(suite=suite_name, task=task_id, seed=args.seed, model=args.model, loops=args.loops,
                          steps=args.steps, render=args.render, successes=0, trials=0, episodes=[],
                          error=f'{type(error).__name__}: {error}'[:500])
        path = Path(args.out) / suite_name / f'task{task_id}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps(dict(worker=index, suite=suite_name, task=task_id, successes=result['successes'],
                              trials=result['trials'])), flush=True)


# ---------------------------------------------------------------------------------------------- main
def summarize(args):
    summary = dict(model=args.model, loops=args.loops, steps=args.steps, seed=args.seed, render=args.render,
                   edit=args.edit, init=args.init, trials=args.trials, max_batch=args.max_batch,
                   executed=args.executed, suites={})
    for suite_name in args.suites:
        results = [json.loads(p.read_text()) for p in sorted((Path(args.out) / suite_name).glob('task*.json'))]
        successes, trials = sum(r['successes'] for r in results), sum(r['trials'] for r in results)
        summary['suites'][suite_name] = dict(success_rate=successes / max(trials, 1), successes=successes, trials=trials,
                                             tasks=len(results), errors=sum('error' in r for r in results),
                                             per_task={r['task']: r['successes'] / max(r['trials'], 1) for r in results})
    summary['average'] = float(np.mean([s['success_rate'] for s in summary['suites'].values()]))
    rows = [json.loads(line) for p in Path(args.out).glob('server_gpu*.jsonl') for line in p.read_text().splitlines()]
    if rows:
        summary['server'] = dict(batches=len(rows), queries=sum(r['batch'] for r in rows),
                                 mean_batch=float(np.mean([r['batch'] for r in rows])),
                                 median_seconds_per_batch=float(np.median([r['seconds'] for r in rows])))
    (Path(args.out) / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({**{k: round(100 * v['success_rate'], 2) for k, v in summary['suites'].items()},
                      'average': round(100 * summary['average'], 2)}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=('elastic', 'fixed'), required=True)
    p.add_argument('--loops', type=int, default=4)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--models', default=os.environ.get('LWM_MODELS', 'models'))
    p.add_argument('--text-cache', default='data/text_cache')
    p.add_argument('--render', choices=('query', 'every'), default='query')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--suites', default=','.join(SUITES))
    p.add_argument('--tasks', default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--trials', type=int, default=50)
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--servers-per-gpu', type=int, default=4)
    p.add_argument('--max-batch', type=int, default=1,
                   help='1 keeps every query identical to the released single-query code; larger batches change '
                        'bf16 results slightly and make runs depend on timing')
    p.add_argument('--init', choices=('official', 'reset'), default='official',
                   help="reset: new initial states from the task's placement sampler (for calibration data)")
    p.add_argument('--init-seed', type=int, default=0)
    p.add_argument('--save-queries', help='directory for the observations of every query (uint8 images, states)')
    p.add_argument('--edit', help='an edit file of lwm.armc_fit for the fixed model (its loop count replaces --loops)')
    p.add_argument('--cases', help='JSON list of [suite, task index] to run in place of --suites and --tasks')
    p.add_argument('--executed', type=int, default=EXECUTED_ACTIONS,
                   help='actions of the 32-action chunk executed before the next query (released protocol: 10)')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    args.suites = args.suites.split(',')
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.cases:      # a JSON list of [suite, task index], e.g. a LIBERO-Plus subset from lwm.plus_cases
        cases = [(s, int(t)) for s, t in json.loads(Path(args.cases).read_text())]
        args.suites = [s for s in SUITES if any(c[0] == s for c in cases)]
    else:
        cases = [(s, int(t)) for s in args.suites for t in args.tasks.split(',')]
    todo = [(s, t) for s, t in cases if not (Path(args.out) / s / f'task{t}.json').exists()]
    if todo:
        ctx = mp.get_context('spawn')
        jobs, requests = ctx.Queue(), ctx.Queue()
        n = min(args.workers, len(todo))
        replies = [ctx.Queue() for _ in range(n)]
        for item in todo + [None] * n:
            jobs.put(item)
        servers = [ctx.Process(target=server, args=(g, k, args, requests, replies))
                   for g in args.gpus.split(',') for k in range(args.servers_per_gpu)]
        workers = [ctx.Process(target=worker, args=(i, args, jobs, requests, replies[i])) for i in range(n)]
        for proc in servers + workers:
            proc.start()
        failed = False
        while any(w.is_alive() for w in workers):
            time.sleep(2)
            if any(s.exitcode not in (None, 0) for s in servers) or any(w.exitcode not in (None, 0) for w in workers):
                failed = True
                break
        for proc in (workers if failed else []):
            proc.terminate()
        for _ in servers:
            requests.put(None)
        for s in servers:
            s.join(timeout=60)
            if s.is_alive():
                s.terminate()
        if failed:
            raise SystemExit('a process failed; finished tasks are kept, run the same command again to resume')
    summarize(args)


if __name__ == '__main__':
    main()
