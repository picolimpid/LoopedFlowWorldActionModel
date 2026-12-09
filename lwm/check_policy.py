#!/usr/bin/env python3
"""Checks of lwm.budget_policy against the released inference code, on synthetic observations (one GPU).

    CUDA_VISIBLE_DEVICES=8 $LWM_PY -m lwm.check_policy
1. fixed model, 4 loops: batched fixed_rollout equals LoopedWAM.infer_action.
2. elastic model: batched act equals LoopedWAME.infer_action for three budgets.
3. the two checkpoints hold different action-expert weights.
4. latency per budget at batch 1 (median of 20 calls after warm-up).
"""
import os
import time
from pathlib import Path

import numpy as np
import torch

from loopedwam.data.text import DEFAULT_PROMPT
from lwm.budget_policy import BudgetPolicy


def main():
    models = Path(os.environ['LWM_MODELS'])
    policy = BudgetPolicy(str(models / 'Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'), 'data/text_cache',
                          fixed=str(models / 'LoopedWAM/libero/LoopedWAM/policy.pt'),
                          elastic=str(models / 'LoopedWAM/libero/LoopedWAM-E/policy.pt'))
    from libero.libero import benchmark
    tasks = [benchmark.get_benchmark_dict()['libero_10']().get_task(t).language for t in range(3)]
    rng = np.random.default_rng(0)
    images = (rng.random((3, 3, 224, 448), dtype=np.float32) * 2 - 1)
    states = rng.normal(size=(3, 8)).astype(np.float32) * 0.1
    seeds = [42, 42, 42]

    def native(name, i, **kw):
        model, norm = policy.models[name], policy.norm[name]
        proprio = norm['state'].forward(torch.as_tensor(states[i]))
        context, mask = policy.text(DEFAULT_PROMPT.format(task=tasks[i]))
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            return model.infer_action(torch.as_tensor(images[i]), proprio, context, mask, seed=42, **kw).numpy()

    ours = policy.act('fixed', 4, 10, images, states, tasks, seeds, normalized=True)
    ref = np.stack([native('fixed', i, num_inference_steps=10) for i in range(3)])
    print(f'1. fixed (4,10): max |ours - released| = {np.abs(ours - ref).max():.4f}, action scale {np.abs(ref).mean():.3f}')
    for loops, steps in ((1, 2), (2, 5), (4, 10)):
        ours = policy.act('elastic', loops, steps, images, states, tasks, seeds, normalized=True)
        ref = np.stack([native('elastic', i, action_loops=loops, steps=steps) for i in range(3)])
        print(f'2. elastic ({loops},{steps}): max |ours - released| = {np.abs(ours - ref).max():.4f}')
    a = policy.models['fixed'].action_expert.state_dict()
    b = policy.models['elastic'].student_action.state_dict()
    c = policy.models['elastic'].parent.action_expert.state_dict()
    diff = lambda x, y: max(float((x[k].float() - y[k].float()).abs().max()) for k in x)
    print(f'3. max weight difference: fixed vs student {diff(a, b):.4f}; fixed vs the "-E" file\'s parent {diff(a, c):.4f}; '
          f'student vs "-E" parent {diff(b, c):.4f}')
    for name, budgets in (('elastic', ((1, 2), (2, 2), (4, 2), (4, 5), (4, 10))), ('fixed', ((1, 2), (2, 2), (4, 2), (4, 10)))):
        for loops, steps in budgets:
            times = []
            for j in range(25):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                policy.act(name, loops, steps, images[:1], states[:1], tasks[:1], seeds[:1])
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            t16 = []
            im16, st16 = np.repeat(images[:1], 16, 0), np.repeat(states[:1], 16, 0)
            for j in range(6):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                policy.act(name, loops, steps, im16, st16, tasks[:1] * 16, [42] * 16)
                torch.cuda.synchronize()
                t16.append(time.perf_counter() - t0)
            print(f'4. {name} ({loops},{steps}): {1000 * np.median(times[5:]):.1f} ms at batch 1, '
                  f'{1000 * np.median(t16[1:]):.1f} ms at batch 16')
    out = policy.act('fixed', 2, 2, images, states, tasks, seeds, normalized=True)
    ref = policy.act('fixed', 4, 2, images, states, tasks, seeds, normalized=True)
    print(f'5. fixed (2,2) vs fixed (4,2): mean |difference| = {np.abs(out - ref).mean():.4f} (random images)')


if __name__ == '__main__':
    main()
