"""Batched inference of LoopedWAM (fixed) and LoopedWAM-E (elastic) with the compute budget chosen per call.

A budget is (action loops, denoising steps). The elastic model was trained for loops in {1, 2, 4} and steps in
{2, 5, 10}; the fixed model was trained with 4 loops and is run here with fewer loops the way LoopedWAM-E runs
them (pre blocks, the last `loops` core loops, coda blocks), without the elastic model's step condition.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from loopedwam.data.normalizer import MODES, load_normalizers
from loopedwam.data.text import DEFAULT_PROMPT, TextCache
from loopedwam.models.elastic import action_core, cache_text_kv, load_elastic
from loopedwam.models.loopedwam import ACTION_HORIZON, load_checkpoint
from loopedwam.models.wan_video_dit import sinusoidal_embedding_1d


def fixed_rollout(model, latents, proprio, context, context_mask, noise, loops, steps, core=action_core):
    """Normalized action chunks [B, 32, A] from the fixed LoopedWAM with `loops` action loops and `steps` steps."""
    context, context_mask = model._append_proprio_to_context(context, context_mask, proprio)
    keys, values, attention = model.prefill(latents, context, context_mask)
    expert = model.action_expert
    embedded = expert.text_embedding(context)
    mask = context_mask[:, None, :].expand(-1, ACTION_HORIZON, -1)
    text_kv = cache_text_kv(expert, embedded)
    z = noise
    times, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=steps, device=z.device, dtype=z.dtype, shift_override=None)
    schedule = (loops,) * steps if isinstance(loops, int) else tuple(loops)
    for t, delta, k in zip(times, deltas, schedule):
        emb = expert.time_embedding(sinusoidal_embedding_1d(expert.freq_dim, t.expand(len(z))))
        tmod = expert.time_projection(emb).unflatten(1, (6, expert.hidden_dim))
        out = core(model.mot, expert.action_encoder(z), expert.get_freqs(z.shape[1]), tmod, mask, keys, values,
                   attention, loops=k, text_kv=text_kv)
        z = z + expert.post(out) * delta
    return z


class BudgetPolicy:
    """policy.act('elastic' | 'fixed', loops, steps, images, states, instructions, seeds) -> actions [B, 32, A]."""

    def __init__(self, vae, text_cache, *, fixed=None, elastic=None, benchmark='libero', device='cuda'):
        self.device = device
        self.models, self.norm = {}, {}
        if elastic:
            self.models['elastic'], _ = load_elastic(elastic, vae, device=device)
            self.norm['elastic'] = load_normalizers(str(Path(elastic).with_name('dataset_stats.json')), MODES[benchmark])
        if fixed:
            model, payload = load_checkpoint(fixed, vae, device=device)
            if 'student_action' in payload:
                raise ValueError(f'{fixed} is a LoopedWAM-E file: its action expert holds the student, not the fixed model')
            self.models['fixed'] = model.eval().requires_grad_(False)
            self.norm['fixed'] = load_normalizers(str(Path(fixed).with_name('dataset_stats.json')), MODES[benchmark])
        self.text = TextCache(text_cache)
        self._noise = {}

    def parent(self, name):
        return self.models[name].parent if name == 'elastic' else self.models[name]

    def noise(self, seed, action_dim):
        """The released evaluation draws every query's noise from a CPU generator seeded with `seed`."""
        if seed not in self._noise:
            generator = torch.Generator(device='cpu').manual_seed(int(seed))
            self._noise[seed] = torch.randn((1, ACTION_HORIZON, action_dim), generator=generator,
                                            dtype=torch.float32)[0]
        return self._noise[seed]

    @torch.inference_mode()
    def act(self, name, loops, steps, images, states, instructions, seeds, normalized=False):
        """images: [B, 3, H, W] in [-1, 1]; states: raw proprioception [B, D]; loops: int or one int per step."""
        model, parent, norm = self.models[name], self.parent(name), self.norm[name]
        dev = self.device
        proprio = torch.stack([norm['state'].forward(torch.as_tensor(np.asarray(s, dtype=np.float32)))
                               for s in states]).to(dev, torch.float32)
        text = [self.text(DEFAULT_PROMPT.format(task=i)) for i in instructions]
        context = torch.stack([c for c, _ in text]).to(dev, torch.float32)
        mask = torch.stack([m for _, m in text]).to(dev, torch.bool)
        noise = torch.stack([self.noise(s, parent.action_dim) for s in seeds]).to(dev)
        image = torch.as_tensor(np.asarray(images)).to(dev, torch.float32)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            latents = parent.encode_image(image)
            if name == 'elastic':
                sample = dict(first_frame_latents=latents, proprio=proprio[:, None], context=context,
                              context_mask=mask)
                schedule = (loops,) * steps if isinstance(loops, int) else tuple(loops)
                z = model.rollout(sample, schedule, noise)
            else:
                z = fixed_rollout(parent, latents, proprio, context, mask, noise, loops, steps)
        z = z.float().cpu()
        if not torch.isfinite(z).all():
            raise ValueError('non-finite action chunk')
        return z.numpy() if normalized else norm['action'].backward(z).numpy()
