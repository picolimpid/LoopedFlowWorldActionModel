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
from loopedwam.models.elastic import load_elastic
from loopedwam.models.loopedwam import ACTION_HORIZON, load_checkpoint


def fixed_rollout(model, latents, proprio, context, context_mask, noise, loops, steps, edit=None):
    """Normalized action chunks [B, 32, A] from the fixed LoopedWAM with `loops` action loops (or an edit) and `steps` steps."""
    from lwm.edits import FixedContext, plain
    edit = edit or plain(loops)
    return FixedContext(model, latents, proprio, context, context_mask, video=edit.get('video')).rollout(noise, steps, edit)


class BudgetPolicy:
    """policy.act('elastic' | 'fixed', loops, steps, images, states, instructions, seeds) -> actions [B, 32, A]."""

    def __init__(self, vae, text_cache, *, fixed=None, elastic=None, benchmark='libero', device='cuda', edit=None):
        self.device = device
        self.edit = torch.load(edit, map_location='cpu', weights_only=False) if isinstance(edit, str) else edit
        self.choice = self.edit.pop('choice', None) if isinstance(self.edit, dict) else None    # lwm.budget_decider
        self.chosen = []                    # names of the budgets chosen by the last act() call, one per observation
        self.query = None                   # index of each observation in its episode, set by the caller before act()
        self._random = np.random.default_rng(self.choice.get('seed', 0)) if self.choice else None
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

    def choose_and_roll(self, parent, latents, proprio, context, mask, noise, steps):
        """A budget per observation (lwm.budget_decider): 'low' where the decider's predicted cost of the low budget
        is at most the threshold (kind 'decide'), with probability `share` (kind 'random'), or always (kind
        'always'); 'high' otherwise. With `period` and `phases` the low budget is allowed only on the queries of an
        episode whose index modulo `period` is in `phases` (period 2, phases [1]: never on two queries in a row)."""
        from lwm.edits import FixedContext, plain
        c = self.choice
        self.chosen, out = [], []
        for i in range(len(noise)):
            one = (parent, latents[i:i + 1], proprio[i:i + 1], context[i:i + 1], mask[i:i + 1])
            ctx = None      # built after the choice where the choice does not read it, with the chosen edit's video loops
            if c.get('period') and (self.query[i] if self.query else 0) % c['period'] not in c['phases']:
                low = False
            elif c['kind'] == 'always':
                low = True
            elif c['kind'] == 'random':
                low = self._random.random() < c['share']
            else:
                d = c['decider']
                ctx = FixedContext(*one)
                x = (ctx.pre_state(noise[i:i + 1], steps).double().cpu() - d['mu']) / d['sd']
                dist = (x ** 2).sum(1)[:, None] + d['norm'][None] - 2 * x @ d['support'].T
                low = float(torch.exp(-d['g'] * dist) @ d['alpha'] + d['mean']) <= c['threshold']
            name = c['low_name'] if low else c['high_name']
            edit = (c['low'] if low else c['high']) or plain(4)
            self.chosen.append(name)
            ctx = ctx or FixedContext(*one, video=edit.get('video'))
            out.append(ctx.rollout(noise[i:i + 1], steps, edit))
        return torch.cat(out)

    def parent(self, name):
        return self.models[name].parent if name == 'elastic' else self.models[name]

    def noise(self, seed, action_dim):
        """The released evaluation draws every query's noise from a CPU generator seeded with `seed`."""
        if seed not in self._noise:
            generator = torch.Generator(device='cpu').manual_seed(int(seed))
            self._noise[seed] = torch.randn((1, ACTION_HORIZON, action_dim), generator=generator,
                                            dtype=torch.float32)[0]
        return self._noise[seed]

    def inputs(self, name, images, states, instructions, seeds):
        """-> image, normalized proprioception, text context, text mask, noise, all on the device."""
        parent, norm, dev = self.parent(name), self.norm[name], self.device
        proprio = torch.stack([norm['state'].forward(torch.as_tensor(np.asarray(s, dtype=np.float32)))
                               for s in states]).to(dev, torch.float32)
        text = [self.text(DEFAULT_PROMPT.format(task=i)) for i in instructions]
        context = torch.stack([c for c, _ in text]).to(dev, torch.float32)
        mask = torch.stack([m for _, m in text]).to(dev, torch.bool)
        noise = torch.stack([self.noise(s, parent.action_dim) for s in seeds]).to(dev)
        image = torch.as_tensor(np.asarray(images)).to(dev, torch.float32)
        return image, proprio, context, mask, noise

    @torch.inference_mode()
    def act(self, name, loops, steps, images, states, instructions, seeds, normalized=False):
        """images: [B, 3, H, W] in [-1, 1]; states: raw proprioception [B, D]; loops: int or one int per step.
        With an edit loaded, the fixed model runs the edit's loops and `loops` is ignored."""
        model, parent, norm = self.models[name], self.parent(name), self.norm[name]
        image, proprio, context, mask, noise = self.inputs(name, images, states, instructions, seeds)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            latents = parent.encode_image(image)
            if name == 'elastic':
                sample = dict(first_frame_latents=latents, proprio=proprio[:, None], context=context,
                              context_mask=mask)
                schedule = (loops,) * steps if isinstance(loops, int) else tuple(loops)
                z = model.rollout(sample, schedule, noise)
            elif self.choice:
                z = self.choose_and_roll(parent, latents, proprio, context, mask, noise, steps)
            else:
                z = fixed_rollout(parent, latents, proprio, context, mask, noise, loops, steps, edit=self.edit)
        z = z.float().cpu()
        if not torch.isfinite(z).all():
            raise ValueError('non-finite action chunk')
        return z.numpy() if normalized else norm['action'].backward(z).numpy()
