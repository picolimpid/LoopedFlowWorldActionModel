"""Gradient-free edits of the fixed LoopedWAM's action pass, and the pass itself with capture points.

An edit is a plain dict (saved with torch.save):
    name        label
    loops       k, the number of core loops executed
    loop_slots  for each executed loop, the video loop (1..4) whose cached keys/values it reads;
                LoopedWAM-E's "late alignment" is [4 - k + 1, ..., 4]
    maps        {(step, r): (M [d, d], b [d])}: x <- x @ M + b after executed loop r (r = 0: after the pre blocks)
                at denoising step `step`; step -1 means every step
    gain        None or g: x <- x_pre + g * (x - x_pre) after the last executed loop (x_pre: state after the pre blocks)
    steps       optional, one number per executed loop: the loop's update is scaled before the next loop reads it,
                x_r <- x_(r-1) + steps[r-1] * (F(x_(r-1)) - x_(r-1)) (the loops as Euler steps in depth, with a step
                size each)
    mix         optional, one number per executed loop: the loops run unchanged and the core's output is
                x_pre + sum_r mix[r-1] * (x_r - x_(r-1)) (gain g is mix = [g] * k)
    weights     {parameter name in the action expert: tensor added to it}, active at every application (tied)
Maps add parameters next to the model; weights change the model's own (tied) parameters.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from loopedwam.models.loopedwam import ACTION_HORIZON
from loopedwam.models.elastic import cache_text_kv
from loopedwam.models.wan_video_dit import flash_attention, modulate, sinusoidal_embedding_1d

PRE, CORE, CODA, LOOPS = 3, 6, 3, 4
LAST_CORE = PRE + CORE - 1   # physical index of the last block of the tied core


ALIGN = {}      # {k: video loops read by the k executed loops}; empty: the last k (set by lwm.armc_fit --align only)


def late(k):
    return list(ALIGN.get(k) or range(LOOPS - k + 1, LOOPS + 1))


def plain(k, name=None):
    return dict(name=name or f'unedited_k{k}', loops=k, loop_slots=late(k), maps={}, gain=None, weights={})


def block_pass(mot, index, slot, x, freqs, tmod, context_mask, keys, values, mask, text_kv, tape=None):
    """One action block (the computation of loopedwam.models.elastic._block), optionally recording the inputs of the
    last feed-forward layer: a (its input), gate, mid (the residual stream before it) and out."""
    block = mot.mixtures['action'].blocks[index]
    io = mot._build_expert_attention_io(mot.mixtures['action'], block, x, freqs, tmod)
    mixed = mot._mixed_attention(io[0], torch.cat((keys[slot], io[1]), 1), torch.cat((values[slot], io[2]), 1), mask)
    x = block.gate(io[3], io[4], block.self_attn.o(mixed))
    ca = block.cross_attn
    q = ca.norm_q(ca.q(block.norm3(x)))
    k, v = text_kv[index]
    x = x + ca.o(flash_attention(q, k, v, ca.num_heads, ctx_mask=context_mask.unsqueeze(1)))
    a = block.ffn[1](block.ffn[0](modulate(block.norm2(x), io[5], io[6])))
    out = block.gate(x, io[7], block.ffn[2](a))
    if tape is not None:
        tape.append(dict(a=a, gate=io[7], mid=x, out=out))
    return out


def _map(x, edit, step, r):
    m = edit['maps'].get((step, r), edit['maps'].get((-1, r)))
    if m is None:
        return x
    M, b = m
    return (x.float() @ M.to(x.device, torch.float32) + b.to(x.device, torch.float32)).to(x.dtype)


def edited_core(mot, tokens, freqs, tmod, context_mask, keys, values, mask, *, edit, text_kv, step=0, trace=None):
    """pre -> the edit's core loops -> coda. `trace` (a dict) receives 'pre', 'loop' (state after each executed loop,
    before its map), 'last' (the records of the last core block at each executed loop), 'core_out', 'coda_out', and
    'tape': the records of every block listed in trace['want'] (physical indices 0..11), keyed (index, r) with r the
    executed loop of a core block and 0 for the pre and coda blocks."""
    args = (freqs, tmod, context_mask, keys, values, mask, text_kv)
    want = trace.get('want', ()) if trace is not None else ()
    if trace is not None:
        trace.update(loop=[], last=[], tape={})

    def run(index, slot, x, r):
        tape = [] if trace is not None and (index in want or (index == LAST_CORE and r > 0)) else None
        x = block_pass(mot, index, slot, x, *args, tape=tape)
        if tape:
            if index == LAST_CORE and r > 0:
                trace['last'].append(tape[0])
            if index in want:
                trace['tape'][(index, r)] = tape[0]
        return x

    x = tokens
    for j in range(PRE):
        x = run(j, j, x, 0)
    pre = x
    if trace is not None:
        trace['pre'] = pre
    x = _map(x, edit, step, 0)
    sizes, mix = edit.get('steps'), edit.get('mix')
    mixed = x if mix else None
    for r, video_loop in enumerate(edit['loop_slots'], start=1):
        before = x
        for j in range(CORE):
            x = run(PRE + j, PRE + CORE * (video_loop - 1) + j, x, r)
        if sizes:
            x = before + sizes[r - 1] * (x - before)
        if mix:
            mixed = mixed + mix[r - 1] * (x - before)
        if trace is not None:
            trace['loop'].append(x)
        x = _map(x, edit, step, r)
    if mix:
        x = mixed
    if edit.get('gain') is not None:
        x = pre + edit['gain'] * (x - pre)
    if trace is not None:
        trace['core_out'] = x
    for j in range(CODA):
        x = run(PRE + CORE + j, PRE + CORE * LOOPS + j, x, 0)
    if trace is not None:
        trace['coda_out'] = x
    return x


@contextmanager
def applied(model, edit):
    """Add the edit's weight deltas to the action expert for the duration of the block, then restore exactly."""
    expert = model.action_expert
    params = dict(expert.named_parameters())
    saved = {}
    try:
        for name, delta in (edit or {}).get('weights', {}).items():
            saved[name] = params[name].data.clone()
            params[name].data.add_(delta.to(params[name].device, params[name].dtype))
        yield
    finally:
        for name, value in saved.items():
            params[name].data.copy_(value)


class FixedContext:
    """Everything of one batch of observations that does not depend on the action pass: the video key/value cache,
    the text keys/values and the masks of the fixed model."""

    def __init__(self, model, latents, proprio, context, context_mask):
        self.model = model
        context, context_mask = model._append_proprio_to_context(context, context_mask, proprio)
        self.keys, self.values, self.attention = model.prefill(latents, context, context_mask)
        expert = model.action_expert
        self.mask = context_mask[:, None, :].expand(-1, ACTION_HORIZON, -1)
        self.text_kv = cache_text_kv(expert, expert.text_embedding(context))

    def schedule(self, steps, like):
        return self.model.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=steps, device=like.device, dtype=like.dtype, shift_override=None)

    def velocity(self, z, t, edit, step=0, trace=None):
        expert = self.model.action_expert
        emb = expert.time_embedding(sinusoidal_embedding_1d(expert.freq_dim, t.expand(len(z))))
        tmod = expert.time_projection(emb).unflatten(1, (6, expert.hidden_dim))
        out = edited_core(self.model.mot, expert.action_encoder(z), expert.get_freqs(z.shape[1]), tmod, self.mask,
                          self.keys, self.values, self.attention, edit=edit, text_kv=self.text_kv, step=step,
                          trace=trace)
        return expert.post(out)

    def pre_state(self, noise, steps):
        """Action tokens after the pre blocks at the first denoising step, mean over the 32 tokens: [B, 512]. It does not
        depend on the number of loops or on an edit of the core, so a decider can read it before choosing them."""
        expert = self.model.action_expert
        times, _ = self.schedule(steps, noise)
        emb = expert.time_embedding(sinusoidal_embedding_1d(expert.freq_dim, times[0].expand(len(noise))))
        tmod = expert.time_projection(emb).unflatten(1, (6, expert.hidden_dim))
        x = expert.action_encoder(noise)
        for j in range(PRE):
            x = block_pass(self.model.mot, j, j, x, expert.get_freqs(noise.shape[1]), tmod, self.mask, self.keys,
                           self.values, self.attention, self.text_kv)
        return x.float().mean(1)

    def rollout(self, noise, steps, edit, traces=None, inputs=None, want=()):
        """Euler steps from `noise`. With `inputs` (the states z_j of another rollout) every step starts from the
        given state instead of its own previous output (teacher forcing); `traces` collects one trace per step,
        with the records of the blocks in `want` (see edited_core)."""
        z = noise
        times, deltas = self.schedule(steps, noise)
        with applied(self.model, edit):
            for j, (t, delta) in enumerate(zip(times, deltas)):
                if inputs is not None:
                    z = inputs[j]
                trace = {'want': tuple(want)} if traces is not None else None
                v = self.velocity(z, t, edit, step=j, trace=trace)
                if traces is not None:
                    trace['z'] = z
                    traces.append(trace)
                z = z + v * delta
        return z
