"""What an edit is and the checks it must pass (CPU only; used by the editor's kernel and by the session).

An edit is a set of replacement tensors for parameters of the fixed LoopedWAM's action expert, stored as float32 in
one .safetensors file. It is active in every application of the parameter (the six core blocks are tied over the
loops). Not editable: the tensors on the text path, whose keys and values this harness computes once per observation
outside the edited pass. Refused: another shape, non-finite values, no change, and a pure rescale of a matrix (the
cheapest change, which the gain reference of the pass rule already stands for)."""
from __future__ import annotations

import re

import torch

PROTECTED = re.compile(r'^(text_embedding\.|blocks\.\d+\.cross_attn\.(k|v|norm_k)\.)')
SCALAR_RESIDUAL = 1e-3
MAX_VARIANTS = 4


class EditRefused(ValueError):
    pass


def check(name, tensor, original):
    """-> (float32 tensor, stats). `original`: the checkpoint's tensor."""
    if PROTECTED.match(name):
        raise EditRefused(f'{name} is on the text path, which is not editable here')
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor)
    tensor = tensor.detach().to(torch.float32).cpu().contiguous()
    if tuple(tensor.shape) != tuple(original.shape):
        raise EditRefused(f'{name}: shape {tuple(tensor.shape)}, the parameter has {tuple(original.shape)}')
    if not torch.isfinite(tensor).all():
        raise EditRefused(f'{name}: non-finite values')
    delta = tensor - original
    norm = float(original.norm())
    change = float(delta.norm())
    if change <= 1e-7 * max(norm, 1e-12):
        raise EditRefused(f'{name}: unchanged')
    if original.dim() >= 2 and norm > 0:
        c = float((tensor * original).sum() / (original * original).sum())
        if float((tensor - c * original).norm()) < SCALAR_RESIDUAL * norm:
            raise EditRefused(f'{name}: a rescale of the original (factor {c:.4f}); whole-tensor rescales are refused')
    return tensor, dict(rel_change=change / max(norm, 1e-12), max_abs_change=float(delta.abs().max()),
                        changed_frac=float((delta != 0).float().mean()))


def check_all(tensors, originals):
    """tensors: {name: tensor}; originals: callable name -> tensor, or None for an unknown name."""
    out, stats = {}, {}
    for name, tensor in tensors.items():
        original = originals(name)
        if original is None:
            raise EditRefused(f'{name} is not a parameter of the action expert')
        out[name], stats[name] = check(name, tensor, original)
    return out, stats
