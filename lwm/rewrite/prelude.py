"""Names the editor's kernel starts with (the kernel's working directory is the session's WORK directory)."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from lwm.rewrite import store

torch.set_num_threads(int(os.environ.get('LWM_KERNEL_THREADS', '16')))
_ORIGINAL = safe_open('original.safetensors', 'pt')
NAMES = sorted(_ORIGINAL.keys())
SHAPES = {n: tuple(_ORIGINAL.get_slice(n).get_shape()) for n in NAMES}
_CURRENT = 'edited/current.safetensors'


def _records(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


fit = _records('fit.jsonl')
shift = _records('shift.jsonl')


def load_original(name):
    """The checkpoint's tensor (float32)."""
    return _ORIGINAL.get_tensor(name).float()


def edited():
    """{name: tensor} of the current edit (empty when there is none)."""
    return load_file(_CURRENT) if os.path.exists(_CURRENT) else {}


def load(name):
    """The tensor as it stands: the current edit's if it replaces it, else the checkpoint's."""
    current = edited()
    return current[name] if name in current else load_original(name)


def _original_or_none(name):
    return load_original(name) if name in SHAPES else None


def save_edit(tensors):
    """Put replacement tensors {name: tensor} into the current edit (tensors saved earlier stay)."""
    checked, stats = store.check_all(tensors, _original_or_none)
    current = edited()
    current.update(checked)
    os.makedirs('edited', exist_ok=True)
    save_file(current, _CURRENT + '.tmp')
    os.replace(_CURRENT + '.tmp', _CURRENT)
    for name, s in stats.items():
        print(f"saved {name}: relative change {s['rel_change']:.4g}, largest change {s['max_abs_change']:.4g}")
    print(f'the current edit replaces {len(current)} tensor(s)')


def drop_edit(names=None):
    """Take tensors out of the current edit (all of them without names)."""
    current = edited()
    for name in (list(current) if names is None else names):
        current.pop(name, None)
    if current:
        save_file(current, _CURRENT + '.tmp')
        os.replace(_CURRENT + '.tmp', _CURRENT)
    elif os.path.exists(_CURRENT):
        os.remove(_CURRENT)
    print(f'the current edit replaces {len(current)} tensor(s)')


def variants():
    return sorted(f[:-12] for f in os.listdir('edited') if f.endswith('.safetensors') and f != 'current.safetensors') \
        if os.path.isdir('edited') else []


def save_variant(label):
    """Keep a copy of the current edit under a label (letters, digits, _), to score it beside others."""
    if not label.replace('_', '').isalnum() or label in ('current', 'original', 'edit', 'gain'):
        raise ValueError('a label is letters, digits and _, and not one of current, original, edit, gain')
    if not os.path.exists(_CURRENT):
        raise ValueError('there is no current edit')
    if label not in variants() and len(variants()) >= store.MAX_VARIANTS:
        raise ValueError(f'{store.MAX_VARIANTS} variants are kept at most; drop one first')
    shutil.copyfile(_CURRENT, f'edited/{label}.safetensors')
    print('variants:', variants())


def drop_variant(label):
    os.remove(f'edited/{label}.safetensors')
    print('variants:', variants())


def use_variant(label):
    """Make a kept variant the current edit."""
    shutil.copyfile(f'edited/{label}.safetensors', _CURRENT)
    print(f'the current edit is variant {label}: {len(edited())} tensor(s)')


def load_pass(k):
    """Arrays of score request k (ids, cluster, seeds, mae_<side>, grip_<side>, ...); k may be 'census'."""
    with np.load(f'pass_{k}.npz') as d:
        return {n: d[n] for n in d.files}


def load_read(k):
    """Arrays of read request k (float16; convert before linear algebra)."""
    with np.load(f'read_{k}.npz') as d:
        return {n: d[n] for n in d.files}


def unit(v):
    v = torch.as_tensor(v, dtype=torch.float32)
    return v / v.norm()


def mean_diff(a, b):
    """Unit vector from the mean of the rows of b to the mean of the rows of a."""
    a, b = torch.as_tensor(np.asarray(a), dtype=torch.float32), torch.as_tensor(np.asarray(b), dtype=torch.float32)
    return unit(a.reshape(-1, a.shape[-1]).mean(0) - b.reshape(-1, b.shape[-1]).mean(0))


def remove_direction(W, u, alpha=1.0):
    """W - alpha * u u^T W for a weight W [out, in] and a direction u in its output space (alpha < 0 strengthens)."""
    u = unit(u)
    return W - alpha * torch.outer(u, u @ W)


def ridge(X, Y, lam=1e-2):
    """B [d_in, d_out] minimizing |X B - Y|^2 + lam * mean(diag(X^T X)) * |B|^2 (float64 inside)."""
    X, Y = torch.as_tensor(np.asarray(X), dtype=torch.float64), torch.as_tensor(np.asarray(Y), dtype=torch.float64)
    X, Y = X.reshape(-1, X.shape[-1]), Y.reshape(-1, Y.shape[-1])
    G = X.T @ X
    G = G + lam * G.diagonal().mean() * torch.eye(len(G), dtype=torch.float64)
    return torch.linalg.solve(G, X.T @ Y).float()
