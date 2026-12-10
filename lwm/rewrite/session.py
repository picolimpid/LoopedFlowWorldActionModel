#!/usr/bin/env python3
"""A rewrite session: an editor LLM changes the weights of the fixed LoopedWAM's action expert with forward passes
only, so that the model run with k loops acts like its own 4-loop pass (the session protocol of jev-rewrite and
trading-agent-self-write, after Fan et al., arXiv 2611.21885, carried over to an action model).

    $LWM_PY -m lwm.rewrite.session --name astra_k2_a --loops 2                 (server01; GPU work goes to server03)
    $LWM_PY -m lwm.rewrite.session --name astra_k2_a --resume
    $LWM_PY -m lwm.rewrite.session --name dry --script replies.json           (no paid editor)

Each reply of the editor holds one fenced block: Python for a CPU kernel that sees the parameters and the arrays of
earlier requests (lwm.rewrite.kernel, prelude), or one JSON request: score (paired action error of edits on FIT or
SHIFT records), read (hidden states), finish. Forward requests run as one short engine process each on a server03
card (lwm.rewrite.remote): no card is held while the editor thinks. At the end the pass rule (lwm.rewrite.stats) is
applied to the current edit on reserved records, the editor sees the table once and answers SUBMIT or WITHDRAW; with
no valid answer the edit is submitted exactly when it passed.

Files of runs/<name>: WORK/ (all the editor's kernel can see by its rules: original.safetensors, fit.jsonl,
shift.jsonl, pass_*.npz, read_*.npz, edited/, notes.md) and private/ (index with the reserved records, request
files, state.json, log.jsonl, the editor's raw replies, the reserved check, result.json).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from lwm.rewrite import records as rec
from lwm.rewrite import stats, store
from lwm.rewrite.editor import BudgetExhausted, EditorError, OpenAIEditor, ScriptedEditor, close_fences, FENCE_RE
from lwm.rewrite.kernel import Kernel
from lwm.rewrite.remote import EngineError, run_engine
from lwm.rewrite.task_text import RESTART_ACK, task_text

ROOT = Path(__file__).resolve().parents[2]
POOLS = {'lib': 'data/states/fixed_k4_n2_reset7', 'plus': 'data/states/plus_guard_fixed_k4_n2'}
DEFAULTS = dict(loops=2, gpu=5, turns=40, dollars=8.0, hours=10.0, record_forwards=150_000, forward_requests=40,
                code_runs=150, code_seconds=600, read_values=2e8, restart_turns=20, restart_chars=300_000,
                gains=[1.25, 1.5, 1.75, 2.0, 2.5, 3.0], observation_chars=12_000, default_decision='CHECK')
WIDTH = {'a': 2048, 'z': 7, 'chunk': 7, 'target': 7}


class Refused(ValueError):
    """A request the session does not run; the message goes to the editor."""


def last_block(text):
    found = None
    for found in FENCE_RE.finditer(close_fences(text)):
        pass
    return (found.group(1).lower(), found.group(2)) if found else (None, None)


class Session:
    def __init__(self, name, cfg=None, editor=None):
        self.dir = ROOT / 'runs' / name
        self.work, self.private = self.dir / 'WORK', self.dir / 'private'
        self.name, self.editor = name, editor
        self.cfg = cfg
        self.state = None

    # ------------------------------------------------------------------------------------------ files
    def save(self):
        tmp = self.private / 'state.json.tmp'
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.private / 'state.json')

    def log(self, **event):
        with open(self.private / 'log.jsonl', 'a') as f:
            f.write(json.dumps(dict(t=time.strftime('%Y-%m-%dT%H:%M:%S'), **event)) + '\n')

    def engine(self, requests, tag):
        slots = self.cfg.get('slots')
        if slots:       # the session's own alignment: which video loops the k executed loops read
            for req in requests:
                for side in req.get('sides', []) + ([req['side']] if isinstance(req.get('side'), dict) else []):
                    if side.get('loops') == self.cfg['loops'] and 'loop_slots' not in side:
                        side['loop_slots'] = list(slots)
        return run_engine(requests, self.private / f'req_{tag}.json', self.cfg['gpu'])

    def pools(self):
        return {name: str(ROOT / folder) for name, folder in self.cfg['pools'].items()}

    def original(self, name):
        from safetensors import safe_open
        if not hasattr(self, '_original'):
            self._original = safe_open(str(self.work / 'original.safetensors'), 'pt')
            self._names = set(self._original.keys())
        return self._original.get_tensor(name).float() if name in self._names else None

    # ------------------------------------------------------------------------------------------ build
    def build(self):
        cfg = self.cfg
        if self.dir.exists():
            raise SystemExit(f'{self.dir} exists: choose a new name or --resume')
        (self.work / 'edited').mkdir(parents=True)
        self.private.mkdir()
        rows = rec.assign([r for name, folder in cfg['pools'].items() if (ROOT / folder).is_dir()
                           for r in rec.index_pool(name, str(ROOT / folder))])
        cfg['pools'] = {name: folder for name, folder in cfg['pools'].items() if (ROOT / folder).is_dir()}
        (self.private / 'index.json').write_text(json.dumps(rows))
        split = lambda s: [r for r in rows if r['split'] == s]
        cfg['counts'] = dict(fit=len(split('fit')), fit_episodes=len({r['cluster'] for r in split('fit')}),
                             select=len(split('select')), report=len(split('report')), shift=len(split('shift')),
                             guard=len(split('guard')))
        keep = ('id', 'suite', 'task', 'episode', 'query', 'instruction', 'category')
        for s in ('fit', 'shift'):
            with open(self.work / f'{s}.jsonl', 'w') as f:
                for r in split(s):
                    f.write(json.dumps({k: r[k] for k in keep if k in r}) + '\n')
        shared = ROOT / 'runs/original.safetensors'
        k = cfg['loops']
        if k == 1 and max(cfg['gains']) < 4:        # one loop wants a larger gain than the grid for 2 and 3 loops
            cfg['gains'] = cfg['gains'] + [3.5, 4.0]
        gains = cfg['gains']
        sides = [dict(name='original', loops=k), dict(name=f'original@{k + 1}', loops=k + 1)] + \
                [dict(name=f'g{g}', loops=k, gain=g) for g in gains]
        fit_ids = [r['id'] for r in split('fit')]
        gap_ids = [r['id'] for r in rec.sample_episodes(split('fit'), 400, 0)]
        requests = [] if shared.exists() else [dict(type='export', out=str(shared))]
        requests.append(dict(type='score', pools=self.pools(), records=fit_ids, sides=sides, seeds=[42],
                             out=str(self.private / 'census_fit.npz')))
        requests.append(dict(type='score', pools=self.pools(), records=gap_ids, sides=sides[:1], seeds=[42, 43],
                             out=str(self.private / 'census_gap.npz')))
        if cfg['counts']['shift']:
            requests.append(dict(type='score', pools=self.pools(), records=[r['id'] for r in split('shift')],
                                 sides=sides, seeds=[42], out=str(self.private / 'census_shift.npz')))
        # the census depends only on the loops, the gain grid and the records: sessions with the same ones share it
        cache = ROOT / 'runs/census' / (f"k{k}_fit{cfg['counts']['fit']}_shift{cfg['counts']['shift']}"
                                        + ('_s' + ''.join(map(str, cfg['slots'])) if cfg.get('slots') else ''))
        if not (cache / 'census_fit.npz').exists():
            for result in self.engine(requests, 'census'):
                if not result['ok']:
                    raise SystemExit('census failed: ' + result['error'])
            cache.mkdir(parents=True, exist_ok=True)
            for path in self.private.glob('census_*.npz'):
                shutil.copyfile(path, cache / path.name)
        else:
            if not shared.exists():
                raise SystemExit(f'{shared} is missing while {cache} exists: delete the cache directory')
            for path in cache.glob('census_*.npz'):
                shutil.copyfile(path, self.private / path.name)
        os.symlink(os.path.relpath(shared, self.work), self.work / 'original.safetensors')
        fit = dict(np.load(self.private / 'census_fit.npz'))
        gain = min(gains, key=lambda g: float(fit[f'mae_g{g}'].mean()))
        cfg['gain'] = gain
        text = []
        for part, title in (('fit', 'FIT'), ('shift', 'SHIFT')):
            path = self.private / f'census_{part}.npz'
            if not path.exists():
                continue
            rows_ = dict(np.load(path))
            out = {n: rows_[n] for n in ('ids', 'cluster', 'seeds')}
            for side, source in (('original', 'original'), ('gain', f'g{gain}'), (f'original@{k + 1}', f'original@{k + 1}')):
                out['mae_' + side], out['grip_' + side] = rows_['mae_' + source], rows_['grip_' + source]
            np.savez(self.work / ('pass_census.npz' if part == 'fit' else 'pass_census_shift.npz'), **out)
            tab = stats.table(out, ['original', 'gain', f'original@{k + 1}'], base='original', ref='gain',
                              group=self.grouper(part))
            text.append(stats.render(tab, 'original', 'gain', title=f'{title} ({len(out["ids"])} records)'))
        census = dict(gain=gain, noise_gap=float(np.load(self.private / 'census_gap.npz')['noise_gap'].mean()),
                      text='\n\n'.join(text) + ('\n(the SHIFT census is load_pass("census_shift"))' if len(text) > 1 else ''))
        cfg['budgets'] = {b: cfg[b] for b in ('turns', 'forward_requests', 'record_forwards', 'code_runs', 'code_seconds', 'read_values')}
        task = task_text(cfg, census)
        (self.private / 'task_text.txt').write_text(task)
        (self.work / 'notes.md').write_text('')
        self.state = dict(cfg=cfg, census=census, task=task, messages=[dict(role='user', content=task + '\nBegin.')],
                          turn=0, since_restart=0, forwards=0, requests=0, code_runs=0, passes=0, reads=0,
                          request_log=[], started=time.time(), phase='work', pending=None)
        self.save()
        self.log(event='start', cfg=cfg, census=dict(gain=gain, noise_gap=census['noise_gap']))

    def grouper(self, part):
        if part == 'fit':
            return stats.suite_of
        if not hasattr(self, '_category'):
            self._category = {r['id']: r['category'] for r in json.loads((self.private / 'index.json').read_text())
                              if 'category' in r}
        return lambda i: self._category[i][:15]

    # ------------------------------------------------------------------------------------------ requests
    def allowed(self):
        if not hasattr(self, '_allowed'):
            rows = json.loads((self.private / 'index.json').read_text())
            self._allowed = {s: [r for r in rows if r['split'] == s] for s in ('fit', 'shift', 'select', 'report', 'guard')}
        return self._allowed

    def resolve(self, spec):
        """-> (record ids, 'fit' or 'shift')."""
        rows = self.allowed()
        open_ = {r['id']: 'fit' for r in rows['fit']} | {r['id']: 'shift' for r in rows['shift']}
        if spec in ('fit', 'shift'):
            ids = [r['id'] for r in rows[spec]]
        elif isinstance(spec, list):
            ids = spec
        elif isinstance(spec, dict) and 'tasks' in spec:
            tasks = set(spec['tasks'])
            ids = [r['id'] for s in ('fit', 'shift') for r in rows[s] if r['file'] in tasks or r['id'].split('/')[0] in tasks]
        elif isinstance(spec, dict) and 'sample' in spec:
            source = spec.get('from', 'fit')
            if source not in ('fit', 'shift'):
                raise Refused('"from" is "fit" or "shift"')
            ids = [r['id'] for r in rec.sample_episodes(rows[source], int(spec['sample']), int(spec.get('seed', 0)))]
        else:
            raise Refused('"records" is "fit", "shift", a list of record ids, {"tasks": [...]} or {"sample": n, "seed": s}')
        unknown = [i for i in ids if i not in open_]
        if unknown:
            raise Refused(f'{len(unknown)} record id(s) are not FIT or SHIFT records, e.g. {unknown[:3]}')
        kinds = {open_[i] for i in ids}
        if len(kinds) != 1:
            raise Refused('no records' if not ids else 'one request is all FIT or all SHIFT')
        return list(dict.fromkeys(ids)), kinds.pop()

    def side(self, spec, tag):
        """An engine side for "original", "edit", a variant label, or {"side": ..., "loops": k}."""
        k = self.cfg['loops']
        if isinstance(spec, dict):
            spec, k = spec.get('side'), int(spec.get('loops', k))
        if not isinstance(spec, str) or not 1 <= k <= 4:
            raise Refused('a side is "original", "edit", a variant label, or {"side": ..., "loops": 1..4}')
        name = spec if k == self.cfg['loops'] else f'{spec}@{k}'
        if spec == 'original':
            return dict(name=name, loops=k)
        if spec == 'gain':
            return dict(name=name, loops=k, gain=self.cfg['gain'])
        source = self.work / 'edited' / ('current.safetensors' if spec == 'edit' else f'{spec}.safetensors')
        if not source.exists():
            raise Refused('there is no current edit' if spec == 'edit' else f'no variant {spec!r}')
        from safetensors.torch import load_file
        try:
            _, info = store.check_all(load_file(str(source)), self.original)
        except store.EditRefused as error:
            raise Refused(f'side {spec}: {error}') from error
        snap = self.private / f'snap_{tag}_{spec}.safetensors'
        shutil.copyfile(source, snap)
        return dict(name=name, loops=k, file=str(snap), tensors={n: round(s['rel_change'], 5) for n, s in info.items()})

    def score(self, req):
        st, k = self.state, self.cfg['loops']
        ids, part = self.resolve(req.get('records', 'fit'))
        seeds = [int(s) for s in req.get('seeds', [42])][:2]
        tag = f"p{st['passes'] + 1}"
        asked = [self.side(s, tag) for s in req.get('sides', ['edit'])][:6]
        cost = len(ids) * len(asked) * len(seeds)
        if st['forwards'] + cost > self.cfg['record_forwards']:
            raise Refused(f"this costs {cost:,} record-forwards; {self.cfg['record_forwards'] - st['forwards']:,} are left")
        sides = [dict(name='original', loops=k), dict(name='gain', loops=k, gain=self.cfg['gain'])]
        sides += [s for s in asked if s['name'] not in ('original', 'gain')]
        names = list(dict.fromkeys(s['name'] for s in sides))
        st['passes'] += 1
        out = self.work / f"pass_{st['passes']}.npz"
        result = self.engine([dict(type='score', pools=self.pools(), records=ids, seeds=seeds,
                                   chunks=bool(req.get('chunks')), out=str(out),
                                   sides=[{a: b for a, b in s.items() if a != 'tensors'} for s in sides])], tag)[0]
        st['requests'] += 1
        if not result['ok']:
            return f"The request failed: {result['error']}"
        st['forwards'] += cost
        rows = dict(np.load(out))
        tab = stats.table(rows, names, base='original', ref='gain', group=self.grouper(part))
        text = stats.render(tab, 'original', 'gain',
                            title=f"score {st['passes']}: {len(ids)} {part.upper()} records, noise seed {seeds[0]}; rows in pass_{st['passes']}.npz")
        if len(seeds) > 1:
            other = stats.table(rows, names, base='original', ref='gain', seed=1, group=lambda i: 'all')['all']
            text += f'\nnoise seed {seeds[1]}, pooled: ' + '; '.join(
                f"{n} mae {r['mae']:.4f}" + (f" d.mae {stats.pm(r['d_mae'], r['d_mae_se'])}" if 'd_mae' in r else '')
                for n, r in other.items())
        for s in asked:
            if s.get('tensors'):
                text += f"\n{s['name']}: {len(s['tensors'])} tensor(s), relative change " + ', '.join(
                    f'{n} {v:g}' for n, v in list(s['tensors'].items())[:8]) + (' ...' if len(s['tensors']) > 8 else '')
        st['request_log'].append(f"score {st['passes']} ({part}, n={len(ids)}): " + '; '.join(
            f"{n} mae {r['mae']:.4f}" + (f" d {stats.pm(r['d_mae'], r['d_mae_se'])}" if 'd_mae' in r else '')
            for n, r in tab['all'].items()))
        return text

    def read(self, req):
        st = self.state
        ids, _ = self.resolve(req.get('records', 'fit'))
        what = req.get('what')
        if not isinstance(what, list) or not what:
            raise Refused('"what" is a list such as ["core_out", "a.8"]')
        tag = f"r{st['reads'] + 1}"
        side = self.side(dict(side=req.get('side', 'original'), loops=req.get('loops', self.cfg['loops'])), tag)
        loops, tokens = side['loops'], req.get('tokens', 'mean')
        values = 0
        for w in what:
            width = WIDTH.get(w.split('.')[0], 512)
            per = 1 if w in ('chunk', 'target') else 2 * (loops if (w == 'loop' or ('.' in w and 3 <= int(w.split('.')[1]) <= 8)) else 1)
            values += len(ids) * width * per * (32 if tokens == 'all' or width == 7 else 1)
        if values > self.cfg['read_values']:
            raise Refused(f"this read holds {values:.2e} values; at most {self.cfg['read_values']:.0e} per request "
                          f'(fewer records, fewer items, or "tokens": "mean")')
        if st['forwards'] + len(ids) > self.cfg['record_forwards']:
            raise Refused(f"this costs {len(ids):,} record-forwards; {self.cfg['record_forwards'] - st['forwards']:,} are left")
        for k in req.get('drop', []):
            (self.work / f'read_{k}.npz').unlink(missing_ok=True)
        st['reads'] += 1
        out = self.work / f"read_{st['reads']}.npz"
        result = self.engine([dict(type='read', pools=self.pools(), records=ids, what=what, tokens=tokens,
                                   teacher=bool(req.get('teacher')), seed=int(req.get('seed', 42)), out=str(out),
                                   side={a: b for a, b in side.items() if a != 'tensors'})], tag)[0]
        st['requests'] += 1
        if not result['ok']:
            return f"The request failed: {result['error']}"
        st['forwards'] += len(ids)
        st['request_log'].append(f"read {st['reads']} ({side['name']}, {loops} loops, n={len(ids)}, {tokens}): {', '.join(what)}")
        arrays = ', '.join(f'{n} {s}' for n, s in result['arrays'].items())
        return f"read {st['reads']}: {len(ids)} records of side {side['name']} with {loops} loops; load_read({st['reads']}) has ids and: {arrays}"

    # ------------------------------------------------------------------------------------------ the end
    def check(self):
        """The pass rule on the reserved records -> (summary text, verdict or None when there is no edit)."""
        k, rows = self.cfg['loops'], self.allowed()
        if not (self.work / 'edited/current.safetensors').exists():
            return 'There is no current edit, so there is nothing to check or submit.', None
        try:
            edit = self.side('edit', 'check')
        except Refused as error:
            return f'The current edit cannot be run: {error}', None
        sides = [dict(name='original', loops=k), dict(name='gain', loops=k, gain=self.cfg['gain']),
                 {a: b for a, b in edit.items() if a != 'tensors'}]
        requests = [dict(type='score', pools=self.pools(), records=[r['id'] for r in rows['select']], sides=sides,
                         seeds=[42, 43], out=str(self.private / 'check_select.npz'))]
        if rows['guard']:
            requests.append(dict(type='score', pools=self.pools(), records=[r['id'] for r in rows['guard']],
                                 sides=sides, seeds=[42], out=str(self.private / 'check_guard.npz')))
        results = self.engine(requests, 'check')
        names = ['original', 'gain', 'edit']
        if not results[0]['ok']:
            verdict = dict(passed=False, error=results[0]['error'])
            return f"The check failed to run: {results[0]['error']}", verdict
        select = dict(np.load(self.private / 'check_select.npz'))
        tab = stats.table(select, names, base='original', ref='gain')
        text = [stats.render(tab, 'original', 'gain', title=f"RESERVED CHECK: {len(select['ids'])} reserved records, noise seed 42")]
        other = stats.table(select, names, base='original', ref='gain', seed=1, group=lambda i: 'all')['all']['edit']
        text.append(f"noise seed 43, pooled: edit mae {other['mae']:.4f}, d.mae {stats.pm(other['d_mae'], other['d_mae_se'])}")
        guard = None
        if len(results) > 1:
            if results[1]['ok']:
                g = dict(np.load(self.private / 'check_guard.npz'))
                gtab = stats.table(g, names, base='original', ref='gain', group=self.grouper('shift'))
                text.append(stats.render(gtab, 'original', 'gain', title=f"GUARD: {len(g['ids'])} reserved perturbed records"))
                guard = gtab['all']['edit']
            else:
                guard = dict(d_mae=float('nan'), d_mae_se=float('nan'))
                text.append(f"GUARD failed to run: {results[1]['error']}")
        verdict = stats.verdict(tab['all']['edit'], guard)
        verdict['seed43'] = dict(d_mae=other['d_mae'], d_mae_se=other['d_mae_se'])
        verdict['tensors'] = edit.get('tensors')
        marks = ', '.join(f"({t}) {'pass' if verdict[t] else 'FAIL'}" for t in 'abcd' if verdict[t] is not None)
        text.append(f"Pass rule: {marks}. The edit {'PASSES' if verdict['passed'] else 'does NOT pass'}.")
        return '\n\n'.join(text), verdict

    def finish(self, decision, verdict, why):
        result = dict(name=self.name, loops=self.cfg['loops'], decision=decision, why=why, verdict=verdict,
                      turns=self.state['turn'], forwards=self.state['forwards'], requests=self.state['requests'],
                      code_runs=self.state['code_runs'], usd=self.editor.spent()[1],
                      hours=round((time.time() - self.state['started']) / 3600, 2), gain=self.cfg['gain'])
        if decision == 'SUBMIT':
            import torch
            from safetensors.torch import load_file
            shutil.copyfile(self.work / 'edited/current.safetensors', self.dir / 'submitted.safetensors')
            k = self.cfg['loops']
            weights = {n: t.float() - self.original(n) for n, t in load_file(str(self.dir / 'submitted.safetensors')).items()}
            torch.save(dict(name=self.name, loops=k, loop_slots=list(self.cfg.get('slots') or range(4 - k + 1, 5)), maps={}, gain=None,
                            weights=weights), self.dir / 'submitted.pt')
        (self.private / 'result.json').write_text(json.dumps(result, indent=1))
        self.state['phase'] = 'done'
        self.save()
        self.log(event='end', **result)
        return result

    # ------------------------------------------------------------------------------------------ the loop
    def counters(self):
        st, c = self.state, self.cfg
        return (f"[reply {st['turn']} of {c['turns']}; forward requests {st['requests']} of {c['forward_requests']}; "
                f"record-forwards {st['forwards']:,} of {c['record_forwards']:,}; code runs {st['code_runs']} of {c['code_runs']}]")

    def restart(self, observation):
        st = self.state
        notes = (self.work / 'notes.md').read_text()[-12000:]
        from safetensors.torch import load_file
        current = self.work / 'edited/current.safetensors'
        edit = ', '.join(sorted(load_file(str(current)))) if current.exists() else 'none'
        tail = ('The conversation was restarted. Your kernel variables are kept unless a message says otherwise.\n\n'
                f'END OF notes.md:\n{notes or "(empty)"}\n\nCURRENT EDIT replaces: {edit}\n'
                f"VARIANTS: {sorted(p.stem for p in (self.work / 'edited').glob('*.safetensors') if p.stem != 'current')}\n\n"
                'REQUEST LOG:\n' + '\n'.join(st['request_log'][-40:]) + f'\n\nLAST OBSERVATION:\n{observation}')
        st['messages'] = [dict(role='user', content=st['task'] + '\nBegin.'), dict(role='assistant', content=RESTART_ACK),
                          dict(role='user', content=tail)]
        st['since_restart'] = 0
        self.log(event='restart', turn=st['turn'])

    def execute(self, kind, body):
        """-> (observation, finished)."""
        st, c = self.state, self.cfg
        if kind == 'python':
            if st['code_runs'] >= c['code_runs']:
                return 'No code runs are left.', False
            st['code_runs'] += 1
            out, lost = self.kernel.run(body)
            limit = c['observation_chars']
            if len(out) > limit:
                out = out[:limit // 2] + f'\n[... {len(out) - limit} characters left out ...]\n' + out[-limit // 2:]
            return ('[the kernel was restarted before this run: earlier variables are gone]\n' if lost and st['code_runs'] > 1 else '') + (out or '(no output)'), False
        if kind == 'json':
            try:
                req = json.loads(body)
                if not isinstance(req, dict) or req.get('type') not in ('score', 'read', 'finish'):
                    raise Refused('a request is a JSON object with "type": "score", "read" or "finish"')
                if req['type'] == 'finish':
                    return '', True
                if st['requests'] >= c['forward_requests']:
                    raise Refused('no forward requests are left')
                return (self.score(req) if req['type'] == 'score' else self.read(req)), False
            except json.JSONDecodeError as error:
                return f'The JSON block does not parse: {error}', False
            except Refused as error:
                return f'Refused: {error}', False
            except EngineError as error:
                return f'The forward passes failed ({error}). The request was not counted.', False
        return ('No fenced block found. Reply with a few sentences and then exactly one block, ```python or ```json, '
                'closed by ``` on a line of its own.'), False

    def run(self):
        st, c = self.state, self.cfg
        self.kernel = Kernel(self.work, python=sys.executable, seconds=c['code_seconds'], log=str(self.private / 'kernel.log'))
        why = 'finish'
        try:
            while st['phase'] == 'work':
                if st['turn'] >= c['turns']:
                    why = 'turns'
                    break
                if time.time() - st['started'] > c['hours'] * 3600:
                    why = 'hours'
                    break
                try:
                    reply = self.editor.reply(st['messages'])
                except BudgetExhausted as error:
                    why = f'dollars ({error})'
                    break
                st['turn'] += 1
                st['since_restart'] += 1
                kind, body = last_block(reply['text'])
                observation, finished = self.execute(kind, body)
                self.log(event='turn', turn=st['turn'], reply=reply, kind=kind, observation=observation[:20000])
                if finished:
                    break
                spent = self.editor.spent()[1]
                near = f" The editor's cost limit is near: about ${c['dollars'] - spent:.2f} left." if spent > 0.8 * c['dollars'] else ''
                observation = f'{observation}\n\n{self.counters()}{near}'
                st['messages'] += [dict(role='assistant', content=reply['text']), dict(role='user', content=observation)]
                if st['since_restart'] >= c['restart_turns'] or sum(len(m['content']) for m in st['messages']) > c['restart_chars']:
                    self.restart(observation)
                self.save()
            st['phase'] = 'check'
            self.save()
            summary, verdict = self.check()
            (self.private / 'check.txt').write_text(summary)
            self.log(event='check', summary=summary, verdict=verdict)
            if verdict is None:
                return self.finish('NONE', None, why)
            decision = None
            ask = (f'The work has ended ({why}). ' + summary + '\n\nReply with one line: SUBMIT or WITHDRAW.')
            try:
                reply = self.editor.reply(st['messages'] + [dict(role='user', content=ask)], max_tokens=4000)
                found = re.findall(r'\b(SUBMIT|WITHDRAW)\b', reply['text'])
                decision = found[-1] if found else None
                self.log(event='decision', reply=reply)
            except (BudgetExhausted, EditorError) as error:
                self.log(event='decision', error=str(error))
            if decision is None:
                d = c['default_decision']
                decision = d if d in ('SUBMIT', 'WITHDRAW') else ('SUBMIT' if verdict.get('passed') else 'WITHDRAW')
                why += '; default decision'
            return self.finish(decision, verdict, why)
        finally:
            self.kernel.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--script', help='JSON list of replies in place of the paid editor')
    p.add_argument('--model', default='gpt-6.2-astra')
    p.add_argument('--effort', default='max')
    p.add_argument('--cap-total', type=float, default=20.0, help='dollars for all sessions of this project')
    p.add_argument('--plus', default=POOLS['plus'], help='directory of LIBERO-Plus observations ("" for none)')
    p.add_argument('--slots', default='', help='the video loops the executed loops read, e.g. 2,3 (default: the last k)')
    for key, value in DEFAULTS.items():
        if isinstance(value, (int, float)):
            p.add_argument('--' + key.replace('_', '-'), type=type(value), default=value)
    a = p.parse_args()
    session = Session(a.name)
    if a.resume:
        session.state = json.loads((session.private / 'state.json').read_text())
        session.cfg = session.state['cfg']
        if session.state['phase'] == 'done':
            print((session.private / 'result.json').read_text())
            return
        if session.state['phase'] == 'work' and session.state['messages'][-1]['role'] == 'user':
            session.state['messages'][-1]['content'] += ('\n[The session process was restarted: the kernel starts '
                                                         'again with no variables; the files are as you left them.]')
        if session.state['phase'] == 'check':
            session.state['phase'] = 'work'
            session.state['turn'] = max(session.state['turn'], session.cfg['turns'])    # go straight to the check
    else:
        session.cfg = dict(DEFAULTS, pools=dict(lib=POOLS['lib'], **({'plus': a.plus} if a.plus else {})),
                           **{k: getattr(a, k) for k, v in DEFAULTS.items() if isinstance(v, (int, float))})
        if a.slots:
            session.cfg['slots'] = [int(x) for x in a.slots.split(',')]
            assert len(session.cfg['slots']) == session.cfg['loops'], '--slots must name one video loop per executed loop'
    cfg = session.cfg
    session.editor = ScriptedEditor(a.script) if a.script else OpenAIEditor(
        a.name, session.private, model=a.model, effort=a.effort, cap_total=a.cap_total, cap_session=cfg['dollars'])
    if not a.resume:
        session.build()
    print(json.dumps(session.run(), indent=1))


if __name__ == '__main__':
    main()
