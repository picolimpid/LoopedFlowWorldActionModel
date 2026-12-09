"""The editor LLM of a rewrite session: GPT-6.2 Astra through the OpenAI Responses API with a hard spending cap
(the client of Unifiedmodel-Rewrite's src/harness/openai_editor.py, with this project's own ledger), and a scripted
stand-in for dry runs.

The key is read in code from an env file (default: the Unifiedmodel-Rewrite project's .env) and never printed or
logged. Every call adds one line to the ledger (session, tokens, dollars); no call starts if the ledger's total plus
the call's worst case would pass the cap for all sessions or the cap of this session. Cost of a call: uncached input
x input price + cached x cached price + cache writes x cache_write price + output (reasoning included) x output
price. store=False: the API keeps nothing beyond the call; earlier reasoning is not passed back.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRICES = {'input': 8.0, 'cached': 0.4, 'cache_write': 10.0, 'output': 40.0}     # dollars per 1M tokens, 2026-12-04
ENV_FILE = '/mnt/disk1/hanqim2/Unifiedmodel-Rewrite/.env'
MAX_FLAGGED = 3
FENCE_RE = re.compile(r'^[ \t]*```[ \t]*([A-Za-z0-9_+.-]*)[ \t]*\n(.*?)^[ \t]*```[ \t]*$', re.S | re.M)


class BudgetExhausted(RuntimeError):
    pass


class EditorError(RuntimeError):
    pass


def close_fences(text):
    """Inside a fenced block, a line that starts with ``` closes it; what follows the ``` on that line is dropped
    (Astra sometimes writes on the closing line)."""
    out, inside = [], False
    for line in text.split('\n'):
        if line.lstrip().startswith('```'):
            if inside:
                line = line[:line.index('```') + 3]
            inside = not inside
        out.append(line)
    return '\n'.join(out)


def trim_after_last_block(text):
    """The reply up to the end of its last complete fenced block: text after it, sent back as conversation, made the
    API flag later calls in Unifiedmodel-Rewrite's sessions."""
    text = close_fences(text)
    last = None
    for last in FENCE_RE.finditer(text):
        pass
    return text if last is None else text[:last.end()]


def load_env(path):
    env = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        env[k.removeprefix('export ').strip()] = v.strip().strip('"').strip("'")
    return env


def call_cost(usage, prices):
    d = usage.get('input_tokens_details') or {}
    inp, cached, write = int(usage.get('input_tokens') or 0), int(d.get('cached_tokens') or 0), int(d.get('cache_write_tokens') or 0)
    return (max(0, inp - cached - write) * prices['input'] + cached * prices['cached'] + write * prices['cache_write']
            + int(usage.get('output_tokens') or 0) * prices['output']) / 1e6


def ledger_total(path, session=None):
    if not Path(path).exists():
        return 0.0
    total = 0.0
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if session is None or r.get('session') == session:
                total += float(r.get('usd', 0.0))
    return total


class OpenAIEditor:
    def __init__(self, session, private, model='gpt-6.2-astra', effort='max', max_tokens=25000, cap_total=20.0,
                 cap_session=8.0, ledger=ROOT / 'runs/openai_ledger.jsonl', env_file=ENV_FILE, retries=6):
        from openai import OpenAI
        self.session, self.model, self.effort, self.max_tokens = session, model, effort, int(max_tokens)
        self.cap_total, self.cap_session, self.ledger, self.retries = float(cap_total), float(cap_session), Path(ledger), retries
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.raw_log = Path(private) / 'api_raw_replies.jsonl'
        env = load_env(env_file)
        self.client = OpenAI(api_key=env['OPENAI_API_KEY'], base_url=env.get('OPENAI_BASE_URL') or None,
                             timeout=1800.0, max_retries=0)

    def spent(self):
        return ledger_total(self.ledger), ledger_total(self.ledger, self.session)

    def _note(self, **record):
        with open(self.ledger, 'a') as f:
            f.write(json.dumps({'t': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'session': self.session,
                                'model': self.model, **record}) + '\n')

    def reply(self, messages, max_tokens=None):
        mt = int(max_tokens or self.max_tokens)
        chars = sum(len(m['content']) for m in messages)
        worst = (chars / 3 * PRICES['cache_write'] + mt * PRICES['output']) / 1e6
        total, session = self.spent()
        if total + worst > self.cap_total or session + worst > self.cap_session:
            raise BudgetExhausted(f'spent ${total:.2f} in all (cap ${self.cap_total:.0f}) and ${session:.2f} in this '
                                  f'session (cap ${self.cap_session:.0f}); the next call could cost ${worst:.2f}')
        inp = [{'role': m['role'], 'content': m['content']} for m in messages]
        error, flagged = None, 0
        for attempt in range(self.retries):
            t0 = time.time()
            try:
                r = self.client.responses.create(model=self.model, input=inp, reasoning={'effort': self.effort},
                                                 max_output_tokens=mt, store=False, prompt_cache_key=self.session)
            except Exception as e:  # noqa: BLE001 - network, rate limit, 5xx: wait and try again
                error = e
                code = getattr(e, 'status_code', None)
                kind = next((k for k in ('invalid_prompt', 'invalid_response', 'Request blocked') if k in str(e)), None)
                if code == 400 and kind:        # sporadic false positives of the API's filter (seen in Unifiedmodel-
                    # Rewrite and here at turn 20 of astra_k2_a): the same, unchanged call again, MAX_FLAGGED times at most
                    flagged += 1
                    self._note(status=f'flagged {kind}', usd=0.0)
                    if flagged >= MAX_FLAGGED:
                        break
                    time.sleep(30)
                    continue
                if code in (400, 401, 403, 404):
                    break
                time.sleep(min(300, 15 * 2 ** attempt))
                continue
            usage = r.usage.model_dump() if r.usage is not None else {}
            usd = call_cost(usage, PRICES)
            inc = getattr(r, 'incomplete_details', None)
            finish = 'length' if (r.status == 'incomplete' and inc is not None
                                  and getattr(inc, 'reason', '') == 'max_output_tokens') else 'stop'
            self._note(effort=self.effort, status=r.status, usage=usage, usd=round(usd, 6), latency_s=round(time.time() - t0, 1))
            raw = r.output_text or ''
            text = trim_after_last_block(raw)
            with open(self.raw_log, 'a') as f:
                f.write(json.dumps({'t': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'raw': raw}) + '\n')
            return dict(text=text, finish=finish, usd=round(usd, 6), output_tokens=int(usage.get('output_tokens') or 0),
                        prompt_tokens=int(usage.get('input_tokens') or 0), seconds=round(time.time() - t0, 1))
        raise EditorError(f'the editor call failed ({flagged} flagged by the filter): {error!r}'[:600])


class ScriptedEditor:
    """Replies from a JSON list (a free dry run of the whole harness)."""

    def __init__(self, path):
        self.replies = json.loads(Path(path).read_text())
        self.n = 0

    def spent(self):
        return 0.0, 0.0

    def reply(self, messages, max_tokens=None):
        text = self.replies[self.n] if self.n < len(self.replies) else '```json\n{"type": "finish"}\n```'
        self.n += 1
        return dict(text=text, finish='stop', usd=0.0, output_tokens=0, prompt_tokens=0, seconds=0.0)
