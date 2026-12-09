"""Run engine requests on a server03 card from server01 (or in place when already there). One ssh call per request
file; the engine process loads the model, serves the file and exits, so the card is free between requests."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S1, S3 = '/mnt/disk1/hanqim2', '/mnt/disk1_from_server1/hanqim2'


class EngineError(RuntimeError):
    pass


def run_engine(requests, request_file, gpu, timeout=7200):
    """Write `requests` (a list) to `request_file`, run them, and return the list of their results
    (dicts with ok, seconds and either the request's own fields or `error`)."""
    request_file = Path(request_file)
    here_s1 = str(ROOT).startswith(S1 + '/')
    text = json.dumps(requests)
    done = request_file.with_suffix('.done.json')
    done.unlink(missing_ok=True)
    if here_s1:
        request_file.write_text(text.replace(S1 + '/', S3 + '/'))
        remote = str(request_file).replace(S1 + '/', S3 + '/')
        command = ['ssh', 'uiuc-server03', f'cd {S3}/{ROOT.name} && source env.sh && '
                   f'CUDA_VISIBLE_DEVICES={int(gpu)} $LWM_PY -m lwm.rewrite.engine {remote}']
        env = {k: v for k, v in os.environ.items() if k not in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYTHONPATH')}
    else:
        request_file.write_text(text)
        command = ['bash', '-c', f'cd {ROOT} && source env.sh && CUDA_VISIBLE_DEVICES={int(gpu)} $LWM_PY -m '
                   f'lwm.rewrite.engine {request_file}']
        env = dict(os.environ)
    try:
        p = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise EngineError(f'the forward passes did not finish in {timeout} s') from error
    if not done.exists():
        raise EngineError('the engine wrote no result: ' + (p.stderr or p.stdout)[-800:])
    results = json.loads(done.read_text())['requests']
    if len(results) != len(requests):
        raise EngineError('the engine stopped early: ' + (p.stderr or p.stdout)[-800:])
    return results
