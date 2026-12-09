"""The editor's Python: one CPU process per session that keeps its variables between code runs.

    python -m lwm.rewrite.kernel <WORK>        (the child; started by Kernel)

The child reads one JSON line {"code": ...} per run from its standard input and answers with one JSON line
{"out": text} on the file descriptor it was given; what the code prints goes into `out`, as does the value of a
last expression and the traceback of an error. A run that passes its time limit kills the child; the next run starts
a new one with empty variables (files in WORK stay).

This is not a security boundary: the code could open any file the user can read. The session keeps the reserved
records' arrays out of WORK, and `scripts`-side audits read the logged code; the editors are API models given a
task, not adversaries."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import select
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def child(work):
    os.chdir(work)
    reply = os.fdopen(int(os.environ['LWM_KERNEL_FD']), 'w')
    ns = {'__name__': '__main__'}
    exec('from lwm.rewrite.prelude import *\nimport numpy as np, torch, json, os', ns)
    for line in sys.stdin:
        code = json.loads(line)['code']
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                tree = ast.parse(code, '<code>')
                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, '<code>', 'exec'), ns)
                if last is not None:
                    value = eval(compile(ast.Expression(last.value), '<code>', 'eval'), ns)
                    if value is not None:
                        print(repr(value))
        except BaseException:   # noqa: BLE001 - the editor reads the traceback
            buf.write(traceback.format_exc(limit=6))
        reply.write(json.dumps({'out': buf.getvalue()}) + '\n')
        reply.flush()


class Kernel:
    def __init__(self, work, python=sys.executable, seconds=600, log=None):
        self.work, self.python, self.seconds, self.log = str(Path(work).resolve()), python, seconds, log
        self.process = None

    def start(self):
        r, w = os.pipe()
        env = {k: v for k, v in os.environ.items() if k not in ('LD_PRELOAD',)}
        env.update(CUDA_VISIBLE_DEVICES='', LWM_KERNEL_FD=str(w), PYTHONPATH=str(ROOT), OMP_NUM_THREADS='16',
                   MKL_NUM_THREADS='16')
        err = open(self.log, 'a') if self.log else subprocess.DEVNULL
        self.process = subprocess.Popen([self.python, '-u', '-m', 'lwm.rewrite.kernel', self.work], stdin=subprocess.PIPE,
                                        stdout=err, stderr=err, pass_fds=(w,), env=env, text=True, cwd=self.work)
        os.close(w)
        self.reader = os.fdopen(r, 'r')

    def stop(self):
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.reader.close()
            self.process = None

    def run(self, code):
        """-> (output text, restarted: the variables were lost)."""
        restarted = False
        if self.process is None or self.process.poll() is not None:
            restarted = self.process is not None
            self.start()
        self.process.stdin.write(json.dumps({'code': code}) + '\n')
        self.process.stdin.flush()
        ready, _, _ = select.select([self.reader], [], [], self.seconds)
        if not ready:
            self.stop()
            return f'[the code ran longer than {self.seconds} s and was stopped; the kernel starts again with no variables]', True
        line = self.reader.readline()
        if not line:
            self.stop()
            return '[the kernel died while running the code (out of memory?); it starts again with no variables]', True
        return json.loads(line)['out'], restarted


if __name__ == '__main__':
    child(sys.argv[1])
