#!/usr/bin/env python3
"""FlowWAM's inference server with two additions, without changing its files (ext/FlowWAM is imported as it is).

    python lwm/flowwam_server.py <the arguments of ext/FlowWAM/inference/flow_action_server.py>

1. Every query's wall-clock time is logged ("query <seconds> s") and a running median every 20 queries.
2. LWM_VIDEO_STOP=<m>: the video schedule of --video_inference_steps steps is stopped after its first m steps, and
   the action expert is told the noise level the latents then have (the scheduler timestep of step m, which is how
   training labels noisy visual features: flow_action_train.py, "cond_timestep"). m = 0 skips video denoising: the
   features come from one pass over the current frame and noise. Without it the schedule runs to the end and the
   level is 0 (FlowWAM's default).
3. LWM_KEEP_ON_GPU=1: every model stays on the card. FlowWAM's server moves the text encoder, the VAE and the video
   model between CPU and GPU inside every query (diffsynth's VRAM management), which costs about 3 s per query; the
   outputs are the same either way.
"""
import os
import statistics
import sys
import time
from pathlib import Path

INFERENCE = Path(__file__).resolve().parents[1] / 'ext' / 'FlowWAM' / 'inference'
sys.path.insert(0, str(INFERENCE))
import torch                       # noqa: E402
import flow_action_server as fas   # noqa: E402

STOP = os.environ.get('LWM_VIDEO_STOP')
STOP = int(STOP) if STOP not in (None, '') else None
KEEP = os.environ.get('LWM_KEEP_ON_GPU', '') not in ('', '0')
_original = fas.rollout_and_predict_actions
_tqdm = fas.tqdm
_seconds = []


def _progress(iterable, desc=None, **kw):
    if STOP is not None and desc == 'Video DiT Denoising':
        iterable = iterable[:STOP]
    return _tqdm(iterable, desc=desc, **kw)


def rollout(**kw):
    pipe = kw['pipe']
    if KEEP and not getattr(pipe, '_lwm_kept', False):
        pipe.load_models_to_device([name for name, _ in pipe.named_children()])
        pipe.load_models_to_device = lambda *a, **k: None
        pipe._lwm_kept = True
    if STOP is not None:
        pipe.scheduler.set_timesteps(kw.get('video_inference_steps', 25), shift=kw.get('sigma_shift', 5.0))
        timesteps = pipe.scheduler.timesteps
        kw['action_cond_sigma'] = float(timesteps[STOP]) if STOP < len(timesteps) else 0.0
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = _original(**kw)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _seconds.append(time.perf_counter() - start)
    fas.log.info(f'query {_seconds[-1]:.3f} s' + (f" (cond timestep {kw['action_cond_sigma']:.1f})" if STOP is not None else ''))
    if len(_seconds) % 20 == 0:
        fas.log.info(f'query median over {len(_seconds)}: {statistics.median(_seconds):.3f} s')
    return out


fas.tqdm = _progress
fas.rollout_and_predict_actions = rollout

if __name__ == '__main__':
    fas.log.info(f'lwm.flowwam_server: LWM_VIDEO_STOP={STOP} LWM_KEEP_ON_GPU={KEEP}')
    fas.main()
