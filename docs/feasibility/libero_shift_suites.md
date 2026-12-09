# LIBERO-Plus, LIBERO-Dynamic, LIBERO-Pro2.0 for a stock-LIBERO looped WAM

Checked 2026-12-09 against READMEs, GitHub and HF APIs, a sparse clone of LIBERO-Dynamic `scripts/` (fd45961, deleted) and the paper setup sections. Nothing installed or downloaded.

Keys: **LP** https://github.com/sylvestf/LIBERO-plus/blob/main/ · **LD** https://github.com/renshaojie233/LIBERO-Dynamic/blob/fd45961/ · **P2** https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0/blob/main/ · **P2E** https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Eval/blob/main/ · **API** https://api.github.com/repos/ · **HF** https://huggingface.co/api/

| Suite | Fact | Value | Source |
|---|---|---|---|
| Plus | Licence | None in the repo (API null); the HF assets card says MIT | API`sylvestf/LIBERO-plus`; HF`datasets/Sylvest/LIBERO-plus` |
| Plus | Download | `assets.zip` 6.40 GB | HF`datasets/Sylvest/LIBERO-plus?blobs=true` |
| Plus | Install | **Replaces** `libero` with the same API; apt `libmagickwand-dev`, plus `wand` | LP`README.md`, LP`extra_requirements.txt` |
| Plus | Episodes | 10,030 tasks x 1 trial; no smaller official split, but every task is tagged with a category (7) and a difficulty (1-5) | LP`libero/libero/benchmark/task_classification.json` |
| Plus | Zero-shot | Yes (stock checkpoints, e.g. `pi0_libero`) | LP`README.md`; https://arxiv.org/abs/2510.13626 |
| Dynamic | Licence | MIT | API`renshaojie233/LIBERO-Dynamic` |
| Dynamic | Download | Repo only, ~0.41 GB; paper checkpoints (116.7 GB) optional | API; HF`models/rsj2003/libero-dynamic-paper-models` |
| Dynamic | Install | Own env (py3.10, robosuite 1.4.0, mujoco 2.3.7). `setup.py` names the package `libero`, so it **replaces** stock there. The policy is a separate OpenPI-websocket server | LD`setup.py`, LD`README.md` |
| Dynamic | Episodes | 1,800 = 40 tasks x 3 motions x 5 trajectories x 3 speeds; no smaller official split | LD`README.md` |
| Dynamic | Zero-shot | Yes: six static-LIBERO policies | LD`README.md` |
| Dynamic | Latency | **Set by flag** `--latency-source` (LD`scripts/realtime_eval/runner.py#L357`). Formal: `fixed`, using a calibrated S pre-measured on an idle GPU (`scripts/calibrate_openpi_latency.py`). `measured_wallclock` times `get_action_chunk` live (`sync_loop.py#L73`) and is "single-worker diagnosis only". `LatencySampler.sample` (`control.py#L297`) picks S; `_apply_sync_latency` (`runtime.py#L486`) advances MuJoCo time by S with the joints held | LD`docs/formal_dynamic_eval.md` |
| Pro2.0 | Licence | None for the repo or service code; LIBERO copy MIT | API`LIBERO-Pro-Team/LIBERO-Pro2.0`; P2E`LICENSE_NOTICE.md` |
| Pro2.0 | Download | Eval bundle 0.48 GB (~3 GB extracted) | HF`datasets/zhouxueyang/LIBERO-Pro2.0-Eval?blobs=true` |
| Pro2.0 | Install | **Beside**: a localhost evaluation service in its own env (py3.8, MuJoCo 3.2.3, **NVIDIA EGL**); the policy env needs only the `libero_remote` client | P2E`docs/evaluation.md` |
| Pro2.0 | Episodes | Test split of 339 instances (8 BASE + 331 shifted) x seeds; the example uses 3 seeds, which gives 1,017; no official seed count found. Subsets via `--group/--suite/--case` | P2`docs/grouped-benchmark.md` |
| Pro2.0 | Zero-shot | Yes ("official checkpoints"); the held-out tasks are stock LIBERO tasks | https://arxiv.org/abs/2610.24587 §4.1; P2E`docs/evaluation.md` |
| Pro2.0 | Latency | Not charged; D12 "latency spike" is an injected observation delay | https://arxiv.org/abs/2610.24587 |

## Blockers

1. LIBERO-Dynamic's formal protocol charges every request the same S, so fewer loops earns nothing. Per-state budgets need either `measured_wallclock` with one worker, or a new source in `LatencySampler` (~50 lines) that charges by the loop count the server reports. Both are off-protocol.
2. Pro2.0 needs EGL, so it runs on server03. OSMesa for the robosuite suites on server01 is untested.
3. LIBERO-Plus's apt dependency needs root; ImageMagick from conda-forge is the substitute.
4. The LIBERO-Plus code and the Pro2.0 service have no licence grant: internal use only.

**Start with:** LIBERO-Dynamic, the only suite where the loop count changes success through latency. The adapter needed:
- an OpenPI-websocket server for the looped WAM that returns the loop count (template: `scripts/serve_fastwam_joint_openpi_ws.py`);
- a latency source that charges by loop count;
- a calibration for each loop count.

**Verdict: possible with work:** the looped-WAM OpenPI server, the per-loop-count latency source and its calibration, and server03 for Pro2.0.
