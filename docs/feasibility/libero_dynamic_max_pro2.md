# LIBERO-Dynamic, LIBERO-MAX, LIBERO-Pro2.0: feasibility check

Checked 2026-12-09 against the three repositories (shallow clones, since deleted), their Hugging Face repos and the
paper texts in `lit/txt/`. Nothing was installed, no weights or datasets were downloaded, and no GPU job was run.
Entries marked *(computed)* or *(estimate)* are derived here; no source reports them.

**Verdict: possible with work.** All three suites are public, score locally and evaluate stock-LIBERO checkpoints
zero-shot. **LIBERO-Dynamic is the only one that charges the policy's own inference latency**, so it is the place
to test "fewer loops can raise success because latency costs success". The work: build an evaluator env, write one
websocket policy server per model (about 150 lines for LoopedWAM-E; a two-line config change or a LeRobot wrapper
for Fast-WAM), calibrate latency on our GPU, and add a per-call latency source (about 50 lines) if the loop count
varies per state. LIBERO-MAX and LIBERO-Pro2.0 do not charge latency; they are useful as event-driven suites for
Q1/Q2 (an event step is known), not for the latency claim.

Source keys:
- **D** = https://github.com/renshaojie233/LIBERO-Dynamic at commit fd45961 (2026-11-05).
- **M** = https://github.com/liberomax/LIBERO-MAX at commit 90536fe (2026-11-29).
- **P** = https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0 at commit 4e77e76 (2026-12-02); `Zxy-MLlab/LIBERO-Pro2.0`
  resolves to the same commit.
- **HF:id** = `https://huggingface.co/api/{models|datasets}/id?blobs=true` and the files named.
- **lit/** = `/mnt/disk1/hanqim2/loopworldmodel/lit/txt/`.
- **mem** = `/home/hanqim2/.claude/projects/-mnt-disk1-hanqim2-loopworldmodel/memory/gpu-rendering-by-server.md`.

## Facts

| # | Fact | Source |
|---|------|--------|
| | **LIBERO-Dynamic (2610.24579)** | |
| 1 | Code is public, MIT (inherited from LIBERO); 14 stars, 2 open issues, last push 2026-11-05. The repo has no tags. | https://api.github.com/repos/renshaojie233/LIBERO-Dynamic; D `LICENSE`; `git ls-remote --tags` (empty) |
| 2 | It is a modified copy of LIBERO that installs under the same package name `libero` (`pip install -e .`), so it replaces stock LIBERO and needs its own env. Tracked tree 652 MB, of which scene assets 422 MB; no separate asset download. Evaluation needs only the BDDL and init files in the repo, not the LIBERO datasets. | D `setup.py`, `README.md`, `docs/reproducibility_notes.md`; `git ls-tree -r -l HEAD` *(computed)* |
| 3 | Evaluator pins: Python 3.10, robosuite 1.4.0, mujoco 2.3.7, numpy 1.22.4. The lock file adds torch 2.13.0 with CUDA 13.0 packages (validated on an RTX 5090, driver 580.126.18); torch is not in `requirements.txt`. The policy runs in a separate env and talks to the evaluator over the OpenPI websocket protocol; the evaluator imports `openpi_client` from an openpi checkout (`--openpi-root`). | D `requirements.txt`, `requirements-lock-linux-py310-cu130.txt`, `docs/reproducibility_notes.md`, `examples/_common.py` |
| 4 | Standard protocol: 40 tasks x 3 motion families (l1 linear ping-pong, l2 spline, l3 zigzag) x 5 reviewed trajectories x 3 speeds (0.03, 0.06, 0.09 m/s) = 1,800 episodes per configuration, at most 600 control steps at 20 Hz, init state 0. No Lite split; subsets by `--levels`, `--traj-indices`, `--limit`, `--item-ids-file`. Speed is set by rewriting `alpha_mps` in copies of the three YAML configs. | D `README.md`, `scripts/realtime_eval/runner.py`, `scripts/launch_pi05_async_speed_sweep_20260606.sh`; lit/2610.24579.txt sec. 3.5 |
| 5 | Targets move by friction on a hidden carrier driven at every 500 Hz physics substep; objects are not teleported. | D `docs/realtime_runtime_v2.md`; lit/2610.24579.txt sec. 3.2 |
| 6 | **Latency is set by a flag in the formal protocol, not measured live.** `--latency-source fixed --calibrated-latency-seconds S` applies S to every request; S is the median from `scripts/calibrate_openpi_latency.py` (one server, one client, idle GPU, warm-up discarded). `measured_wallclock` (the runner default; documented as single-worker diagnosis only) charges each request's real elapsed time; `empirical` draws from a sample file independently of the request. The examples default to S = 0. | D `docs/formal_dynamic_eval.md`, `docs/realtime_runtime_v2.md`, `scripts/realtime_eval/runner.py` (l. 357), `scripts/realtime_eval/control.py` (`LatencySampler`), `examples/README.md` |
| 7 | **Mechanism, async and RTC:** the chunk requested at step s becomes available at step s + D with D = ceil(latency x 20); the robot keeps executing queued actions meanwhile, the first actions of the new chunk that are already stale are dropped, overlaps are blended 0.3 old + 0.7 new, and an empty queue executes a hold and is counted as underflow. A request is sent when the queue is at most ceil(0.5 K). | D `scripts/realtime_eval/async_queue_loop.py` (l. 121, 149), `scripts/realtime_eval/control.py` (l. 440, 581), `scripts/run_pi05_async_eval.py`; lit/2610.24579.txt A.7 |
| 8 | **Mechanism, sync:** the released code does NOT round. `env.notify_inference_latency(seconds)` freezes the robot joints and advances MuJoCo by the exact latency (0.03 s = 15 substeps) before the next action; metadata records `physics_time_quantized_to_control_steps: False`. The paper text says every protocol uses D = ceil(latency x fc) (60 ms -> D = 2 -> 100 ms). Code and paper differ here. | D `scripts/realtime_eval/strategies/sync_hold.py`, `scripts/realtime_eval/sync_loop.py`, `libero/libero/envs/env_wrapper.py` (l. 2752), `docs/realtime_runtime_v2.md`; lit/2610.24579.txt sec. 3.2, A.7 |
| 9 | Stock-LIBERO checkpoints are evaluated zero-shot ("native checkpoints and interfaces without dynamic training"); a separate study fine-tunes on dynamic data. Latencies were calibrated on an RTX 5090. | lit/2610.24579.txt sec. 4 |
| 10 | WAM numbers, Table 2 (async, best measured K, 1,800 episodes): FastWAM-Joint latency 64 ms, D = 2, static 98.5, dynamic 49.3 / 39.5 / 33.0 by speed, 40.6 overall (K = 8); FastWAM 63 ms, D = 2, static 97.6, 34.2 / 32.5 / 29.5, 32.1 overall (K = 8). pi0.5 (JAX) leads with 57.8. No LingBot-VA and no Cosmos Policy row. | lit/2610.24579.txt Table 2; D `results/cross_model_async.csv` |
| 11 | Replan-interval sweep for FastWAM-Joint (static training, async): K = 2 / 4 / 8 / 16 / 32 -> 7.6 / 40.4 / 40.6 / 35.8 / 25.5. | D `results/dynamic_finetuning_ksweep.csv` |
| 12 | Direct evidence that latency costs success (pi0.5 PyTorch, 147 ms): sync at zero latency 50.4 against sync 43.1 and async 48.4 at their best K; the zero-latency gap grows from 2.4 points at K = 16 to 25.3 points at K = 2. | lit/2610.24579.txt sec. 4.2, Table 5; D `results/execution_strategy_best_points.csv` |
| 13 | Fast-WAM is served with ONE denoising step: `serve_fastwam_joint_openpi_ws.py` and its launcher default to `--num-inference-steps 1`, and the README calls the results "FastWAM-Joint 1-step numbers". The server hard-codes `task=libero_joint_2cam224_1e-4`, `model=fastwam_joint`; no server for the plain FastWAM row is released. No step-count ablation is reported. | D `scripts/serve_fastwam_joint_openpi_ws.py`, `examples/evaluate_fastwam_joint.py`, `examples/README.md` |
| 14 | Checkpoints `rsj2003/libero-dynamic-paper-models`: 116.6 GB, not gated, no licence in the card (FastWAM files "subject to the upstream FastWAM terms"). The native FastWAM-Joint baseline is `fastwam_joint/original_single_frame/step_034720.pt`, 12.04 GB. Training data `rsj2003/libero-dynamic-strict-nonbenchmark-1800`: 2.30 GB, not gated, no licence stated. | HF:rsj2003/libero-dynamic-paper-models (`README.md`, provenance JSON); HF:rsj2003/libero-dynamic-strict-nonbenchmark-1800 |
| 15 | Rendering: EGL. `examples/_common.py` hard-codes `MUJOCO_GL=egl`; the runner scripts read the variable from the environment. OSMesa is not mentioned or tested. Parallel workers use `spawn`. | D `examples/_common.py`, `docs/reproducibility_notes.md`, `scripts/realtime_eval/runner.py` |
| 16 | Issues: #1 the phase-split manifests and generation commands for the dynamic training set are missing (open, no answer); #2 a user's pi0.5 PyTorch run at K = 6 reaches the JAX number 57 and asks why (open, no answer). The docs point to `renshaojie233/libero_dynamic_base` and tag `formal-eval-final-20260622`; that repo is not public and the tag does not exist here. | https://api.github.com/repos/renshaojie233/LIBERO-Dynamic/issues?state=all; D `docs/formal_dynamic_eval.md`; `git ls-remote` |
| 17 | The paper's limitations: "fixed calibrated latency ... does not yet cover deployment-time latency fluctuations". No decision model, loop count or denoising-step study in it (threat 3: none). | lit/2610.24579.txt sec. 5 |
| | **LIBERO-MAX (2609.36518)** | |
| 18 | Code is public; no licence file and none reported by GitHub; 341 stars, 0 open issues, last push 2026-11-29. | https://api.github.com/repos/liberomax/LIBERO-MAX; M (no `LICENSE*`), `ACKNOWLEDGEMENTS.md` |
| 19 | Separate package `libero-max` (no dependencies, 29 MB) on top of two pinned source checkouts that it does not vendor: LIBERO-Plus `4976dc3` (assets.zip 6.40 GB, MIT) and LIBERO-PRO runtime `2b910b5` with BDDL/init files from `zhouxueyang/LIBERO-Pro` (0.01 GB, CC-BY-4.0). A small overlay package maps `libero` to one checkout per process, so Plus and PRO cases run in separate processes. Reference runtime: MuJoCo 3.2.6, robosuite 1.4.0, installed in the model's env (the model runs in-process). | M `pyproject.toml`, `docs/RUNTIME_INTEGRATION.md`, `scripts/libero_source_overlay/libero/__init__.py`, `benchmark/max8000/pro_source_lock.json`; HF:Sylvest/LIBERO-plus; HF:zhouxueyang/LIBERO-Pro |
| 20 | Protocol: 8,000 Base/Dynamic pairs (16,000 rollouts; 5,600 Plus + 2,400 PRO cases; 8 event types x 1,000). **Lite: a fixed 800-pair subset** (100 per event, 70 Plus + 30 PRO, seed 20260830); Lite is within 2.4 points of Max. Episode limits 220 / 280 / 300 / 520 steps by suite. | M `docs/BENCHMARK_SPEC.md`, `benchmark/lite/README.md`, `scripts/run_fastwam_persistent_shard.py`; lit/2609.36518.txt Table 7 |
| 21 | **Event trigger:** all 8,000 cases use `on_proximity` with `distance_m` 0.18: after each env step the wrapper measures the end-effector distance to a named entity and applies the frozen change once it is at most 18 cm (phase `pre_grasp_proximity`). The Dynamic arm replays the Base arm's recorded action chunks until the event, so the prefix is identical. A policy that never reaches the trigger stays in the denominator. | M `benchmark/max8000/libero_max_8000.json` *(counted)*, `src/libero_max/cosmos_integration.py` (l. 221-300), `scripts/run_fastwam_persistent_shard.py` |
| 22 | **No latency is charged.** The simulator waits for the model; the only timing knob is the query interval Q (`--query-interval`). Checkpoints are released LIBERO checkpoints "without MAX-specific adaptation". | M `src/`, `scripts/` (grep: no latency term), `docs/BENCHMARK_SPEC.md`; lit/2609.36518.txt Table 8 |
| 23 | WAM numbers, Table 2 (Base / Dynamic / difference): Cosmos-Policy 77.4 / 59.3 / -18.2; Fast-WAM 42.0 / 24.0 / -18.0; HiMem-WAM 73.0 / 57.7 / -15.3; Light-WAM 54.8 / 37.3 / -17.5; DiT4DiT 65.1 / 39.4 / -25.7. Serving (Table 9): Cosmos-Policy H = 16, Q = 16; Fast-WAM H = 32, Q = 16. LingBot-VA is not in the paper or README, although the repo has a LingBot launcher. | lit/2609.36518.txt Tables 2, 9; M `scripts/run_lingbot_persistent_shard.py`, `README.md` |
| 24 | Fast-WAM query-interval sweep on Lite (Table 16), Q = 2 / 4 / 8 / 12 / 16: Base 38.2 / 47.4 / 47.6 / 46.8 / 43.9, Dynamic 18.2 / 25.0 / 28.0 / 26.4 / 25.9. After an event Fast-WAM and Cosmos-Policy execute a median of 7 stale queued actions. Fast-WAM drops from 43.4 to 0.3 under sensor noise. | lit/2609.36518.txt Table 16, G.2, sec. 4.3 |
| 25 | Adapters released: X-VLA, pi0.5 (openpi), OpenVLA-OFT, VLA-JEPA, Cosmos-Policy, Fast-WAM, LingBot. The Fast-WAM adapter loads the official code in-process with its default step count and overrides only `EVALUATION.replan_steps`; the Cosmos adapter fixes 5 action, 1 future-state and 1 value denoising steps. Launchers set `MUJOCO_GL=egl`; `env_factory.py` contains an EGL stale-buffer workaround. | M `scripts/run_fastwam_persistent_shard.py`, `scripts/run_cosmos_persistent_shard.py` (l. 128-130), `scripts/run_*_persistent_benchmark.py`, `src/libero_max/env_factory.py` |
| | **LIBERO-Pro2.0 (2610.24587)** | |
| 26 | Code is public; no top-level licence (GitHub reports none); the bundled simulator source keeps LIBERO's MIT licence and third-party asset notices. 29 stars, 2 open issues, last push 2026-12-02. | https://api.github.com/repos/LIBERO-Pro-Team/LIBERO-Pro2.0; P `simulator-source/LICENSE`, `README.md`; HF:zhouxueyang/LIBERO-Pro2.0-Eval `LICENSE_NOTICE.md` |
| 27 | It is a self-hosted client-server system: a FastAPI service (`libero-remote-server`) owns the simulator in its own env (Python 3.8.10, MuJoCo 3.2.3, robosuite 1.4.0, CPU torch; Docker or a conda bundle), and the policy env installs only the light client `libero-remote` (Python 3.8-3.12) and implements `reset / act / close`. Stock LIBERO is not touched. There is no hosted scoring server: `configure.sh` creates local credentials; results are scored by the local service. | P `pyproject.toml`, `Dockerfile`, `compose.yaml`, `deploy/customer-conda/`, `docs/model-adapter-contract.md`; HF:zhouxueyang/LIBERO-Pro2.0-Eval `docs/evaluation.md` |
| 28 | Assets: `zhouxueyang/LIBERO-Pro2.0-Eval` 0.48 GB (assets.zip 0.47 GB, evaluation.zip 6 MB), open, not gated, no licence field; "at least 3 GB" after extraction. Training set `LIBERO-Pro2.0-Train` 236 GB, CC BY-NC 4.0, not needed for evaluation. | HF:zhouxueyang/LIBERO-Pro2.0-Eval (`README.md`, `release.json`); HF:zhouxueyang/LIBERO-Pro2.0-Train |
| 29 | Catalogue: 1,688 instances (40 base, 863 static S01-S22, 785 dynamic D01-D20). Held-out split: 339 instances on 8 base tasks (2 per suite). The documented example is 339 x 30 seeds = 10,170 episodes at init state 0, "not a claim that this ... reproduces the paper"; the paper does not state its rollout count. No Lite split; select by `--group`, `--suite`, `--case`. | P `PERTURBATIONS.md`, `docs/grouped-benchmark.md`; HF:zhouxueyang/LIBERO-Pro2.0-Eval `docs/evaluation.md`; lit/2610.24587.txt C.5 |
| 30 | Dynamic events are triggered inside the simulator by distance thresholds, grasp phase, contact or task phase; the default event window is steps 48-72. Timing faults exist (S20 fixed delay, D12 latency spike, D13 action delay, D14 command drop, D15 stale chunk) but their delays are fixed BDDL parameters (`delay_steps` default 1 or 2), unrelated to the policy's real inference time. **No latency is charged to the policy.** | P `PERTURBATIONS.md`, `simulator-source/libero/libero/envs/nonphysical_perturbations.py` (l. 3858-3948) |
| 31 | Policies use "official checkpoints and inference settings" on the 8 held-out tasks (zero-shot with respect to the perturbations). WAM numbers, Table 1 (static, Avg / Base): Cosmos Policy 70.8 / 97.5, FastWAM 55.9 / 97.8, LingBot-VA 68.7 / 98.5; under the fixed-delay shift S20: 4.2, 2.8, 86.7. Table 2 (runtime, Avg): Cosmos Policy 72.2, FastWAM 70.1, LingBot-VA 81.8. | lit/2610.24587.txt sec. 4.1, Tables 1, 2 |
| 32 | Replan-frequency study (RQ1-B, Table 20, Figure 6): H fixed, K/H in {1/8, 1/4, 1/2, 1} (FastWAM K = 4, 8, 16, 32); average success 21.6% at K/H = 1, 24.1% at 1/2, 19.2% at 1/8; FastWAM and Cosmos Policy gain from shorter intervals. | lit/2610.24587.txt sec. 4.2, Table 20 |
| 33 | Reference adapters: X-VLA and pi0 only; no WAM adapter is released. Rendering: EGL (`MUJOCO_GL=egl`, needs `libEGL_nvidia`). Issues: #3 some released demonstrations do not reach success on replay (Numba JIT sensitivity; open), #4 training setup of Table 6 unclear (open). | P `scripts/`, `libero_remote/runner/`, `deploy/customer-conda/EGL_HEADLESS.md`; https://api.github.com/repos/LIBERO-Pro-Team/LIBERO-Pro2.0/issues?state=all |
| | **Our hardware and models** | |
| 34 | server01 has no NVIDIA EGL; MuJoCo renders there only through OSMesa: 230-370 ms per LIBERO env step with two 256x256 cameras, about 50 ms if rendering only at query steps. server03 has NVIDIA EGL. | mem |
| 35 | LoopedWAM's `Policy.__call__(image [3,224,448] in [-1,1], state [8], instruction)` returns a [32, A] chunk; `action_loops` and `steps` are plain attributes read at each call; its LIBERO loop rotates both views by 180 degrees, resizes to 224, and uses eef position + axis-angle + gripper qpos. The OpenPI client in D sends exactly these (rotated, 224x224 images; the same 8-D state). `anhdao69/LoopedWAM` `libero/LoopedWAM-E/policy.pt` is 2.76 GB, Apache-2.0, not gated. | `tmp/feas/loopedwam_ucf/repo/src/loopedwam/policy.py`, `experiments/libero/eval_libero.py`, `tmp/feas/loopedwam_ucf/api/hf_model.json`; D `scripts/eval_dynamic_libero_style.py` (l. 172-190) |
| 36 | Fast-WAM needs about 24 GB in bfloat16; the LeRobot port exposes `num_inference_steps` per call. | `docs/feasibility/fastwam.md` (rows on memory and LeRobot defaults) |

## Which suite for "fewer loops can raise success because latency costs success"

**LIBERO-Dynamic.** It is the only suite in which the model's inference time moves the world (rows 6-8), and its
authors already measured the cost of latency with the checkpoint fixed (row 12). The other two pause the simulator
during inference (rows 22, 30). Points to plan around:

- **Quantization.** In async mode latency counts in 50 ms steps. LoopedWAM-E's whole range (24.7-86.2 ms on an
  H100) maps to D = 1 or 2, so loop count can change the outcome by at most one control step unless latencies are
  re-calibrated on a slower card or scaled. Sync mode charges exact time on every replan (rows 8, 12): the effect
  grows as K shrinks. Fast-WAM spans more: 1 step is D = 2 (63 ms on an RTX 5090), 10 steps about 190 ms is D = 4,
  and the video variants (580, 810 ms) are D = 12 and 17. *(computed from the latencies given in the task brief)*
- **Fixed against per-state latency.** A fixed budget per run needs no code change: calibrate one latency per
  setting and pass it by flag. A per-state loop count needs the charged latency to follow each call: use
  `measured_wallclock` with one worker on an idle GPU, or add a "declared" source (below).
- **The baseline already uses the smallest setting.** Fast-WAM runs at one step (row 13), so the open experiment
  is the sweep (1 / 2 / 5 / 10 steps, with and without latency charged), which the paper does not report.
- LIBERO-MAX Lite is the cheap second suite for Q1/Q2: the event step is logged, pairs share the prefix, and
  Fast-WAM and Cosmos adapters exist; LIBERO-Pro2.0 adds little beyond it and costs a service deployment.

## What has to be written for LIBERO-Dynamic

1. **Evaluator env**: Python 3.10, `requirements.txt`, CPU torch, an openpi checkout for `openpi_client`; on
   server01 set `MUJOCO_GL=osmesa` and call `scripts/run_pi05_{sync,async}_eval.py` directly (or change the one
   hard-coded line in `examples/_common.py`), videos off.
2. **LoopedWAM-E server** (about 150 lines): copy the websocket/msgpack shell of
   `scripts/serve_fastwam_joint_openpi_ws.py`; map `observation/image`, `observation/wrist_image`,
   `observation/state`, `prompt` to `Policy.__call__`; apply `to_libero_actions`; return `{"actions": chunk[:K]}`;
   flags `--action-loops`, `--steps`. Check it at speed 0 against the published LIBERO number first (the client
   resizes with `resize_with_pad`, LoopedWAM with torchvision antialias).
3. **Fast-WAM server**: either change the two hard-coded overrides in `serve_fastwam_joint_openpi_ws.py` to the
   uncond config (official code), or wrap the LeRobot `fastwam` policy following
   `scripts/serve_lerobot_pi05_openpi_ws.py`.
4. **Latency calibration** per (model, loops, steps) on our card with `scripts/calibrate_openpi_latency.py`; the
   paper's values are for an RTX 5090.
5. **Per-call latency** (about 50 lines in `scripts/realtime_eval/control.py` plus a runner flag): a `declared`
   source that reads the latency to charge from the server's reply (a calibrated table keyed by the chosen setting,
   plus the decision model's own cost). In async mode the availability step is fixed at submit time for `fixed`
   and after completion for `measured_wallclock`; the new source follows the second path.
6. **Decision-model hook** inside the policy server (it sees the observation and sets `action_loops` / `steps`);
   no evaluator change.

## Blockers

1. No WAM of ours is wired in: LoopedWAM-E has no adapter for any of the three suites; Fast-WAM has a LIBERO-MAX
   adapter and a Joint-only LIBERO-Dynamic server.
2. LIBERO-Dynamic's formal protocol uses one fixed latency per run; per-state latency needs the patch in step 5 or
   the diagnosis-only `measured_wallclock` mode.
3. Async latency is quantized to 50 ms; LoopedWAM-E's settings differ by at most one step at H100 speeds.
4. All three suites assume NVIDIA EGL. On server01 only OSMesa works (untested with these repos; LIBERO-MAX's
   render workaround is EGL-specific). server03 has EGL but is limited to two cards, which the policy also needs.
5. Reproducing the paper's LIBERO-Dynamic numbers exactly is uncertain: latencies are RTX 5090 values, the
   referenced baseline repo and tag are not public, sync timing differs between paper and code, and issue #2 reports
   a mismatch.
6. LIBERO-MAX and LIBERO-Pro2.0 carry no licence for their own code; LIBERO-Pro2.0 needs a service deployment
   (Docker is unusable on server01, so the conda bundle) and has no WAM adapter.

## Cost

- **Disk** *(computed)*: LIBERO-Dynamic about 1 GB (repo and env; plus 12 GB only if the FastWAM-Joint baseline
  is reproduced). LIBERO-MAX about 15 GB (LIBERO-Plus assets 6.4 GB zipped, two source checkouts). LIBERO-Pro2.0
  about 3 GB. Model weights are extra (LoopedWAM-E 2.8 GB; Fast-WAM about 26 GB with text encoder and VAE).
- **GPU memory**: the suites need none beyond an EGL context; Fast-WAM about 24 GB, LoopedWAM-E (0.58B) far less.
  One RTX A6000 is enough.
- **Time** *(estimate; no repo states timings)*: LIBERO-Dynamic, 1,800 episodes of up to 600 steps: 10-15 h with
  one worker on server03 (EGL), 3-4 h with four; on server01 with OSMesa 60-90 h with one worker unless rendering
  is restricted to query steps or about 8 CPU workers run in parallel. A 600-episode slice (one speed) is a third
  of that. LIBERO-MAX Lite (1,600 rollouts): 5-9 h on one GPU; Max ten times that. LIBERO-Pro2.0 example plan
  (10,170 episodes, one simulator session by default): 55-110 h.

**Verdict: possible with work** (LIBERO-Dynamic first; work = items 1-6 above).
