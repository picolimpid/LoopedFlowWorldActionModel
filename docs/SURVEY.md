# Survey: who decides how many loops a world action model runs (state of 2026-12-09)

**Question.** In a looped flow world action model (WAM), can a fast external decision model (Jev or an open clone)
decide how many loops a state needs (Q1), can a loop be skipped when it would mostly repeat cached keys/values (Q2),
and can gradient-free weight rewrites make the model tolerate fewer loops (Q3)?

**Short answer.** Choosing compute per state with a gate *inside* the model is crowded: at least a dozen 2026
papers do it for denoising steps, imagination and replanning, and one does it for weight-tied loops. Reported gains
over the best fixed budget are small, about 1-3 points. Two narrow things were not found among 311 candidate
papers (305 from the scouting pass, 6 added later):
- a System-One decision model (Jev or an open clone) setting the **loop count or flow-step budget** of a WAM.
  Close neighbours exist: zero-shot LLM routers that switch a WAM's world expert on or off (KIWI), a separately
  trained observation classifier that sets the step budget (DASIP), and a Jev-style selector inside a WAM that
  picks demonstrations, not compute (JEV-WAM).
- a gradient-free rewrite aimed at the **weight-tied loop count** of a WAM. Training-free edits for fewer
  layers or steps already exist in WAMs, VLAs and video diffusion (section 4), so the open part is the tied loop.

An adversarial review of this survey (2026-12-09) narrowed both claims to the wording above.

## How this was read

| Depth | Papers | What it means |
|---|---|---|
| Read by the lead | 14 | FlowWAM, Fast-WAM, KIWI, FGA-WAM, Which Steps Matter (`lit/notes/anchor`); LiFT, SGE, Good Judgment Bad Advice, LIBERO-Plus (`lit/notes/lead`); LoopedWAM, Looped-WAM, CliffStop, Cache or Denoise Less (also in `lit/notes/wam_efficiency`); LoopedWAM's released code |
| Full-text notes by reading agents | 18 | main text and appendices; the planned independent fact-check did not run (usage limit) |
| Method-level notes | 36 | abstract, method, main result table; appendix not read; not fact-checked |
| Draft notes | 12 | from an interrupted run; unfinished, use with care |
| Abstract only | about 240 | screened by the scouting agents; remarks in `docs/READING_LIST.md` are theirs. Papers cited below with "(abstract)" are at this level |

Numbers below come from the notes unless the paper is in the first row. Nearly all 2026 papers here are arXiv
preprints; venue is given only where a note or the venue sweep confirmed it. The Chrome extension was not
connected, so papers were fetched from arXiv as PDF and converted to text. Full list: `docs/READING_LIST.md`.

## Loop levels

- **L1** denoising / flow steps of the video and action experts.
- **L2** autoregressive chunks with a key/value (KV) cache.
- **L3** the replan cycle and test-time search (best-of-N).
- **L4** repeated passes through weight-tied blocks.

## 1. Looped flow models exist, and two are WAMs with public code

| Model | Loops | Who picks the loop count | Effect of the loop count |
|---|---|---|---|
| LiFT 2610.05538 (image generation) | shared DiT core, K loops x T flow steps | user | a checkpoint trained with 2 loops improves FID 17.07 -> 9.31 at 16 loops; best quality per budget needs a balance of K and T. Limitations: "adaptive depth selection ... remain for future study" |
| LoopedWAM-E 2611.25595 (0.58B, code + weights) | 6-block core looped up to 4 times in each expert; action loops Ka in {1,2,4} x steps N in {2,5,10} from one checkpoint | user, per deployment | LIBERO 95.2-96.2 at every setting; RoboTwin 2.0 89.3 (Ka=1) to 91.5 (Ka=4); RoboCasa-GR1 43.2 at (Ka=1, N=2), 46.8-47.4 with one loop and more steps, 50.8-51.6 with two loops, 51.7-53.5 with four (1,200 episodes each): the main gap is between one and two loops. 24.7-86.2 ms per query on an H100, of which 19.8 ms is a per-query floor. In a shorter-schedule ablation the fixed model drops to 12.3% at 1 loop and 55.6% at 2, the elastic one keeps 93.7 / 93.8 |
| Looped-WAM 2611.36219 (about 3B, code; RoboTwin weights) | 5 shared blocks, 1-4 loops | **learned exit gate** (linear heads on the action hidden state, noise level, change between loops), per denoising step | LIBERO-Plus 66.3 / 69.4 / 70.5 / 70.2 at 1-4 loops, gate 71.5 at mean depth 2.59; RoboTwin 2.0 90.4 / 92.5 / 92.8 / 92.8, gate 92.6. Against 4 fixed loops the gate gains on camera shifts (+6.4) and loses on language shifts (-2.3). Per action chunk: 251 ms wall-clock at 1 loop, 493 ms at 4 (its Table 15), about 80 ms per loop; the optimized model trunk alone is 49 vs 97 ms on an RTX 3090 |
| LoopVLA 2605.09948, RD-VLA 2602.07845 (looped VLAs) | shared block up to 8 / 12+ passes | learned sufficiency head; convergence of successive action chunks | LoopVLA 96.0 on LIBERO but 65.8 vs 68.8 on LIBERO-Plus; RD-VLA 8.4% at 1 pass, 92.6% at 8 |
| LoopDrive 2612.06316 (driving planner) | looped ViT encoder and trajectory decoder | user | navtest PDMS 93.8 with half of DrivoR's parameters; 91.1 at 8 vs 91.5 at 10 encoder loops |

What this fixes for us: the loop count has a measured effect only where the benchmark is hard or shifted
(RoboCasa-GR1, LIBERO-Plus); on LIBERO and RoboTwin 2.0 it is within noise. The only per-state rule for L4 in a WAM
is Looped-WAM's internal gate, and its paper has no random-depth control at matched mean depth.

**Loop x flow check, 2026-12-09 (abstracts only; four web searches and two arXiv abstract queries).** Looped
generators keep appearing outside robotics: Distill to Loop 2611.31977 distills a pretrained non-looped diffusion
transformer into a looped student and treats each loop as one step of an ODE in depth (so higher-order solvers apply
along depth); Mixture of Looped Modalities 2611.41582 gives each modality its own loop count and finds that the
generated modality needs loops while the conditioning modality needs at most one; Looped World Models 2606.18208
refines latent environment states with one shared block; ELT 2604.09168 covers image and video generation. Optical
flow as the motion representation of a WAM or VLA (FlowWAM 2607.13017, BFA-WAM 2611.38496, Evo-World 2610.12936) is
not combined with a weight-tied loop in any paper found. Also not found: a training-free change that makes a looped
WAM run fewer loops, and the depth-as-ODE view applied after training (a step size per loop); see `docs/RESULTS.md`
and `lwm/depth_steps.py`.

## 2. Q1: per-state compute is decided by internal gates almost everywhere

| What is adapted | Works | Decider |
|---|---|---|
| Video denoising steps (L1) | SANTS 2605.27947, Elastic-WAM 2611.14257, DyWAM 2612.01719 | learned head on the WAM's own hidden state (PPO or supervised) |
| Action denoising steps (L1) | AnyStep-WAM 2609.33748, ELASTIC 2606.31132, WAMotor 2611.25413, DASIP 2511.20906 (abstract), MARS 2610.17141 (abstract) | learned scheduler from a one-step preview; RL meta-policy; residual test; separate difficulty classifier on observations; motion-granularity heuristic |
| Imagination on / off, rollout depth (L2/L3) | KIWI 2612.08995, Bind-WAM 2611.15368, RISE 2608.20430, Adaptive-WAM 2608.06008 | small learned gates (1.6M-6.7M parameters); post-hoc quality verifier |
| Replan timing, extra System-2 pass (L3) | When to Trust Imagination 2605.06222, JiL 2611.30188, SAGE-Drive 2611.29947 | learned consistency or success predictors |
| Best-of-N search (L3) | SGE 2612.02941 | ridge probe on policy features, trained on randomized rollouts |
| Loop depth (L4) | Looped-WAM, LoopVLA, RD-VLA | internal gates and convergence tests |
| One fixed schedule per model | CliffStop 2612.02072, Cache or Denoise Less 2611.19709 | offline replay; 3-4 denoiser calls (or 2 action steps) keep success |

Three findings recur. (a) Fixed schedules remove most loops for free: CliffStop keeps RoboTwin 2.0 success within
-0.7 to +0.1 points with 3-4 calls on three WAMs, and Fast-WAM needs 2 action steps, not 10, on LIBERO-Goal.
(b) Adaptive rules beat the best fixed budget by a little: +1.0 points (Looped-WAM on LIBERO-Plus, 71.47 against 70.45 at three loops), within 0.24
points at 60% fewer steps (AnyStep-WAM), +1.0 over always-on at half the world-expert calls (KIWI, where random
routing is 2.4 points behind). SANTS reports more (+4.6 over full denoising at one fifth of the latency). (c) Simple
controls are often missing or win: random skipping matches scaling every step and an uncertainty trigger is
below random (SGE); a value-based selector is 1.66 points worse than random and 82% of states have identical
candidate outcomes (audit of Cosmos Policy, 2610.41970); a benefit predictor for driving barely beats random
(SAGE-Drive); in a latent world model an oracle depth per step cuts rollout error by 10-37% at equal compute,
yet no trained router captures it (2607.10203, abstract).

**External decision models as the decider.** Closest work:
- Keystone 2611.25530: Jev 1.14 answers typed questions on decoded previews of a text-to-image diffusion run and
  decides whether to finish, spawn seeds or prune; 0.80 GenEval at 73 function evaluations against 0.79 for
  best-of-4 at 160. Images only, no control loop.
- KIWI: zero-shot GPT-6.1 Sol, GPT-6 Astra and Claude Opus 5.5 as routers on a 5-task subset reach 69.6-70.8
  against 70.2 for the trained gate and 69.0 for always-on (500 episodes per row, about 2 points of standard error),
  so the routers are not separable from each other or from always-on.
- Good Judgment, Bad Advice 2610.24649: Jev 1.13 as controller of a coding agent raised cost by 19% at an
  unchanged pass rate; a placebo with Jev's choice frequencies did as well. Its judgments ranked well (AUROC 0.78)
  but were miscalibrated.
- Jev benchmark 2609.37647: well calibrated on single decisions (ECE 0.028-0.052), weak and overconfident as a
  step-by-step policy (ALFWorld 35.1% against 54.5% for an open 27B model).
- Jev with Foresight 2611.05448: Jev picks a driving meta-action from worded 2-second forecasts (about 0.13 s per
  call); it chooses actions, not compute.
- RoboJev 2610.33718 and the open decision-model recipe 2610.17205: open judges of robot success (AUROC 0.993 in
  domain, 0.890 on unseen labs) and open clones that match Jev zero-shot.

- JEV-WAM 2612.09104 (abstract): a Jev-style discrete decision model (4B, LoRA) inside a WAM control loop that
  selects which demonstration segment to imitate.
- Vanguard 2611.23917 (abstract; apparently this group's own paper): a decision model judges whether to trust a
  drafted step of a speculative vision-language agent, with a calibrated threshold.

No paper lets such a model set the loop count or the flow-step budget of a WAM or a driving planner; KIWI's
routers (world expert on or off) and DASIP's trained classifier (step budget) are the nearest. The cost structure
explains part of it. A Jev API call takes 0.3-0.7 s. In the compact LoopedWAM-E the whole range from the cheapest
to the fullest budget is 25 to 87 ms per query, so a call per chunk costs more than it can save. In the 3B
Looped-WAM a loop costs about 80 ms of wall-clock per chunk, which a local open decision model (58 ms per decision
on an H200 in 2610.17205) could in principle repay. Otherwise the decision can pay per episode or per phase, on
heavy loops (FlowWAM runs 25 video and 50 action steps; best-of-N planning takes seconds), or where latency itself
costs success (LIBERO-Dynamic).

## 3. Q2: skipping by reuse is well explored for steps and chunks, barely for loops

- Across denoising steps and replan cycles: C3ache 2606.08962 (CoRL 2026), X-Cache 2604.20289, WAM-Cache 2610.11401,
  FGA-WAM 2612.12151, ReActWAM 2611.27372, DreamZero's velocity-similarity skip 2602.15922, NIG 2608.10824 (IROS 2026).
  Limits: cross-call caches cannot beat two uncached action steps on Fast-WAM and are fragile to time shifts
  (2611.19709); a gate computed from an accelerated pass fails silently (2608.00391); about 70% of a 2-step
  Fast-WAM call is encoding plus the video expert, which caches of the action expert do not touch.
- Across loops (L4), only in language models: reusing the last K/V of stopped tokens makes skipped loops nearly free
  in one-sequence decoding (2610.32246); Ragged KV saves up to 30% of FLOPs on Ouro (2610.09013); the error of
  reused K/V sits in the keys of early loops (2610.41825).
- In looped WAMs: LoopedWAM's "late alignment" lets action loop r read the video K/V of loop max(1, Kv - Ka + r);
  it is a fixed rule and the video expert always runs all four loops. Looped-WAM caches the observation K/V
  exactly. Decoupled Early Exits 2609.29382 synthesizes the K/V of skipped layers by projection in non-looped VLAs
  (success change -1.8 to +1.8). **Nobody skips video-expert loops of a looped WAM and fills the missing K/V.**

## 4. Q3: training-free edits for fewer layers and steps exist; none targets the weight-tied loop of a WAM

| Work | What it does | Gradient-free? |
|---|---|---|
| LoopedWAM-E | elastic self-distillation so one checkpoint tolerates 1-2 loops (12.3 / 55.6 -> 93.7 / 93.8 on LIBERO, shorter-schedule ablation) | no (training) |
| CliffStop+R, RealtimeWAM 2610.06617, SpecWAM 2612.05210, AnyStep-WAM | LoRA repairs for skipped blocks or fewer steps (1 to 129 GPU-hours) | no |
| One-Loop Inference 2611.37142 | ridge predictor of the late loop state plus one native final loop; within 2.78 points of 3 loops on looped LMs | yes for the continuation results (pure ridge fits); the reasoning results use fits tuned on outputs |
| Weight rewriting of a looped LM 2611.38273 | LLM-written edits (MLP gain x1.1, five unembedding rows x0.8) improve Ouro at every depth from 3 to 16 loops, including 3 loops, one below its trained depth (68.1 to 72.0, above the unedited model at 4 loops, 64.7) | yes; text only |
| WAMachine 2609.34608 (abstract; method passage skimmed) | skips middle layers of Cosmos Policy, Fast-WAM and Motus by adding a stored residual times a probe-fitted scalar | yes; untied layers, cached residuals |
| NoveltyGate 2611.31099 (abstract) | closed-form rank-256 drafts replace MLPs of pi0.5 and Cosmos Policy; exact compute only for novel tokens. An unchecked low-rank prefix completes 0 of 10 LIBERO episodes | yes; needs a per-token gate |
| UnStep 2609.32518 (abstract) | truncated SVD of attention value and output projections lets a distilled causal video model run below its distilled step count | yes; video generation |
| LearniBridge 2606.26778 (abstract, ICML 2026) | derives the closed-form least-squares weight correction for skipped denoising steps, shows it is low-rank, then trains a LoRA instead | derivation only; the closed form is not evaluated |
| Skip-Tuning 2402.15170 (ICML 2024), GLUESTICK 2510.08464 (CoRL 2026) (abstracts) | a scalar on skip connections for few-step sampling; a weight-space correction that restores pruned VLAs | yes; not loops |
| ReplaceMe 2505.02819 (NeurIPS 2025), RidgeFill 2611.09709 | closed-form least-squares maps replace blocks or fill late-layer K/V in LLMs | yes, not looped, not WAMs |
| Closed-form and LLM-written edits of pi0.5 (2611.11894, 2611.31715) | repair task failures, with random-edit controls | yes, but not about compute |

So the mechanism (closed-form edits, scalars and ridge maps) exists for layers and steps of WAMs and for loops
of language models, and trained elastic distillation already solves the loop case in LoopedWAM. What is open is
narrow: one gradient-free edit of the **tied** core that works at several loop counts of a flow WAM, measured
against the distilled checkpoint and against the ridge and scalar baselines above. Its value is a cost saving
(no distillation run) and evidence about tied weights; the papers above must be its baselines, not only its
related work. LoopedWAM's ablation gives reference numbers: on a shorter training schedule the fixed model
scores 12.3 / 55.6 / 89.5 / 94.9 at 1-4 loops and the elastic one 93.7 / 93.8 / 94.2 / 94.9 (its Table B2). The
released checkpoints come from the full schedule and have not been measured at fewer loops.

## 5. Benchmarks: where adaptive loops can matter

See `docs/BENCHMARKS.md`. In brief: LIBERO and RoboTwin 2.0 are saturated for this purpose; LIBERO-Plus (seven shift
types, difficulty levels), RoboCasa-GR1 (unsaturated, 5-9 points between one and four action loops) and LIBERO-Dynamic (latency
is charged to the policy) are the robotics candidates; NAVSIM v2 navhard and the paired hazard-insertion set
ReactBench-AD are the long-tail driving candidates, where LoopDrive is the only looped planner.

## 6. What the literature forces on any experiment here

1. **Oracle headroom first.** Measure how much a perfect per-state choice could gain over the best fixed budget
   before building a decider (the Cosmos Policy audit stopped at this gate; 2609.29382 reports per-task oracle gains
   of 11-19 points that nobody has realized online).
2. **Controls:** best fixed budget, random budget at matched frequencies (placebo), periodic schedule, cheap
   internal signals (change between loops, velocity similarity), a Looped-WAM-style linear gate, an SGE-style
   probe trained on randomized-budget rollouts.
3. **Labels from measured effects**, not proxies: KIWI names "a value estimate of world computation, learned from
   its measured effect on task outcomes" as future work; SGE shows how to get unbiased labels without state resets.
4. **Cost accounting** that includes the decider's own latency; decisions per episode or phase rather than per chunk.
5. **Paired statistics** on identical states or seeds, a pre-set margin, and separate reporting by shift type
   (the Looped-WAM gate helps on camera shifts and hurts on language shifts).

## 7. What is likely to last

- Looped experts with deep or elastic supervision (LiFT, LoopedWAM, Looped-WAM): they make depth a run-time knob,
  and compact models suit robots. The adaptive gates on top of them are less certain: one fixed depth explains most
  of the gain so far.
- "Fewer steps suffice" results (CliffStop, Cache or Denoise Less, Fast-WAM): they hold across models and remove
  the easy savings, which shrinks the room for any per-state rule on in-distribution benchmarks.
- Latency-aware and shifted benchmarks (LIBERO-Dynamic, LIBERO-Plus): they change what counts as a good budget.
- Zero-shot general judges as controllers are unproven: the one direct test is negative, and calibration does not
  carry over to sequential use.
