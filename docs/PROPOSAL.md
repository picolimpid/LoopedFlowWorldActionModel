# Proposal: who should set the loop budget of a looped flow world action model (draft of 2026-12-09)

Nothing below has been run. Numbers are from the papers and notes cited in `docs/SURVEY.md`; expectations are
marked as such. Two reviewers (prior art; design and statistics) criticized the first draft on 2026-12-09; this
version includes their corrections.

## Summary

| Question | Verdict from the literature | Proposed test | Expected value |
|---|---|---|---|
| **Q3** gradient-free rewrite so that a looped WAM tolerates fewer loops | open only for the weight-tied loop: training-free scalars, ridge maps and low-rank edits already exist for layers and steps (WAMachine, UnStep, ReplaceMe, One-Loop Inference), and LoopedWAM's own distillation solves the loop case with training | Arm C: closed-form rewrites of LoopedWAM's *fixed* checkpoint against its distilled elastic checkpoint and against those published edits as baselines | **run first** because it is the cheapest; the contribution is thin unless one edit of the tied core works at several loop counts |
| **Q1** a System-One model decides the loop count | internal gates are crowded and gain 1-3 points; zero-shot LLM routers (KIWI) and a trained classifier (DASIP) already set other WAM compute; a decision model setting the loop count is untested | Arm A measures the headroom; Arm B (deciders) runs only if Arm A passes its gate | uncertain; a negative result is likely on compact models and is still reportable |
| **Q2** skip a loop when it would repeat cached K/V | crowded across steps and chunks; open for the video-expert loops of a looped WAM | part of Arm B, after profiling | small on LoopedWAM (bounded by a 19.8 ms floor) |

## The constraint that shapes the plan

LoopedWAM-E's latency on an H100 is 19.8 ms + 0.223 ms per action-block call (its Fig. 3c), and its Table 6 gives:

| Action loops, steps | Calls | Latency (from the fit) | LIBERO | RoboTwin 2.0 | RoboCasa-GR1 |
|---|---|---|---|---|---|
| 1, 2 | 24 | 25 ms | 95.2-96.2 at all nine settings | 89.3 | 43.2 |
| 2, 2 | 36 | 28 ms | | 90.6 | 51.6 |
| 4, 2 | 60 | 33 ms | | 91.5 | 52.4 |
| 4, 5 | 150 | 53 ms | | 91.3 | 53.5 |
| 4, 10 | 300 | 87 ms | | 91.2 | 51.7 |

RoboCasa-GR1 has 1,200 episodes per setting, so one standard error is about 1.4 points. Two action loops at two
steps (28 ms) are then within noise of every larger setting. On this model a per-state controller can save at most
a few milliseconds over the best fixed budget, and one call to Jev costs 300-700 ms. So Q1 can only win on
LoopedWAM-E by **raising success** on states where the fixed budget is wrong (shifted or hard scenes), or on a
model whose loops are expensive. The plan therefore measures the headroom before building any decider, and
puts Q3 first.

## Testbed

LoopedWAM / LoopedWAM-E (0.58B, MIT code, Apache-2.0 weights). Read in its code: `infer_action(..., action_loops,
steps)` takes the budget per call and `rollout(sample, schedule, noise)` takes a per-step schedule, so per-state
budgets (Q1) need no retraining. The fixed model for Q3 is the separate LoopedWAM checkpoint: the LoopedWAM-E file
stores the student's weights in place of the teacher's action expert (`elastic_payload` in `elastic.py`), so
`teacher=True` on that file does not give the fixed model. Simulators: LIBERO and LIBERO-Plus on server01 CPUs
with one batched policy server on an A6000; RoboCasa-GR1 on server03.

Published reference numbers (LIBERO average):

| Model | Setting | Success | Latency (H100) |
|---|---|---|---|
| LoopedWAM, released | 4 loops, 10 steps | 96.1 | - |
| LoopedWAM, released | 4 loops, 2 steps | 95.3 | 35.0 ms |
| LoopedWAM-E, released | 1 loop, 2 steps | 95.2 | 24.7 ms |
| fixed model, shorter-schedule ablation, 10 steps (Table B2) | 1 / 2 / 3 / 4 loops | 12.3 / 55.6 / 89.5 / 94.9 | - |
| elastic model, same ablation | 1 / 2 / 3 / 4 loops | 93.7 / 93.8 / 94.2 / 94.9 | - |

The released fixed model has not been measured at fewer loops by anyone. It already tolerates two steps, so the
most that fewer loops can save on it is about 8 ms of 35 ms per query. Arm C on this model is a test of whether
tied weights can be rewritten for fewer loops at all; the saving becomes material only on a model with expensive
loops (the 3B Looped-WAM: about 80 ms of wall-clock per loop and chunk).

## Stage 0: reproduce and calibrate the instrument (about 3 days after downloads)

1. LIBERO, 4 suites x 500 episodes: LoopedWAM-E at (1,2), (2,2), (4,10), expect 95-96; LoopedWAM at (4,2),
   expect 95.3.
2. LoopedWAM (fixed) at 1, 2, 3 loops with 2 steps. A collapse like the ablation model's is expected but
   unmeasured. If it does not collapse, Arm C has no gap to close and is dropped.
3. Rendering only at query steps (7x cheaper on server01) must reproduce item 1 within 1 point; otherwise render
   every step.
4. Determinism: the released evaluation reseeds the noise generator at every call, so a (case, budget, seed)
   episode is one deterministic run. Check that reruns are bitwise identical; reseed the environment per episode
   from (case, seed) instead of once per task; measure a chaos floor (same budget, noise perturbed by 1e-3) so
   that outcome flips caused by the budget can be told from flips caused by divergence.
5. Latency on an A6000 per budget, measured in isolation; profile of one query (image encoding, video expert,
   each action loop).

Stop and report if item 1 is off by more than 3 points.

## Arm C (Q3): closed-form rewrites for fewer loops

Everything at 2 steps, against the fixed model's own (4,2) setting. Calibration states come from the training
demonstrations or from initial states that are not among the 50 evaluated per task (LIBERO has no held-out tasks,
and with fixed noise the 4-loop evaluation rollouts would otherwise be both calibration and test). No gradients.

| Row | Edit | Status |
|---|---|---|
| B1 scalar | a gain on the core's residual updates and a shift of the noise-level input, chosen by grid on the offline error | baseline (WAMachine's residual scale, Skip-Tuning, the gain edit of 2611.38273) |
| B2 ridge + last loop | ridge map from the state after the first loop to the state before the last loop, then one native loop | baseline (One-Loop Inference) |
| B3 block replacement | least-squares map for the skipped loops folded into the down-projection of the last core block, used only when running k loops | baseline (ReplaceMe) |
| B4 distilled | the released elastic student | trained reference |
| B5 random | update of equal rank and norm | control |
| **C1 tied rank-r rewrite** | one rank-r update of the tied core, solved in closed form over calibration states of several loop counts at once, so that the same weights serve k = 1, 2 and 4 | ours |
| **C2 rank rewrite from the earlier projects** | the rank-1 / rank-k procedure of jev-rewrite and Unifiedmodel-Rewrite with the offline action error as objective | ours |

Procedure: choose rank and hyperparameters on the offline error only (error of the edited k-loop action chunk
against the 4-loop chunk, relative to the policy's variation across noise draws); freeze **one** edit per row;
then run each frozen edit once in closed loop (LIBERO, 2,000 episodes, k = 1, 2, 4). Stage 0's unedited rows
calibrate how offline error maps to success. Report the share of the gap to the model's own 4-loop score that
each edit closes, with a paired interval; the student's share is reported against its own 4-loop score, since the
two models differ in weights, step conditioning and text embedding.

What would make this a contribution, stated before running it: (1) one tied edit helps every loop count without
hurting four loops; (2) at two loops its interval overlaps the distilled student's share of gap closed; (3) it
beats B1-B3 and B5; (4) the saving is reported in GPU-hours against the distillation run (from the released
training recipe, or measured). If only per-loop-count maps work (B2, B3), the result is a replication of known
recipes on a WAM and is reported as such.

Cost: one A6000; collapsed rows run most episodes to the step limit, about 2-4 h each.

## Arm A (Q1): how much could any per-state or per-episode decider gain?

Headroom is defined **at matched compute**: for each fixed budget b, the success of an oracle allocation whose
mean latency equals b's, minus b's success. (If success only rises with budget, an oracle cannot beat the largest
budget, but it can match it at lower mean cost.)

1. **Offline map.** On states from LIBERO-Plus rollouts, compute the action chunk under each budget with the same
   noise; record where the cheap budget's deviation exceeds the noise-redraw variation. Output: the share of
   states that "need" more than (1,2), by shift type and task phase.
2. **Closed loop.** A stratified LIBERO-Plus subset (7 shift types x 300 cases = 2,100, set aside from all later
   tests), budgets (1,2), (2,2), (4,2), (4,10), two seeds each: 16,800 episodes. A paired difference between two
   budgets then has a standard error of 0.5-0.9 points (the reviewer's simulation), so a 2-point gap is detectable.
   - **Primary, fixed in advance:** best budget per shift type, chosen on one seed and scored on the other
     (cross-fitted; choosing and scoring on the same data is biased by 0.6-1.1 points under the null).
   - Whether cases differ in the budget they need: the covariance between the seed-1 and seed-2 paired
     differences across cases (an unbiased test of case-by-budget variance; picking a best budget per case from
     one binary outcome has almost no power).
   - Per-query effects: restore saved MuJoCo states at sampled queries and branch over budgets, 20-50 branches
     per state class. (Inverse-propensity labels from randomized budgets would need far more episodes: one query's
     effect is about 0.1 point against a standard error near 1.75 points at 4,200 episodes.)
   - An interaction test (budget x shift type), then Holm correction over the secondary numbers.
3. The same on RoboCasa-GR1 with one and two loops if LIBERO-Plus shows nothing: there one loop loses 4-8 points.

Precedent: in a latent world model an oracle depth per step cuts rollout error by 10-37%, yet no trained router
captures it (2607.10203, read at abstract level). A headroom alone is therefore not enough; the primary number is
one a decider could act on (shift type).

**Gate G-A.** Build deciders only if the primary headroom is at least 2 points with a paired 95% interval
excluding 0. If not: write it up as "one fixed budget suffices for elastic looped WAMs" and move Q1 to a model
with expensive loops: the 3B Looped-WAM (public for RoboTwin only), FlowWAM's 25 + 50 steps, LingBot-VA or Cosmos
Policy planning. There a local decision model (tens of ms) or even a 0.3-0.7 s call can pay.

Cost: about 4 h of simulator time with 20 processes, and about 0.6 million policy queries, 10-23 h on one A6000
if unbatched (estimate; A6000 latency is unmeasured). Plan one day with a batched policy server.

## Arm B (Q1 and Q2): deciders, only after G-A

All compared at matched compute, counted per query and pooled over episodes (a per-episode decider gives large
budgets to long failing episodes, so matching choice frequencies alone does not match compute). Latency is timed
in isolation and includes the decider.

| Group | Decider |
|---|---|
| Fixed | every single budget (the Pareto line) |
| Placebo | random budgets tuned to the same pooled compute as each decider; periodic schedule |
| Label oracle | the true shift type and difficulty level of each case (upper bound for any shift recognizer) |
| Cheap signals | image statistics (brightness, blur, shift against a reference frame); disagreement between noise redraws; change between successive loops; velocity similarity to the previous query |
| Internal, trained | linear gate on the action hidden state (Looped-WAM's design); probe on policy features (SGE) |
| External, zero-shot | an open decision model run locally (0.8B-9B, one A6000) on the two camera frames and the instruction, asked a typed question (shift type; "does this phase need precise contact?"); Jev through its API if a key is provided; GPT-6 Astra as a reference |
| External, trained | a linear head on the open judge's features, trained on Arm A's cases; tested on other base tasks and on held-out shift types |

Decision frequency: once per episode and once per phase (every m queries). Per-query external calls are reported
only as an upper bound with the call cost removed.

Q2 inside this arm: run the video expert with fewer loops and fill the missing K/V (a) by late alignment, (b) by
the closed-form map from Arm C, (c) by reusing the previous query's K/V where the frame changed little. Kept only
if Stage 0 shows the video expert is a large share of the 19.8 ms floor.

Claims and margins, fixed in advance: a decider "works" if it beats its placebo and the best fixed budget at equal
or lower pooled latency with a paired 95% interval excluding 0. Final rows use the LIBERO-Plus cases not used in
Arm A (about 7,900), split by base task from any training data; non-inferiority margin 2 points (the interval
half-width there is 1-1.8 points); results by shift type.

## Driving extension (hand-off code in `driving/`)

LoopDrive on NAVSIM v2 navhard at 8 / 10 / 12 / 15 encoder loops. The planner is deterministic and scenes are single
shots, so the hindsight headroom of a per-scene loop count costs four passes over 5,912 scenes. Then: can a judge
looking at the front camera pick the scenes that need more loops better than a placebo? This tests ranking of
long-tail scenes; it is not a latency claim. The official score couples scenes inside 225 groups, so loop counts
are chosen per group and the sample is small. The code is written for a collaborator to run (user's decision,
2026-12-09); its analysis part is tested on synthetic data, its data-facing scripts are not run. With LoopDrive
the data is about 41 GB, not the 168 GB estimated earlier for SimWAM (which also reads the test-split cameras).

## Risks

1. Q1 headroom may be near zero on elastic models (the table above). Handled by gate G-A and by putting Q3 first.
2. Zero-shot judges may not beat a placebo: the one direct test of Jev as a controller was negative. The trained
   head on judge features and the internal probes are the fallback, and the placebo is in every table.
3. Closed-form maps may fix hidden states but not actions; the gate is on action error, not hidden-state error.
4. The released fixed checkpoint may not collapse at fewer loops, or only per-loop-count maps may work; either
   leaves Arm C without a new result (see its criteria).
5. LIBERO-Plus and LoopDrive carry no licence file; use is internal research only.

## Needs the user's approval

| Item | Size or cost |
|---|---|
| LoopedWAM + LoopedWAM-E checkpoints (LIBERO, RoboCasa-GR1), Wan2.1 VAE and text encoder, LIBERO-Plus assets | about 28 GB on disk1 |
| LIBERO demonstrations for Arm C calibration (size not checked yet) | to be stated before download |
| RoboCasa-GR1 assets and environments (only if Arm A reaches step 3) | about 21 GB incl. environments |
| GPUs: one or two A6000 on server01 (not cards 0, 2), about 80 CPU cores for simulators; server03 two cards for RoboCasa-GR1 only | - |
| Jev API key (optional): about US$0.00005 per two-frame decision, under US$5 for the whole plan | key needed |
| GPT-6 Astra with the Unifiedmodel-Rewrite key (optional reference rows) | cap US$20 |
| Driving extension (run by a collaborator) | about 41 GB with LoopDrive |
