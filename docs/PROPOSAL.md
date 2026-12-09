# Proposal: who should set the loop budget of a looped flow world action model (draft of 2026-12-09)

Nothing below has been run. Numbers are from the papers and notes cited in `docs/SURVEY.md`; expectations are
marked as such.

## Summary

| Question | Verdict from the literature | Proposed test | Expected value |
|---|---|---|---|
| **Q3** gradient-free rewrite so that a looped WAM tolerates fewer loops | open; every existing repair is trained | Arm C: closed-form low-rank rewrites of LoopedWAM's *fixed* checkpoint, which collapses to 12.3% / 55.6% at 1 / 2 loops, against the trained elastic checkpoint (93.7 / 93.8) | **run first**: cheapest, clean baseline numbers, no close prior work |
| **Q1** a System-One model decides the loop count | internal gates are crowded and gain 1-3 points; an external decision model as the decider is untested on WAMs | Arm A measures the headroom; Arm B (deciders) runs only if Arm A passes its gate | uncertain; a negative result is likely on compact models and is still reportable |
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
steps)` takes the budget per call; `rollout(sample, schedule, noise)` takes a per-step schedule; the elastic
checkpoint contains the frozen fixed teacher, and `velocity(..., teacher=True, loops=k)` runs that teacher with
fewer loops. One checkpoint thus gives the collapsing baseline (Q3), the trained reference, and per-state budgets
(Q1). Simulators: LIBERO and LIBERO-Plus on server01 CPUs with the policy on one A6000; RoboCasa-GR1 on server03.

## Stage 0: reproduce (about 2 days after downloads)

1. LIBERO, 4 suites x 500 episodes, at (1,2), (2,2), (4,10) with the elastic student: expect 95-96.
2. Fixed teacher at 1, 2, 4 loops: expect about 12 / 56 / 96.
3. Check that rendering only at query steps (7x cheaper on server01) reproduces item 1 within 1 point; otherwise
   render every step.
4. Profile one query on an A6000: image encoding, video expert, each action loop.

Stop and report if item 1 or 2 is off by more than 3 points.

## Arm C (Q3): closed-form rewrites for fewer loops

Calibration data: a few thousand states from the teacher's own 4-loop rollouts on the training tasks (inputs,
noise, hidden states after each loop, final velocity). Held-out tasks for selection. No gradients anywhere.

| Variant | Edit | Size |
|---|---|---|
| C1 loop-output map | ridge map from the core output after k loops to the output after 4 loops, per noise-level bucket, truncated to rank r in {4, 16, 64}; applied before the coda | r x 2d per bucket |
| C2 weight rewrite | the same least-squares target folded into the down-projection of the last core block (ReplaceMe-style), as a rank-r update; tested both applied at every loop (weights stay tied) and only when running k loops | rank r |
| C3 scalar edits | a gain on the core's residual updates and a shift of the noise-level input, chosen by grid on the offline error | 1-2 numbers |
| C4 | the rank-rewrite procedure from the Unifiedmodel-Rewrite project, with the offline error as its objective | as there |

Controls: unedited teacher; random update of equal rank and norm; the elastic student (trained reference);
optionally a LoRA of equal rank trained for one GPU-hour.

Measures, in order:
1. Offline: error of the edited k-loop action chunk against the 4-loop chunk on held-out states, relative to the
   policy's own variation across noise draws (CliffStop's criterion).
2. Closed loop: LIBERO, 2,000 episodes per row, k = 1 and 2, paired seeds.

Gates: continue to closed loop only if the best edit halves the offline error at k = 2 and beats the random
control. Success: at least 85% at two loops (from 55.6) without gradients; one loop is a stretch goal. If the edit
that helps k loops breaks 4-loop operation, report the per-budget version and say so.

Cost: one A6000 for hours; the closed-loop rows are about 1-2 h each with 20 simulator processes.

## Arm A (Q1): how much could any per-state or per-episode decider gain?

1. **Offline map.** On states from LIBERO-Plus rollouts, compute the action chunk under each budget with the same
   noise; record where the cheap budget's deviation exceeds the noise-redraw variation. Output: the share of
   states that "need" more than (1,2), by shift type and task phase.
2. **Closed loop.** A stratified LIBERO-Plus subset (7 shift types x 300 cases = 2,100), budgets (1,2), (2,2),
   (4,2), (4,10), two seeds each (16,800 episodes, about 4 h of simulator time with 20 processes per the server01
   measurements). Three headroom numbers against the best single budget:
   - best budget per shift type (what a judge that only recognizes the shift type could gain);
   - best budget per case, chosen on seed 1 and scored on seed 2 (removes selection on noise);
   - per-query effects from rollouts with randomized budgets and inverse-propensity labels (the SGE recipe).
3. The same on RoboCasa-GR1 with (1,2) and (2,2) if LIBERO-Plus shows nothing: there one loop loses 8 points.

**Gate G-A.** Build deciders only if some headroom number is at least 2 points over the best fixed budget with a
paired 95% interval excluding 0, or if the best budget differs between shift types by at least 3 points. If not:
write it up as "one fixed budget suffices for elastic looped WAMs" and move Q1 to a model with expensive loops
(FlowWAM's 25 + 50 steps, LingBot-VA, Cosmos Policy planning), where a 0.3-0.7 s call can pay.

## Arm B (Q1 and Q2): deciders, only after G-A

All compared at matched mean compute, with wall-clock that includes the decider.

| Group | Decider |
|---|---|
| Fixed | every single budget (the Pareto line) |
| Placebo | random budgets with the same frequencies as each decider; periodic schedule |
| Internal, free | change between successive loops; velocity similarity to the previous query |
| Internal, trained | linear gate on the action hidden state (Looped-WAM's design); ridge probe with inverse-propensity labels (SGE) |
| External, zero-shot | an open decision model run locally (0.8B-9B, one A6000) on the two camera frames and the instruction, asked a typed question (shift type; "does this phase need precise contact?"); Jev through its API if a key is provided; GPT-6 Astra as a reference |
| External, trained | a linear head on the open judge's features, trained on Arm A's measured effects; tested on held-out tasks and held-out shift types |

Decision frequency: once per episode and once per phase (every m queries). Per-query external calls are reported
only as an upper bound with the call cost removed.

Q2 inside this arm: run the video expert with fewer loops and fill the missing K/V (a) by late alignment, (b) by
the closed-form map from Arm C, (c) by reusing the previous query's K/V where the frame changed little. This is
kept only if Stage 0 shows the video expert is a large share of the 19.8 ms floor.

Claims and margins, fixed in advance: a decider "works" if it beats its own placebo and the best fixed budget at
equal or lower mean latency by a paired 95% interval excluding 0; non-inferiority margin 1 point; results by
shift type; evaluation on the full 10,030 LIBERO-Plus cases for the final rows only.

## Driving extension (optional, after the robotics result)

LoopDrive on NAVSIM navhard at 8 / 10 / 12 / 15 encoder loops. The planner is deterministic and scenes are single
shots, so the per-scene oracle headroom costs four passes over 5,912 scenes. Then: can a judge looking at the front
camera rank scenes by needed depth, and does it give the hazard version of a ReactNAV pair more loops than the
original? This tests ranking of long-tail scenes; it is not a latency claim. Needs about 168 GB of downloads.

## Risks

1. Q1 headroom may be near zero on elastic models (the table above). Handled by gate G-A and by putting Q3 first.
2. Zero-shot judges may not beat a placebo: the one direct test of Jev as a controller was negative. The trained
   head on judge features and the internal probes are the fallback, and the placebo is in every table.
3. Closed-form maps may fix hidden states but not actions; the gate is on action error, not hidden-state error.
4. The fixed checkpoint's collapse numbers are the paper's; Stage 0 checks them here.
5. LIBERO-Plus and LoopDrive carry no licence file; use is internal research only.

## Needs the user's approval

| Item | Size or cost |
|---|---|
| LoopedWAM + LoopedWAM-E checkpoints (LIBERO, RoboCasa-GR1), Wan2.1 VAE and text encoder, LIBERO-Plus assets | about 28 GB on disk1 |
| RoboCasa-GR1 assets and environments (only if Arm A reaches step 3) | about 21 GB incl. environments |
| GPUs: one or two A6000 on server01 (not cards 0, 2), about 80 CPU cores for simulators; server03 two cards for RoboCasa-GR1 only | - |
| Jev API key (optional): about US$0.00005 per two-frame decision, under US$5 for the whole plan | key needed |
| GPT-6 Astra with the Unifiedmodel-Rewrite key (optional reference rows) | cap US$20 |
| Driving extension | about 168 GB |
