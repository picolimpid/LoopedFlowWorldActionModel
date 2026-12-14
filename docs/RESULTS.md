# Results

**In short (2026-12-14).**

1. *How many loops does a state need?* On LoopedWAM-E there is nothing to decide: budgets differ by 2 points on
   LIBERO, and on perturbed LIBERO-Plus cases a per-case choice made on one noise seed and scored on another is no
   better than one fixed budget (section 2). Offline on the fixed model a small decider does predict the cost of
   fewer loops, and buys 9-26% of action error at equal compute (section 4).
2. *Can a loop be skipped where its keys/values are mostly reused?* K/V similarity is a weak signal. What matters is
   **which** loops are kept: the fixed LoopedWAM with 2 loops that read video loops 2 and 3 (not the last two) and a
   scalar gain of 1.75 on the core's update reaches 95.4% on LIBERO, against 95.6% with 4 loops and 59.5% with the
   default 2 loops, with no weight changed (sections 3.3 and 4).
3. *Can gradient-free rewrites make the model tolerate fewer loops?* Yes where the loop budget is really short: with
   1 loop, one closed-form change of the tied feed-forward matrix gives 91.9% (unedited 13.4%; alignment + gain
   69.1%; 91.25% on all 2,000 episodes, 4.4 points below 4 loops). With 2 loops the rewrites recover to 91-95% but do not beat alignment + gain (section 3.3). An editor
   LLM (three sessions, US$8.41) finds edits that pass the pre-set rule and is behind or level with the scripted fit.

4. *FlowWAM (no loops; 25 video + 50 action denoising steps per query)* keeps its RoboTwin success rate with no
   video denoising and 10 action steps: 92.5% against 90.5% on 10 tasks x 20 episodes, at 0.50 s instead of 4.16 s
   per query. On 8 harder tasks one video step is level with the released setting (71.1 against 69.6 on 280
   episodes); no video denoising loses 18 points on two tasks and gains 22 on a third. In randomized scenes
   (10 tasks x 50 episodes) every reduced setting is 2 to 4 points below the released one (92.2; 1 + 10 gives
   88.6, 1 + 50 gives 90.4): 10 instead of 50 action steps cost 2.3 points (se 1.2), and one video step loses
   only on one task (section 6).
5. *Under perturbation every reduced loop budget costs success* (1,400 LIBERO-Plus cases: 1 / 2 / 3 loops are 9.5 /
   4.5 / 2.1 points below 4 loops), and no decider recovers it: a budget per perturbation category, per episode or
   per query (a kernel decider on the action tokens) is level with or below a random choice at the same share of
   cheap queries. A fixed schedule does better than a fixed budget: the 1-loop rewrite on every other query and 4
   loops on the rest is 1.2 points (se 1.0) below 4 loops at 17% less time per query, 3.3 points above 2 loops.
   On standard LIBERO the same schedule is level with a fixed 2 loops (94.7 against 94.6; 4 loops 95.65)
   (section 7).
6. *The video branch can drop one of its 4 loops, and more executed actions per query beat every loop
   reduction* (section 8). With 4 action loops, 3 video loops lose nothing (LIBERO +0.65, se 0.79; LIBERO-Plus
   -0.21, se 0.98) for 6% of the time per query; with fewer action loops they cost 1 to 2 points under
   perturbation, and 2 video loops cost 8 to 16. Executing 15 instead of 10 actions per query removes a third of
   the model time at no measurable loss, 20 remove half at -0.5 (LIBERO) and -1.1 (LIBERO-Plus); 25 break. On top
   of 20 executed actions every reduced budget loses about three times as much as before, so the two savings do
   not add. Fewer loops remain a way to shorten one query, which these static benchmarks do not reward.

All numbers except section 6 are from this repository's code on the released LoopedWAM checkpoints (LIBERO). "Fixed" is LoopedWAM
(trained with 4 loops of the weight-tied core); "elastic" is LoopedWAM-E (trained to run with 1-4 loops). A budget is
written (k, N): k core loops of the action pass, N denoising steps. Success rates are in percent. Unless a row says
otherwise: server03 (RTX PRO 6000, EGL rendering at every simulator step), the benchmark's own initial states, the
released policy's fixed noise seed, 10 of 32 predicted actions executed per query.

What k changes: the video branch always runs its 4 loops once per observation and its keys/values are cached; k is the
number of core loops of the action pass, which runs once per denoising step and reads the cache of the last k video
loops ("late alignment").

## 1. Stage 0: the testbed reproduces, and where it breaks

| Model | (k, N) | Episodes | Spatial | Object | Goal | LIBERO-10 | Average |
|---|---|---|---|---|---|---|---|
| fixed | (4, 2) | 2,000 | 96.4 | 99.6 | 96.0 | 90.6 | **95.65** |
| fixed | (3, 2) | 2,000 | 95.8 | 97.6 | 95.2 | 82.4 | 92.75 |
| fixed | (2, 2) | 2,000 | 74.0 | 79.2 | 56.8 | 32.8 | 60.70 |
| fixed | (1, 2) | 800 | 21.5 | 18.0 | 14.0 | 0.0 | 13.38 |
| elastic | (4, 10) | 2,000 | 98.0 | 99.4 | 98.0 | 88.6 | 96.00 |
| elastic | (4, 2) | 2,000 | 97.4 | 98.8 | 97.4 | 90.0 | 95.90 |
| elastic | (2, 2) | 2,000 | 98.6 | 98.6 | 97.4 | 89.4 | 96.00 |
| elastic | (1, 2) | 2,000 | 95.8 | 98.2 | 95.6 | 86.2 | 93.95 |
| fixed | (4, 10) | 2,000 | 97.4 | 99.2 | 96.6 | 91.2 | 96.10 |
| fixed | (2, 10) | 400 | 72.0 | 78.0 | 60.0 | 44.0 | 63.50 |

- Published: fixed (4, 2) 95.3, fixed (4, 10) 96.1, elastic (1, 2) 95.2. Our rows agree within about one point
  (elastic (1, 2): 93.95 here with every-step rendering, 95.7 with rendering at query time).
- The same policies on server01 (OSMesa, rendering only at query time) give elastic (2, 2) 96.2, elastic (1, 2) 95.7,
  fixed (3, 2) 93.75, (2, 2) 61.5, (1, 2) 11.5 (400 episodes for the fixed rows): the two rendering set-ups agree.
- More denoising steps do not repair missing loops: fixed (2, 10) gives 63.5 against 60.7 for (2, 2).
- The elastic model loses 2 points from 4 loops to 1; the fixed model, never trained with fewer loops, loses 3 points
  at 3 loops, 35 at 2 and 82 at 1. The fixed model is therefore the testbed for question 3 (rewrites), and the
  elastic model for questions 1 and 2 (how many loops does a state need).

## 2. Question 1: is there anything for a decider to gain? (Arm A)

280 LIBERO-Plus cases (7 perturbation categories x 40, one episode per case), the elastic model, two noise seeds per
row. A decider that picks a budget per case can at best reach the per-case best row, but the best row *within one
seed* also counts lucky draws, so the choice is made on one seed and scored on the other.

| Row | Seed A | Seed B |
|---|---|---|
| elastic (1, 2) | 64.3 | 60.7 |
| elastic (2, 2) | 67.1 | 66.8 |
| elastic (4, 10) | 63.9 | 63.9 |
| best row per case within the seed | 77.5 | 74.6 |
| best row chosen on the other seed | 66.1 | 63.9 |

(fixed (4, 2) and fixed (4, 10) both give 65.4 on these cases; elastic (4, 2) 63.9.)

- The apparent headroom of 8-10 points is noise: a choice made on one seed and scored on the other is no better than
  always running (2, 2) (63.9 against 66.8, and 66.1 against 67.1).
- Of the 72 cases where (2, 2) fails on both seeds, (1, 2) succeeds on both in 1 and (4, 10) in 2. Failures under
  perturbation are not failures of too little computation.
- Gate G-A of the proposal (at least 2 points of headroom a decider could act on) fails, so no decider was trained (Arm B).
  Limits: the choice is per episode, not per query; three budgets; 280 cases.

## 3. Question 3: gradient-free rewrites for fewer loops (Arm C)

The fixed model run with 2 loops instead of 4. Every edit is computed from forward passes and linear algebra on 3,162
saved observations (200 episodes from new initial states, none of the benchmark's evaluation states); no gradient
step. Offline metric: `mae`, the mean absolute difference between the edited 2-loop action chunk and the unedited
4-loop chunk over the 10 executed actions (normalized units, same noise); `grip`, agreement of the gripper command.
Two 4-loop chunks from different noise differ by 0.009.

Edits:

- **gain** (B1): the core's total update times one scalar (2.0 for 2 loops). The reference every edit must beat.
- **B2 / B3**: a ridge map (a new 512 x 512 matrix beside the model) before the last loop / after the core.
- **C1**: one change of the last feed-forward matrix of the weight-tied core, active in every loop; full matrix, rank
  16, rank 1, bias only. `C1 k1234` is one edit fitted for 1, 2, 3 and 4 loops at once.
- **B5**: a random matrix of C1's rank and norm in the same place.
- **Astra session**: an editor LLM (gpt-6.2-astra) in the rewrite lab (`docs/REWRITE_LAB.md`, the protocol of
  jev-rewrite and trading-agent-self-write): 39 turns, 21 code runs, 122,586 record-forwards, US$2.32. It submitted
  a change of the self-attention and feed-forward gates of the 6 core blocks (`blocks.3-8.modulation`) plus a ridge
  correction of the output head: 22,016 numbers, against 1.05 million for C1 full.

### 3.1 Offline, on records no edit has seen (report split: 1,293 LIBERO records; guard: 5,629 perturbed LIBERO-Plus records)

| Edit | mae | vs original (se) | vs gain (se) | grip | mae, other noise seed | guard mae | Pass rule |
|---|---|---|---|---|---|---|---|
| original, 2 loops | 0.0964 | | | 0.940 | 0.0970 | 0.1061 | |
| gain 2.0 | 0.0662 | -0.0302 (0.0020) | | 0.938 | 0.0666 | 0.0890 | |
| Astra session | 0.0485 | -0.0479 (0.0013) | -0.0177 (0.0014) | 0.962 | 0.0500 | 0.0761 | pass |
| C1 rank 16 | 0.0456 | -0.0508 (0.0013) | -0.0206 (0.0021) | 0.974 | 0.0471 | 0.0733 | pass |
| C1 k1234 | 0.0392 | -0.0572 (0.0015) | -0.0270 (0.0023) | 0.979 | 0.0436 | 0.0716 | pass |
| C1 full | 0.0386 | -0.0578 (0.0015) | -0.0276 (0.0021) | 0.978 | 0.0405 | 0.0691 | pass |
| B3 end map, rank 16 | 0.0428 | -0.0535 (0.0014) | -0.0234 (0.0021) | 0.973 | 0.0468 | 0.0720 | pass |
| B3 end map | 0.0385 | -0.0579 (0.0015) | -0.0277 (0.0020) | 0.974 | 0.0476 | 0.0698 | pass |
| B2 one-loop map | 0.0337 | -0.0627 (0.0030) | -0.0325 (0.0029) | 0.976 | 0.0459 | 0.0539 | pass |

Pass rule (fixed before the session): better than the original by 2 se, better than gain by 2 se, grip not worse by 1
se, and not worse than the original on the perturbed guard records. On the select split C1 rank 1, C1 bias-only and
B5 random failed it (`results/armc/judge/select_k2.json`). Standard errors are clustered by episode.

- Under another noise seed the rewrites fitted for 2 loops (C1 full, C1 rank 16, Astra) keep 95% of their advantage
  over gain; the external maps (B2, B3) keep two thirds. The maps partly fit the one noise draw the policy uses.
- Under perturbation the edits keep about two thirds of their gain over the original (B2: five sixths).

### 3.2 The same on the better alignment (2 executed loops read video loops 2 and 3; see section 4)

Reference: the unchanged weights on this alignment, and gain 1.75 on it. Same records as 3.1.

| Edit | mae | vs original (se) | vs gain (se) | grip | mae, other noise seed | guard mae | guard vs gain (se) | Pass rule |
|---|---|---|---|---|---|---|---|---|
| original, loops 2 3 | 0.0695 | | | 0.979 | 0.0702 | 0.0729 | | |
| gain 1.75 | 0.0397 | -0.0298 (0.0009) | | 0.981 | 0.0405 | 0.0500 | | |
| Astra session b | 0.0322 | -0.0373 (0.0011) | -0.0075 (0.0006) | 0.982 | 0.0339 | 0.0493 | -0.0007 (0.0008) | pass |
| C1 rank 16 | 0.0331 | -0.0364 (0.0009) | -0.0066 (0.0005) | 0.983 | 0.0332 | 0.0450 | -0.0050 (0.0008) | pass |
| C1 full | 0.0309 | -0.0386 (0.0009) | -0.0089 (0.0005) | 0.985 | 0.0310 | 0.0435 | -0.0065 (0.0009) | pass |
| B3 end map | 0.0228 | -0.0467 (0.0010) | -0.0169 (0.0007) | 0.987 | 0.0248 | 0.0392 | -0.0109 (0.0011) | pass |

- The alignment alone (0.0695) is close to the default alignment with gain (0.0662), and alignment with gain
  (0.0397) equals C1 full on the default alignment (0.0386): offline, what the rewrites of 3.1 bought is available
  from two integers and one scalar, without touching a weight.
- Rewrites still add to it: C1 full lowers the error by a further 0.0089 (0.0005), an added matrix (B3) by 0.0169.
- Astra session b (40 turns, US$2.85) changed the last feed-forward matrix of the last coda block by a rank-7 term
  and refitted the head. It matches C1 on unperturbed records and gains nothing over alignment + gain on perturbed
  ones; the scripted C1 keeps most of its advantage there.

### 3.3 Closed loop (LIBERO, the first 20 official initial states of each of the 40 tasks: 800 episodes per row)

Every row is the fixed model at 2 denoising steps. The last column is the paired difference to the unedited 4-loop
model on the same 800 initial states, standard error clustered by task.

**2 loops, default alignment (video loops 3 and 4)**

| Row | Spatial | Object | Goal | LIBERO-10 | Average | vs 4 loops (se) |
|---|---|---|---|---|---|---|
| 4 loops, unedited | 96.5 | 99.0 | 95.0 | 92.0 | **95.62** |  |
| 2 loops, unedited | 73.5 | 79.0 | 58.5 | 27.0 | **59.50** | -36.12 (4.61) |
| B5 random matrix | 38.0 | 70.5 | 49.0 | 8.0 | **41.38** | -54.25 (4.99) |
| C1 rank 1 | 69.5 | 68.5 | 58.0 | 21.5 | **54.38** | -41.25 (4.84) |
| C1 bias only | 64.0 | 78.0 | 60.0 | 26.5 | **57.12** | -38.50 (4.50) |
| gain 2.0 | 71.5 | 93.5 | 74.5 | 56.5 | **74.00** | -21.62 (4.00) |
| Astra session a | 90.0 | 97.5 | 83.5 | 76.0 | **86.75** | -8.88 (3.09) |
| C1 rank 16 | 94.5 | 98.0 | 89.0 | 71.0 | **88.12** | -7.50 (1.93) |
| B2 one-loop map | 92.0 | 96.0 | 95.5 | 75.0 | **89.62** | -6.00 (1.96) |
| C1 full | 96.5 | 99.0 | 90.0 | 78.5 | **91.00** | -4.62 (1.59) |
| B3 end map, rank 16 | 95.5 | 99.0 | 89.5 | 81.5 | **91.38** | -4.25 (1.73) |
| C1 k1234 | 98.5 | 98.5 | 91.0 | 80.0 | **92.00** | -3.62 (1.65) |
| B3 end map | 96.0 | 98.5 | 92.5 | 84.5 | **92.88** | -2.75 (1.53) |

**2 loops, other alignments**

| Row | Spatial | Object | Goal | LIBERO-10 | Average | vs 4 loops (se) |
|---|---|---|---|---|---|---|
| video loops 2 3, nothing else | 89.0 | 94.5 | 86.0 | 78.5 | **87.00** | -8.62 (2.03) |
| video loops 2 3 + C1 full | 94.5 | 98.0 | 96.0 | 85.0 | **93.38** | -2.25 (1.15) |
| video loops 2 3 + Astra session b | 95.5 | 98.5 | 93.0 | 87.0 | **93.50** | -2.12 (1.09) |
| video loops 2 4 + gain 1.5 | 94.5 | 98.5 | 94.5 | 87.0 | **93.62** | -2.00 (1.25) |
| video loops 2 3 + B3 end map | 95.0 | 99.0 | 94.5 | 92.5 | **95.25** | -0.38 (0.87) |
| video loops 2 3 + gain 1.75 | 98.0 | 99.5 | 93.0 | 91.0 | **95.38** | -0.25 (1.31) |

**1 loop**

| Row | Spatial | Object | Goal | LIBERO-10 | Average | vs 4 loops (se) |
|---|---|---|---|---|---|---|
| 1 loop, unedited (video loop 4) | 21.5 | 18.0 | 14.0 | 0.0 | **13.38** | -82.25 (3.32) |
| video loop 2 + gain 3.0 | 81.5 | 70.0 | 76.0 | 49.0 | **69.12** | -26.50 (4.33) |
| C1 k1234 | 76.0 | 91.5 | 70.5 | 40.5 | **69.62** | -26.00 (3.96) |
| B2 one-loop map | 78.5 | 87.0 | 71.5 | 58.5 | **73.88** | -21.75 (3.18) |
| B3 end map | 78.5 | 94.5 | 77.0 | 60.0 | **77.50** | -18.12 (3.23) |
| C1 full | 88.5 | 97.0 | 75.0 | 69.0 | **82.38** | -13.25 (3.07) |
| video loop 2 + B3 end map | 91.0 | 98.5 | 89.5 | 85.0 | **91.00** | -4.62 (1.60) |
| video loop 2 + C1 full | 94.0 | 98.0 | 90.0 | 85.5 | **91.88** | -3.75 (1.35) |

**3 and 4 loops**

| Row | Spatial | Object | Goal | LIBERO-10 | Average | vs 4 loops (se) |
|---|---|---|---|---|---|---|
| 3 loops, unedited (video loops 2 3 4) | 96.0 | 97.0 | 96.0 | 83.0 | **93.00** | -2.62 (1.39) |
| 3 loops, C1 k1234 | 96.5 | 98.0 | 96.0 | 85.5 | **94.00** | -1.62 (1.08) |
| 3 loops, video loops 1 2 3 | 93.5 | 99.5 | 96.5 | 87.5 | **94.25** | -1.38 (1.41) |
| 4 loops, C1 k1234 | 94.0 | 99.0 | 95.5 | 82.5 | **92.75** | -2.88 (1.46) |

- **The collapse of the fixed model at 2 loops is a matter of alignment and scale, not of weights.** Reading video
  loops 2 and 3 instead of 3 and 4 and multiplying the core's update by 1.75 gives 95.4, against 95.6 for 4 loops
  on the same episodes (difference -0.25, se 1.31). No parameter is changed; the gain was chosen offline on other
  episodes. Each half alone is not enough: alignment alone 87.0, gain alone (default alignment) 74.0.
- **At 2 loops no rewrite beats that baseline in closed loop.** On the better alignment, C1 full gives 93.4 and the
  Astra edit 93.5, both below alignment + gain although their offline error is lower (0.031-0.032 against 0.040);
  the end map (an added matrix) gives 95.3. Offline mae ranks edits correctly at large differences and not at
  small ones.
- **At 1 loop the rewrites are needed and they work.** Alignment + gain reaches 69.1; one change of the tied
  feed-forward matrix on the better alignment (C1 full, video loop 2) reaches **91.9** with a single core loop,
  against 13.4 unedited and 82.4 for the same edit on the default alignment.
- On the default alignment, where the experiment started, the order is as predicted offline: random and rank-1
  changes hurt, gain recovers two fifths of the loss, C1 full and the end map recover to 91-93.
- The editor LLM passes the rule in all three sessions. In closed loop it is behind the scripted C1 fitted on the
  same data on the default alignment (86.8 against 91.0) and level with it on the better one (93.5 against 93.4).
  Its edits are much smaller (22 thousand numbers; a rank-7 term and the head).
- One edit for all loop counts (C1 k1234) costs 2.9 points at 4 loops: a fewer-loops rewrite is a separate set of
  weights, not a free upgrade.
- Three loops: video loops 1 2 3 give 94.3 against 93.0 for the default (difference +1.25, not significant at 800
  episodes).

### 3.4 Larger samples and perturbed cases

**All 2,000 official LIBERO episodes** (difference to the unedited 4-loop model, 95.65, on the same episodes):

| Row | Spatial | Object | Goal | LIBERO-10 | Average | vs 4 loops (se) |
|---|---|---|---|---|---|---|
| 2 loops, video loops 2 3 + gain 1.75 | 97.4 | 98.8 | 92.2 | 90.0 | **94.60** | -1.05 (1.17) |
| 1 loop, video loop 2 + C1 full | 94.4 | 98.6 | 87.0 | 85.0 | **91.25** | -4.40 (1.26) |

Two more rows on the 800 episodes of 3.3: the 1-loop Astra edit (video loop 2, head only) 85.12, -10.50 (3.24);
3 loops reading video loops 1 2 3 with gain 1.3 94.38, -1.25 (0.78).

**280 perturbed LIBERO-Plus cases** (the pilot set of section 2; one episode per case; fixed model, 2 steps):

| Row | Spatial | Object | Goal | LIBERO-10 | Average | vs 4 loops (se) |
|---|---|---|---|---|---|---|
| 4 loops, unedited | 74.3 | 75.7 | 62.9 | 48.6 | **65.36** | |
| 3 loops, unedited (video loops 2 3 4) | 64.3 | 65.7 | 61.4 | 32.9 | **56.07** | -9.29 (2.42) |
| 3 loops, video loops 1 2 3 | 72.9 | 74.3 | 55.7 | 40.0 | **60.71** | -4.64 (2.44) |
| 3 loops, video loops 1 2 3 + gain 1.3 | 75.7 | 75.7 | 67.1 | 48.6 | **66.79** | +1.43 (2.08) |
| 2 loops, unedited (video loops 3 4) | 48.6 | 45.7 | 20.0 | 11.4 | **31.43** | -33.93 (2.97) |
| 2 loops, Astra session a | 60.0 | 67.1 | 57.1 | 34.3 | **54.64** | -10.71 (2.55) |
| 2 loops, B3 end map | 61.4 | 67.1 | 57.1 | 35.7 | **55.36** | -10.00 (2.80) |
| 2 loops, C1 full | 70.0 | 80.0 | 57.1 | 31.4 | **59.64** | -5.71 (2.40) |
| 2 loops, video loops 2 3, nothing else | 61.4 | 58.6 | 44.3 | 35.7 | **50.00** | -15.36 (2.87) |
| 2 loops, video loops 2 3 + gain 1.75 | 70.0 | 67.1 | 52.9 | 47.1 | **59.29** | -6.07 (2.58) |
| 2 loops, video loops 2 3 + C1 full | 64.3 | 77.1 | 55.7 | 44.3 | **60.36** | -5.00 (2.61) |
| 2 loops, video loops 2 3 + B3 end map | 71.4 | 74.3 | 55.7 | 40.0 | **60.36** | -5.00 (2.19) |
| 2 loops, video loops 2 3 + Astra session b | 68.6 | 71.4 | 61.4 | 48.6 | **62.50** | -2.86 (2.31) |
| 1 loop, video loop 2 + C1 full | 68.6 | 71.4 | 44.3 | 40.0 | **56.07** | -9.29 (2.47) |
| 1 loop, video loop 2 + B3 end map | 68.6 | 65.7 | 51.4 | 37.1 | **55.71** | -9.64 (2.59) |

- The 2-loop result holds on 2,000 episodes: alignment + gain is 1.05 points (se 1.17) below 4 loops. The 1-loop
  rewrite is 4.4 points (se 1.26) below: a real loss, as on 800 episodes.
- Under perturbation every repaired budget is below 4 loops: the repaired 2-loop rows by 3-6 points, the 1-loop
  rewrites by 9-10. The repairs still matter: repaired 2 loops (59-62) beat unedited 3 loops (56.1), and 1 loop with
  one rewrite equals unedited 3 loops.
- With 280 cases the repaired 2-loop rows cannot be ranked (standard errors of 2.2-2.6 points).
- The alignment helps at 3 loops too: video loops 1 2 3 give 60.7 against 56.1 for the default, a paired
  difference of +4.64 (se 2.64).
- 3 loops with the alignment and one gain (video loops 1 2 3, gain 1.3) give 66.79, +1.43 (se 2.08) against
  4 loops on these 280 cases. **This did not hold on 420 other cases** (section 7: -6.67, se 1.97; -3.4 over all
  700): no reduced budget matches 4 loops under perturbation.
- **Time per query** (one observation, batch 1, card otherwise idle, RTX PRO 6000; `results/latency/`): observing
  (image encoding and the video pass with its 4 loops) takes 37 ms in every row; the action pass with 2 steps takes
  54 / 44 / 33 / 23 ms for 4 / 3 / 2 / 1 loops. A query is therefore 91 / 80 / 70 / 59 ms: 2 loops save 23% and
  1 loop 35%. With 10 steps the action pass is 270 / 216 / 163 / 110 ms and 2 loops save 35% of the query.

## 4. Question 2: skipping a loop, and which loop (`lwm.skip_signal`, offline)

The unedited fixed model is run with every subset of its 4 core loops (the r-th executed loop reads the video cache
of the r-th kept loop); the cost of a subset is its mae to the 4-loop chunk. 1,293 report records; se clustered by
episode. Full tables: `results/q2/skip.txt`, `results/q2/skip_decide.txt`, `results/q2/align_gain.txt`.

| Kept video loops | mae | | Kept | mae | | Kept | mae |
|---|---|---|---|---|---|---|---|
| 1 2 3 | 0.0375 (0.0008) | | 2 3 | 0.0695 (0.0017) | | 2 | 0.1218 (0.0020) |
| 1 2 4 | 0.0401 (0.0006) | | 2 4 | 0.0737 (0.0021) | | 3 | 0.1401 (0.0027) |
| 2 3 4 (default) | 0.0395 (0.0017) | | 1 3 | 0.0852 (0.0014) | | 1 | 0.1598 (0.0025) |
| 1 3 4 | 0.0459 (0.0007) | | 1 2 | 0.0881 (0.0014) | | 4 (default) | 0.1673 (0.0034) |
| | | | 1 4 | 0.0931 (0.0015) | | | |
| | | | 3 4 (default) | 0.0963 (0.0025) | | | |

- **Which loops are kept matters more than any signal.** "Late alignment" (read the last k video loops), the rule
  LoopedWAM-E is trained with, is the worst of all subsets for the fixed model at 1 and at 2 loops. Reading video
  loops 2 and 3 lowers the 2-loop cost by 0.0268 (0.0016), with no parameter changed.
- The ranking holds under perturbation (1,520 LIBERO-Plus records): 2 loops 0.0749 (loops 2, 3) against 0.1040
  (default), a difference of 0.0291 (0.0033); 3 loops 0.0384 (loops 1, 2, 3) against 0.0486 (default), a difference
  of 0.0102 (0.0036); 1 loop 0.1130 (loop 2) against 0.1535 (default).
- Alignment and gain add up. On the select split (613 records): default alignment 0.0912; default + gain 2.0 0.0593;
  loops 2, 3 0.0700; **loops 2, 3 + gain 1.75 0.0412**, with gripper agreement 0.975. That is the level of the Astra
  edit (0.0433) and of C1 rank 16 (0.0418) on the same records, from two integers and one scalar. The gain reference
  of the pass rule in section 3 used the default alignment and was therefore too weak; sessions `astra_k2_b` and
  `astra_k1_b` and the refit of C1 start from the better alignment.
- **Similarity of the cached keys/values says little about which loop can be skipped.** The video keys of loops 3
  and 4 are the most alike (cosine 0.953; values 0.874; loops 1 and 2: 0.756 and 0.483). On average, dropping loop 4
  costs 0.0375, loop 1 (the least like any other) 0.0395, loop 3 0.0401 and loop 2 0.0459: no ordering by
  similarity. Per record, the best single K/V similarity has a rank correlation of 0.06-0.10 with the cost of
  skipping a given loop, while that cost is a stable property of the observation (0.95 between two noise seeds).
- A per-record choice of which 3 loops to keep, by ridge regression on the 12 K/V similarities, gains 0.0026
  (0.0012) over the default alignment; always keeping 1 2 3 gains 0.0020 (0.0019); the per-record oracle 0.0073.

### How many loops does an observation need? (question 1, offline)

Budget ladder: video loops {2}, {2, 3}, {2, 3, 4}, all four. A decider is fitted on 3,775 records (fit + select) and
scored on the 1,293 report records. It sees only what is known before the core loops run.

| Decider input | Rank correlation with the cost of 1 / 2 / 3 loops | Share of the oracle's gain (skip half the 4th loops) |
|---|---|---|
| 12 K/V similarities, ridge | 0.41 / 0.39 / 0.26 | 41% |
| task identity and query index, ridge | 0.40 / 0.43 / 0.26 | 29% |
| action tokens after the 3 pre blocks (512 numbers), ridge | 0.62 / 0.53 / 0.29 | 50% |
| the same 512 numbers, kernel ridge | 0.76 / 0.72 / 0.56 | 69% |
| the cost under another noise seed (ceiling) | 0.98 / 0.97 / 0.96 | 97% |

- A small decider on the state after the pre blocks (3 of the 12 blocks of one denoising step) does predict the
  cost; K/V similarity alone is the weakest useful input.
- What it buys is small. Choosing the smallest budget whose predicted cost is under a threshold, the kernel decider
  lowers mae by 9-26% against mixing fixed budgets to the same mean number of loops; the oracle by 18-37%.
- This is an offline proxy on the fixed model. It agrees with the closed-loop result of section 2: on this testbed a
  per-observation loop count has little to give. The better alignment and the rewrites move the whole curve by far
  more than a decider moves along it.

## 5. Loops as steps in depth: a step size per loop (`lwm.depth_steps`, offline)

One gain on the core's total update (section 3.3) treats the executed loops as one large step. Here each executed
loop has its own factor, in two forms: `steps` (the next loop reads the scaled state) and `mix` (the loops run
unchanged and their updates are summed with weights; one gain is the special case of equal weights). Select split,
613 records, mae to the 4-loop chunk; the last column is the paired difference to one gain on the same alignment.
Full table: `results/loopflow/depth_steps.txt`.

| Loops, alignment | Setting | mae | vs one gain (se) |
|---|---|---|---|
| 2, video loops 2 3 | gain 1.75 | 0.0412 | |
| 2, video loops 2 3 | steps 1.75, 1.75 | 0.0366 | -0.0047 (0.0010) |
| 2, video loops 2 3 | mix 1.25, 2.0 | 0.0368 | -0.0044 (0.0005) |
| 2, video loops 2 4 | gain 1.5 | 0.0440 | |
| 2, video loops 2 4 | mix 1.5, 2.0 | 0.0347 | -0.0094 (0.0004) |
| 3, video loops 1 2 3 | gain 1.3 | 0.0213 | |
| 3, video loops 1 2 3 | steps 1.3, 1.3, 1.3 | 0.0163 | -0.0050 (0.0003) |
| 3, video loops 1 2 3 | mix 1.3, 1.0, 1.6 | 0.0167 | -0.0045 (0.0004) |

- The best gains found so far (about 2.5-3.0 at 1 loop, 1.75 at 2, 1.3 at 3) follow 4/k, the step of an Euler
  integration over the same depth in k steps (4, 2, 1.33), from below. A step size per loop lowers the offline error a little further,
  and the best weights put the larger step on the last loop.
- **In closed loop the step sizes give nothing.** On the 280 LIBERO-Plus cases (4 loops: 65.36):

  | Row | Average | vs 4 loops (se) | vs one gain on the same loops (se) |
  |---|---|---|---|
  | 2 loops, video loops 2 3, gain 1.75 | 59.29 | -6.07 (2.58) | |
  | 2 loops, video loops 2 3, steps 1.75, 1.75 | 61.43 | -3.93 (2.64) | +2.14 (2.67) |
  | 2 loops, video loops 2 4, mix 1.5, 2.0 | 55.71 | -9.64 (2.49) | -3.57 (2.57), against loops 2 3 with gain 1.75 |
  | 3 loops, video loops 1 2 3, gain 1.3 | 66.79 | +1.43 (2.08) | |
  | 3 loops, video loops 1 2 3, steps 1.3, 1.3, 1.3 | 62.50 | -2.86 (2.02) | -4.29 (2.07) |

  The setting with the lowest offline error (loops 2 4, mix 1.5, 2.0) is the worst of the three, and at 3 loops the
  per-loop steps are 4.3 points below the single gain. As in section 3.3, offline differences of a few thousandths
  of mae do not carry over; one gain per loop count stays the setting to use.

## 6. FlowWAM on RoboTwin 2.0: how many denoising steps a query needs

FlowWAM (arXiv 2607.13017) has no looped core; its repeated computation is the denoising: per query, 25 steps of the
5B dual-stream video model (RGB and optical flow), one more pass to read its features, and 50 steps of the 780M
action expert. This section runs the released RoboTwin checkpoint unchanged and cuts those steps.

Setup: RoboTwin 2.0 (`stable_2.0`), `demo_clean`, 10 tasks x 20 episodes (adjust_bottle, turn_switch, press_stapler,
beat_block_hammer, rotate_qrcode, stamp_seal, click_bell, place_object_stand, place_dual_shoes, move_stapler_pad;
the paper's average over these 10 is 90.7%, over all 50 tasks 92.9%). Every row uses the same seeds per task, so
differences are paired; standard errors are clustered by task. Two deviations from the benchmark: the ray-tracing
denoiser is OptiX, because the benchmark's OIDN has no device on server03 and leaves the frames noisy; and 20
episodes per task instead of 100. Scripts: `scripts/run_flowwam*.sh`, `scripts/flowwam_table.py`.

| Video + action steps | Episodes | Average | vs released setting (se) | s per query, released server | s per query, models kept on the card |
|---|---|---|---|---|---|
| 25 video + 50 action steps (released setting) | 200 | **90.50** | | 8.18 | 4.16 |
| 25 + 10 | 200 | **89.00** | -1.50 (3.34) | 6.31 | 2.50 |
| 5 + 50 | 200 | **92.50** | +2.00 (1.53) | | |
| 10 + 10 | 200 | **88.00** | -2.50 (2.27) | 4.62 | |
| 5 + 10 | 200 | **88.00** | -2.50 (2.14) | 4.94 | 0.89 |
| 2 + 10 | 200 | **90.00** | -0.50 (2.03) | 3.28 | |
| 1 + 10 | 200 | **92.00** | +1.50 (2.24) | 3.62 | 0.58 |
| 1 + 5 | 200 | **92.50** | +2.00 (1.33) | | 0.38 |
| 25-step schedule stopped after 10 steps, + 10 | 200 | **91.00** | +0.50 (2.83) | 4.93 | |
| 25-step schedule stopped after 5 steps, + 10 | 200 | **93.50** | +3.00 (2.00) | 4.00 | 0.91 |
| no video denoising (stopped after 0 steps), + 10 | 200 | **92.50** | +2.00 (2.00) | 3.68 | 0.50 |
| no video denoising, + 5 | 200 | **91.50** | +1.00 (2.45) | | 0.30 |
| no video denoising, + 2 | 200 | **37.00** | -53.50 (10.57) | | |
| no video denoising, + 1 | 200 | **41.00** | -49.50 (9.47) | | |

- **The released setting reproduces:** 90.5% against the paper's 90.7% on these tasks.
- **No reduction of steps is separable from the released setting.** One video step with 10 action steps gives 92.0%
  (+1.5, se 2.2): 26 passes of the video model become 2 and 50 of the action expert become 10. With 200 episodes a
  loss of about 4 points or less would not be seen.
- **The action expert does not need the imagined future on these tasks.** With no video denoising at all, the
  video model makes one pass over the current frame and noise, the action expert is told that noise level (the way
  training labels noisy visual features), and 10 action steps follow: 92.5% (+2.0, se 2.0). "Stopped" rows run the
  first steps of the 25-step schedule and pass the level reached (`lwm/flowwam_server.py`, `LWM_VIDEO_STOP`).
- **Time per query: 4.16 s to 0.50 s (8.3 times) with no measurable loss.** Medians over 8 queries, one stream alone
  on the card (`scripts/time_flowwam.sh`, `results/flowwam/query_seconds.txt`). The released server moves the text
  encoder, the VAE and the video model between CPU and GPU inside every query, which costs 3 to 4 s; with the models
  kept on the card (`LWM_KEEP_ON_GPU=1`, same outputs) the released setting takes 4.16 s instead of 8.18 s.
- **The action expert needs 5 steps:** 91.5% with 5 action steps, 37-41% with 2 or 1.
- **On harder tasks the answer depends on the task.** Eight tasks with long horizons and the lowest success rates in
  FlowWAM's paper (`TASKSET=hard`; the paper's average over them is 78.5%), 20 episodes each:

  | Video + action steps | blocks_ranking_size | handover_block | hanging_mug | open_microwave | place_can_basket | place_object_basket | put_object_cabinet | stack_bowls_three | Average | vs released setting (se) |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 25 + 50 (released setting) | 90 | 90 | 65 | 70 | 45 | 75 | 85 | 90 | **76.25** | |
  | 1 + 10 | 90 | 90 | 60 | 60 | 50 | 75 | 80 | 90 | **74.38** | -1.88 (1.62) |
  | 1 + 5 | 90 | 95 | 50 | 55 | 50 | 85 | 90 | 65 | **72.50** | -3.75 (4.51) |
  | no video denoising, + 10 | 80 | 95 | 35 | 45 | 70 | 70 | 85 | 80 | **70.00** | -6.25 (6.11) |

  Thirty more episodes with other seeds on the four tasks that differed most (`TASKSET=hard4`, `SEED=1`) give 50
  episodes per task; differences are paired by seed, se over episodes:

  | Task (50 episodes) | Released setting | 1 + 10 | No video denoising, + 10 | No video denoising vs released (se) | First 20 / next 30 episodes of that difference |
  |---|---|---|---|---|---|
  | hanging_mug | 62 | 66 | 44 | -18 (9.3) | -30 / -10 |
  | open_microwave | 60 | 60 | 42 | -18 (10.2) | -25 / -13 |
  | place_can_basket | 46 | 52 | 68 | +22 (9.2) | +25 / +20 |
  | blocks_ranking_size | 86 | 86 | 86 | 0 (6.4) | -10 / +7 |

  - With 5 action steps instead of 10 the hard subset is at 72.5 (-3.75, se 4.51; stack_bowls_three falls from 90
    to 65), not separable from the released setting on 160 episodes; a query then takes 0.38 s.
  - **One video step is level with the released setting on every task:** over all 280 hard episodes 71.07 against
    69.64, +1.43 (se 1.19); at 0.58 s per query against 4.16 s.
  - **No video denoising is task-dependent:** two tasks lose 18 points and one gains 22, each about 2 standard
    errors and with the same sign in both batches of seeds.
  - A choice per task between no video denoising and one step, made on the first 20 episodes and scored on the next
    30 of these four tasks, gives 70.0% against 66.7% for one step everywhere and 60.8% for the released setting.
    The 3 points come from place_can_basket alone, and the two settings differ by 0.08 s per query, so there is
    little for a decider to save here; what it could add is success on tasks where the imagined future misleads.

### Randomized scenes (`demo_randomized`): every reduced setting is 2 to 4 points below the released one

The same 10 tasks in RoboTwin's randomized configuration: a random background texture on the table and the wall,
distractor objects on the table, random lighting, table height +-0.03 m (`TASK_CONFIG=demo_randomized`; the paper
reports 92.1% over all 50 tasks). 50 episodes per task and setting: 20 with the seeds of the clean runs and 30
with other seeds (`SEED=1`), so 500 episodes per row (`scripts/run_flowwam_rand500.sh`). Differences are paired by
seed with the released setting; the two standard errors are clustered by task (10 tasks) and over episodes.
Seconds per query as in the table above (models kept on the card); the two marked ~ are not measured but computed
from the measured 0.042 s per action step.

| Video + action steps | adjust_bottle | beat_block_hammer | click_bell | move_stapler_pad | place_dual_shoes | place_object_stand | press_stapler | rotate_qrcode | stamp_seal | turn_switch | Average | vs released setting (se by task, by episode) | First 20 / next 30 episodes | s per query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 + 50 (released setting) | 100 | 100 | 92 | 88 | 78 | 98 | 88 | 94 | 94 | 90 | **92.2** | | | 4.16 |
| 25 + 10 | 100 | 100 | 90 | 84 | 68 | 94 | 94 | 90 | 88 | 86 | **89.4** | -2.8 (1.3, 1.6) | -1.0 / -4.0 | 2.50 |
| 1 + 50 | 100 | 100 | 88 | 80 | 86 | 96 | 90 | 92 | 96 | 76 | **90.4** | -1.8 (1.9, 1.6) | -2.0 / -1.7 | ~2.2 |
| 1 + 20 | 100 | 96 | 88 | 84 | 86 | 92 | 94 | 92 | 92 | 76 | **90.0** | -2.2 (1.9, 1.7) | -5.0 / -0.3 | ~1.0 |
| 5 + 10 | 100 | 96 | 92 | 80 | 80 | 88 | 90 | 92 | 88 | 84 | **89.0** | -3.2 (1.3, 1.6) | -3.5 / -3.0 | 0.89 |
| 1 + 10 | 100 | 98 | 82 | 80 | 78 | 94 | 94 | 96 | 90 | 74 | **88.6** | -3.6 (2.0, 1.7) | -6.0 / -2.0 | 0.58 |
| no video denoising, + 10 | 100 | 98 | 100 | 78 | 82 | 96 | 92 | 92 | 78 | 66 | **88.2** | -4.0 (3.1, 1.7) | -6.0 / -2.7 | 0.50 |

- **The released setting holds in randomized scenes:** 92.2% on 500 episodes (90.5% on 200 in clean scenes).
- **Every reduced setting is below it, by 1.8 to 4.0 points;** the six together average -2.9 (se 1.6 by task, 1.2
  by episode). No single row is separable from the released setting (each is 1 to 2.2 standard errors). In clean
  scenes the same settings were level on 200 episodes, where a loss of this size could not be seen.
- **Action steps, 50 to 10: -2.3 (se 1.2).** From the four rows with 25 or 1 video steps and 50 or 10 action
  steps (1,000 paired episodes); -2.5 and -2.2 in the two batches of seeds, -2.2 without turn_switch. Restoring
  the 50 action steps at one video step gives 90.4, +1.8 (se 1.6) over 1 + 10; 20 action steps give 90.0.
- **Video steps, 25 to 1: -1.3 (se 1.2 by episode, 1.9 by task), all of it in turn_switch.** That task succeeds in
  45 and 43 of 50 episodes with 25 video steps, 42 with 5, 38 / 38 / 37 with 1 (whatever the action steps) and 33
  with none: -12.7 (se 4.8) for one step, with the same sign in both batches of seeds. Over the other nine tasks
  the effect of the video steps is +0.0 (se 1.5).
- **No video denoising** also loses on stamp_seal (-16, se 6.6) and gains on click_bell (+8, se 3.9).
- **What to use under randomization:** 1 + 10 costs 3.6 points (se 1.7 to 2.0) at 7 times less time per query;
  1 + 20 costs 2.2 at about 4 times less. Nothing reduced is shown to be free here.
- **A setting per task does not help.** Choosing per task between 1 + 10 and the released setting on the first
  20 episodes (the released one where 1 + 10 is more than 5 points lower: three tasks) and scoring on the other
  30 gives 89.0 at 1.65 s per query, -1.3 (se 1.5) against the released setting there; the fixed 1 + 20 gives
  90.0 at about 1.0 s and the fixed 1 + 10 88.3 at 0.58 s. Chosen on the 30 and scored on the 20 it is -4.0
  (se 2.1). With 20 to 30 episodes per task the choice follows noise, except for turn_switch.
- **How the picture formed, as a caution about 200 episodes.** The first 20 episodes per task alone showed the
  order 25 > 5 > 1 video steps (94.0 / 91.5 / 89.0 with 10 action steps) and no loss for 25 + 10 (-1.0). On the
  30 new episodes of the four tasks that had differed most, 25 + 10 fell from 91 to 75 and was the lowest of the
  three. Differences of 5 points between rows of 200 episodes did not repeat here.
- Two runs needed repairs, neither changing an episode's seeds: another user's job joined card 6 and exhausted its
  memory (three tasks of "no video denoising" rerun in full), and the last stream of 1 + 5 was reclaimed by the
  idle rule at 13 of 20 episodes (rerun in full). The partial logs are kept as `*.log.partial` and not counted.
- 1 + 5 was run on the first 20 episodes per task only: 91.0 against 95.0 for the released setting there (-4.0,
  se 2.5).

## 7. E4: a decider for the number of loops under perturbation (`lwm.budget_decider`)

Budgets: k1 = 1 loop reading video loop 2 with the C1 change of the tied feed-forward matrix; k2 = 2 loops reading
video loops 2 3, gain 1.75; k3 = 3 loops reading video loops 1 2 3, gain 1.3; k4 = the released model. A query takes
59 / 70 / 80 / 91 ms (section 3.4). Fixed model, 2 steps, one episode per LIBERO-Plus case.

### 7.1 The budgets on 420 other cases (`data/plus_cases/guard.json`)

| Budget | Pilot, 280 cases | Guard, 420 cases | Guard, vs k4 (se) | All 700, vs k4 |
|---|---|---|---|---|
| k1 | 56.1 | 56.9 | -11.90 (2.16) | -10.9 |
| k2 | 59.3 | 64.3 | -4.52 (1.94) | -5.1 |
| k3 | 66.8 | 62.1 | -6.67 (1.97) | -3.4 |
| k4 | 65.4 | 68.8 | | |

- Every reduced budget costs success under perturbation: about 11, 5 and 3 points for 1, 2 and 3 loops. The pilot's
  "3 loops match 4" was chance. (The C1 change was fitted on observations of half of the guard cases, so k1 on
  guard is partly in-sample; pilot is not, and gives the same 56%.)
- Noise floor: k4 with another noise seed gives 67.4, and the two seeds agree on only 87.6% of the 420 cases.
- By perturbation category over the 700 cases, k1 against k3: camera viewpoints -16.0 (se 5.5), light -11.0 (4.5),
  sensor noise -10.0 (5.4), background textures -7.0 (3.6), language -5.0 (4.1), robot initial states -3.0 (5.0),
  objects layout 0.0 (3.5). One budget per category, chosen on one set of cases and scored on the other, does not
  beat a fixed budget: chosen on pilot it gives 64.8% at 78.9 ms on guard (always k3: 62.1 at 80.4 ms; always k4:
  68.8 at 90.8 ms); chosen on guard it picks k4 for six of the seven categories.

### 7.2 What a decider could use (11,464 saved observations of the 4-loop policy in the guard cases)

- The offline cost of a budget (mae to the 4-loop chunk, same noise; k1 0.055, k2 0.051, k3 0.025) says something
  about closed loop: a case's mean cost separates "the budget fails where 4 loops succeed" from "both succeed" with
  AUC 0.72 (k1), 0.70 (k2), 0.59 (k3).
- Before the core loops run, the action tokens after the pre blocks predict that cost on unseen cases with rank
  correlation 0.49 (k1), 0.36 (k2), 0.33 (k3) (kernel ridge; ceiling from another noise seed 0.90-0.96). On
  unperturbed LIBERO the same decider reached 0.76 (section 4).
- **A choice per episode has about 1 point to give.** Giving k1 to the share of guard cases with the lowest
  predicted cost and k4 to the rest, against mixing at random to the same share: +0.2 to +1.9 points (se about 1)
  at shares of 25-75%; with the true offline cost in place of the prediction, +0.2 to +1.9.
- 81% of the variance of the k1 cost is between the queries of an episode and 19% between episodes, so the choice
  that could matter is per query.

### 7.3 A choice per query in closed loop (pilot, 280 cases)

The policy reads the action tokens after the pre blocks of the first denoising step (they do not depend on the
budget), predicts log cost of k1 with the kernel decider fitted on the guard observations, and runs k1 if the
prediction is under a threshold, else k4 (`lwm.budget_policy`, policy files from `lwm.budget_decider make-policy`).
The control takes k1 at random with a fixed probability.

| Policy | Queries with k1 | ms per query | Success | vs k4 (se) |
|---|---|---|---|---|
| k4 | 0% | 90.8 | 65.36 | |
| random, 15% | 15.6% | 85.9 | 65.36 | 0.00 (1.75) |
| decider | 25.9% | 82.6 | 62.14 | -3.21 (1.55) |
| random, 50% | 50.7% | 74.8 | 62.86 | -2.50 (2.17) |
| k1 | 100% | 59.3 | 56.07 | -9.29 (2.47) |

- On 280 cases the decider is not better than choosing at random; it gives k1 to fewer queries than random 50% and
  is level with it. Section 7.4 repeats the comparison on 700 new cases.
- The threshold was set for half of the guard observations; in closed loop on the pilot cases it gave k1 to 26% of
  the queries. The decider's predictions for unseen cases lie in a narrow band (the 50% and 80% quantiles differ by
  0.03 in log cost), so the share moves a lot with the cases.

### 7.4 The choice per query on 700 new cases (`data/plus_cases/test.json`), and fixed schedules

The 700 cases are disjoint from pilot and guard, 100 per perturbation category. One episode per case, paired
difference to k4 with the standard error clustered by task. "k1 queries" is the share measured in the run.

| Policy | k1 queries | ms per query | Success | vs k4 (se) |
|---|---|---|---|---|
| k4 | 0% | 90.8 | 67.71 | |
| k4, noise seed 43 | 0% | 90.8 | 68.57 | +0.86 (1.37) |
| random, 26% | 26.1% | 82.6 | 68.00 | +0.29 (1.36) |
| decider, threshold at the 50% quantile | 32.9% | 80.4 | 65.29 | -2.43 (1.27) |
| decider, 80% quantile, k1 only on odd queries | 37.6% | 78.9 | 68.00 | +0.29 (1.53) |
| k3 (fixed) | | 80.4 | 66.86 | -0.86 (1.55) |
| k1 on every other query ("alternate") | 49.4% | 75.2 | 67.43 | -0.29 (1.43) |
| k1 on 4 queries in a row of every 8 | 47.1% | 76.0 | 66.57 | -1.14 (1.29) |
| random, 50% | 50.0% | 75.0 | 65.86 | -1.86 (1.58) |
| k1 on 2 of every 3 queries | 65.1% | 70.3 | 64.57 | -3.14 (1.51) |
| k2 (fixed) | | 70.0 | 63.86 | -3.86 (1.70) |
| decider, 80% quantile | 77.6% | 66.3 | 63.43 | -4.29 (1.63) |
| random, 78% | 77.6% | 66.3 | 63.29 | -4.43 (1.62) |
| k1 | 100% | 59.3 | 59.57 | -8.14 (1.71) |

- **The decider does not beat a random choice at the same share.** At 78% of the queries it is level with random
  (+0.14, se 1.42); at 33% it is 2.7 points under random 26% (se 1.54). The kernel decider's prediction of the
  offline cost (Spearman 0.46-0.50 on unseen cases) does not turn into closed-loop success.
- **Its k1 choices come in runs.** On the guard observations a threshold at the 33 / 50 / 80% quantile gives runs
  of 5.8 / 7.8 / 11.7 k1 queries on average (random: 1.4 / 1.9 / 4.4), and in 9 / 17 / 44% of the episodes every
  query gets k1: the state after the pre blocks mostly identifies the episode (the offline k1 cost of consecutive
  queries correlates 0.62). With k1 forbidden on two queries in a row the same decider is at 68.00 with 38% k1
  queries, +2.71 (se 1.50) over the unrestricted decider at 33%; this is level with the plain alternating schedule
  (+0.57, se 0.90, with fewer k1 queries), so the decider adds nothing to the schedule.
- **Mixing loses less than proportionally.** If the loss were proportional to the share of k1 queries, 26 / 50 /
  65 / 78% would cost 2.1 / 4.1 / 5.3 / 6.3 points; the random and scheduled rows lose -0.3 (a gain) / 0.3 to 1.9 /
  3.1 / 4.4. Runs of 4 against runs of 1 at the same share: -0.86 (se 1.49), within noise.

The alternating schedule on all three sets of cases (pilot 280, guard 420, new 700; `scripts/closed_table.py` with
`DIR1+DIR2+DIR3`):

| Policy | ms per query | pilot | guard | new | all 1,400 | vs k4 (se) |
|---|---|---|---|---|---|---|
| k4 | 90.8 | 65.36 | 68.81 | 67.71 | 67.57 | |
| k3 (fixed) | 80.4 | 66.79 | 62.14 | 66.86 | 65.43 | -2.14 (1.06) |
| alternate k1 / k4 | 75.2 | 63.93 | 66.19 | 67.43 | 66.36 | -1.21 (0.99) |
| k2 (fixed) | 70.0 | 59.29 | 64.29 | 63.86 | 63.07 | -4.50 (1.15) |
| k1 | 59.3 | 56.07 | 56.90 | 59.57 | 58.07 | -9.50 (1.18) |

- Alternating is -1.2 points (se 1.0) from k4 at 17% less time per query; a second noise seed of k4 differs from
  the first by 0.0 (se 1.1) on 1,120 of these cases. Against the fixed budgets on the same 1,400 cases: +0.93
  (se 1.09) over k3, which takes 5 ms more, and +3.29 (se 1.20) over k2, which takes 5 ms less. With k1 on 2 of 3
  queries (the time of k2) the difference to k2 is +0.71 (se 1.61) on the new cases.
- So under perturbation the best measured point below 4 loops is a fixed alternation of the rewritten 1-loop
  model and the released model. Its margin over a fixed 3 loops is within one standard error; the margin over 2
  loops is not. What state the policy is in did not help to place the cheap queries.

### 7.5 The same schedules on standard LIBERO (no perturbation, 2,000 episodes per row)

| Policy | ms per query | Spatial | Object | Goal | Long | Average | vs k4 (se) |
|---|---|---|---|---|---|---|---|
| k4 | 90.8 | | | | | 95.65 | |
| alternate k1 / k4 | 75.5 | 95.8 | 99.0 | 95.4 | 88.6 | 94.70 | -0.95 (0.56) |
| k1 on 2 of every 3 queries | 70.4 | 93.0 | 99.6 | 95.4 | 86.6 | 93.65 | -2.00 (0.81) |
| k2 (fixed; reads video loops 2, 3; gain 1.75) | 70.0 | 97.4 | 98.8 | 92.2 | 90.0 | 94.60 | -1.05 (1.17) |
| k1 | 59.3 | 94.4 | 98.6 | 87.0 | 85.0 | 91.25 | -4.40 (1.26) |

- Without perturbation the alternation has no advantage over a fixed 2 loops: +0.10 (se 1.23) at 5 ms more per
  query, and at the time of 2 loops (k1 on 2 of 3 queries) -0.95 (se 1.36). Its advantage is specific to the
  perturbed cases, where 2 loops lose 4.5 points and the alternation 1.2.

## 8. E2: the video branch with fewer loops (`lwm.video_loops`)

Observing (image encoding and the video expert's pass that fills the key/value cache) takes 36 of the 58 to 89 ms
of a query and was the same in every row so far. Here the video expert runs 3, 2 or 1 of its 4 core loops; the
cache positions of the loops not run reuse the keys/values of the last loop run, and the coda blocks run on the
state after it (`lwm.edits.video_cache`; with 4 loops the new path reproduces the model's cache exactly). No
weight is changed. The action budgets are the ladder of section 7: k4 unedited, k3 and k2 with alignment and
gain, k1 with the closed-form rewrite.

### 8.1 Offline (1,293 report records; mae to the chunk of 4 action + 4 video loops, se clustered by episode)

Time per query is observing plus the action pass with 2 steps (batch 1, card otherwise idle,
`results/e2/offline.latency.json`): image encoding 8.5 ms; observing 35.8 / 30.1 / 24.2 / 18.6 ms with 4 / 3 / 2 /
1 video loops; action pass 53.5 / 43.1 / 32.8 / 22.4 ms with 4 / 3 / 2 / 1 loops.

| Action budget | 4 video loops | 3 video loops | 2 video loops | 2 video loops, each used twice | 1 video loop |
|---|---|---|---|---|---|
| k4 | 0 (89.3 ms) | 0.0219 (83.6 ms) | 0.0500 (77.7 ms) | 0.0536 | 0.1157 (72.1 ms) |
| k3 | 0.0224 (78.9 ms) | 0.0297 (73.2 ms) | 0.0537 (67.3 ms) | 0.0664 | 0.1243 (61.7 ms) |
| k2 | 0.0397 (68.6 ms) | 0.0447 (62.9 ms) | 0.0673 (57.0 ms) | 0.0712 | 0.1427 (51.4 ms) |
| k1 | 0.0361 (58.2 ms) | 0.0427 (52.5 ms) | 0.0586 (46.6 ms) | 0.1097 | 0.1347 (41.0 ms) |

- **A video loop is worth less time than an action loop:** 5.8 ms against 10.4 ms (with 2 denoising steps). At 4
  action loops, dropping the fourth video loop costs the same mae as dropping an action loop with alignment and
  gain (0.0219 against 0.0224) for half the saving.
- **Below 4 action loops the fourth video loop is nearly free:** +0.0073 (se 0.0003) at k3, +0.0050 (0.0003) at
  k2, +0.0066 (0.0004) at k1. Those budgets do not read video loop 4; all that changes is the keys/values of the
  coda. k1 with 3 video loops is a new cheapest point, 52.5 ms at mae 0.0427.
- **Dropping two video loops costs 0.02 to 0.03** at k1 to k3 (0.05 at k4), about as much as an action loop; with
  one video loop every budget is at 0.12 to 0.14.
- Using each of 2 loops for two cache positions is worse than using the second for three, at every budget.
- The same pattern on 1,520 perturbed LIBERO-Plus records (k1: +0.0046 with 3 video loops, +0.0162 with 2).
  Full table: `results/e2/offline.txt`.

### 8.2 Closed loop (2 steps, 10 executed actions per query; paired with the rows of sections 3 and 7)

"a + v" is a action loops with v video loops. Model time per episode is the number of queries of the row times the
time per query of 8.1 (rows with more failures run longer episodes and ask more queries). Differences are on the
same initial states, se clustered by task.

Standard LIBERO, 2,000 episodes per row:

| Setting | ms per query | Model s per episode | Spatial | Object | Goal | Long | Average | vs 4 + 4 (se) |
|---|---|---|---|---|---|---|---|---|
| 4 + 4 (released) | 89.3 | 1.50 | 96.4 | 99.6 | 96.0 | 90.6 | 95.65 | |
| 4 + 3 | 83.6 | 1.37 | 97.6 | 99.8 | 97.6 | 90.2 | 96.30 | +0.65 (0.79) |
| 3 + 3 | 73.2 | 1.24 | 97.8 | 99.2 | 96.6 | 87.4 | 95.25 | -0.40 (0.99) |
| 2 + 4 (section 3) | 68.6 | 1.17 | 97.4 | 98.8 | 92.2 | 90.0 | 94.60 | -1.05 (1.17) |
| 1 + 4 (section 3) | 58.2 | 1.08 | 94.4 | 98.6 | 87.0 | 85.0 | 91.25 | -4.40 (1.26) |
| 1 + 3 | 52.5 | 0.95 | 95.4 | 99.6 | 91.2 | 85.4 | 92.90 | -2.75 (1.38) |
| 4 + 2 | 77.7 | | 86.6 | 95.0 | 93.2 | 75.4 | 87.55 | -8.10 (2.64) |
| 1 + 2 | 46.6 | | 79.0 | 89.8 | 82.4 | 69.0 | 80.05 | -15.60 (3.51) |

LIBERO-Plus, 1,400 cases (pilot 280 + guard 420 + new 700), one episode per case:

| Setting | Model s per episode | pilot | guard | new | all 1,400 | vs 4 + 4 (se) | vs the same action budget with 4 video loops (se) |
|---|---|---|---|---|---|---|---|
| 4 + 4 (released) | 2.48 | 65.36 | 68.81 | 67.71 | 67.57 | | |
| 4 + 3 | 2.31 | 65.00 | 67.86 | 68.00 | 67.36 | -0.21 (0.98) | -0.21 (0.98) |
| 3 + 4 (section 7) | 2.23 | 66.79 | 62.14 | 66.86 | 65.43 | -2.14 (1.06) | |
| 3 + 3 | 2.12 | 60.71 | 64.05 | 64.43 | 63.57 | -4.00 (1.08) | -1.86 (1.03) |
| 1 + 4 (section 7) | 1.79 | 56.07 | 56.90 | 59.57 | 58.07 | -9.50 (1.18) | |
| 1 + 3 | 1.64 | 53.93 | 56.90 | 58.14 | 56.93 | -10.64 (1.20) | -1.14 (1.09) |
| 4 + 2 | | 50.00 | 53.81 | 54.57 | 53.43 | -14.14 (1.29) | -14.14 (1.29) |
| 1 + 2 | | 35.71 | 43.81 | 43.57 | 42.07 | -25.50 (1.40) | -16.00 (1.33) |

- **The fourth video loop is free at 4 action loops**, with and without perturbation: +0.65 (se 0.79) on 2,000
  LIBERO episodes and -0.21 (se 0.98) on 1,400 perturbed cases, for 5.8 ms of the 89.3 ms per query (6%). The
  offline cost of this setting (mae 0.0219) is the same as that of 3 action loops, which lose 2.1 points under
  perturbation; equal offline mae does not mean equal closed-loop cost.
- **Below 4 action loops it is free only without perturbation.** LIBERO: 1 + 3 against 1 + 4 is +1.65 (se 0.87),
  3 + 3 against 3 + 4 is +0.50 (se 1.36, on the 800 episodes the 3 + 4 row has). LIBERO-Plus: -1.14 (se 1.09) at
  1 loop and -1.86 (se 1.03) at 3 loops; 3 + 3 is level with 2 + 4 there (+0.50, se 1.12) at 7% more time.
- **In the alternating schedule the third video loop is not free either.** 1 + 3 on every other query and 4 + 3
  on the rest (68.1 ms per query, the time of 2 action loops; `results/e2/policies/sched_k1v3_k4v3_alt.pt`):
  LIBERO 94.50, -0.20 (se 0.69) from the alternation with 4 video loops; LIBERO-Plus 63.79 (pilot 60.00, guard
  63.81, new 65.29), -2.57 (se 1.06) from that alternation and level with a fixed 2 + 4 (+0.71, se 1.17). So 3
  video loops go with 4 action loops only.
- **Two video loops are not usable:** -8 to -16 points on LIBERO and -14 to -16 under perturbation, where the
  offline cost (0.02 to 0.05) had suggested about the cost of one action loop.

### 8.3 A baseline for every saving: more executed actions per query (`--executed`, `scripts/run_executed.sh`)

The released protocol executes 10 of the 32 predicted actions before the next query. Executing more of them
needs no change to the model and removes queries. Unedited 4 + 4 model, same initial states, differences to 10
executed actions (se clustered by task):

| Executed actions per query | Queries per episode (LIBERO) | Model s per episode (LIBERO) | LIBERO (2,000) | vs 10 (se) | Model s per episode (Plus) | LIBERO-Plus (1,400) | vs 10 (se) |
|---|---|---|---|---|---|---|---|
| 10 (released) | 16.7 | 1.50 | 95.65 | | 2.48 | 67.57 | |
| 15 | 11.3 | 1.01 | 95.60 | -0.05 (0.54) | 1.65 | 67.64 | +0.07 (1.04) |
| 20 | 8.7 | 0.77 | 95.15 | -0.50 (0.59) | 1.27 | 66.50 | -1.07 (1.14) |
| 25 | 7.2 | 0.65 | 93.65 | -2.00 (0.57) | 1.06 | 60.29 | -7.29 (1.25) |
| 30 | 6.2 | 0.55 | 93.00 | -2.65 (0.77) | 0.96 | 56.36 | -11.21 (1.28) |

- **Executing 15 actions costs nothing measurable and removes a third of the model time; 20 actions remove half
  of it** at -0.5 (se 0.6) and -1.1 (se 1.1). Beyond 20 it breaks: 25 actions lose 2.0 points on LIBERO and 7.3
  under perturbation.
- **No setting with fewer loops comes close at the same model time per episode** (10 executed actions): the
  cheapest one, 1 + 3, removes 34 to 36% and loses 2.75 points on LIBERO and 10.6 under perturbation; the
  alternating schedule of section 7 removes 15 to 16% and loses 0.95 and 1.2; 4 + 3 removes 7 to 9% at no loss.

Fewer loops on top of 20 executed actions (standard LIBERO, 2,000 episodes per row; LIBERO-Plus for 4 + 3):

| Setting, 20 executed actions | Model s per episode | LIBERO | vs 4 + 4 with 20 (se) | Loss of the same setting with 10 executed actions |
|---|---|---|---|---|
| 4 + 4 | 0.77 | 95.15 | | |
| 4 + 3 | 0.72 | 95.20 | +0.05 (0.63) | +0.65 (0.79) |
| 3 + 4 | 0.70 | 93.95 | -1.20 (0.84) | |
| alternate 1 + 4 / 4 + 4 | 0.69 | 91.65 | -3.50 (0.97) | -0.95 (0.56) |
| 2 + 4 | 0.64 | 91.90 | -3.25 (1.14) | -1.05 (1.17) |
| 1 + 3 | 0.53 | 87.55 | -7.60 (2.13) | -2.75 (1.38) |

- **The two savings do not add.** With 20 executed actions every reduced action budget loses about three times
  what it loses with 10: an error in a chunk is now executed for 20 steps before the next observation corrects
  it. At the model time of 2 + 4 with 20 actions (0.64 s), 4 + 4 with 25 actions (0.65 s) is at 93.65, 1.75
  points higher.
- 4 + 3 with 20 actions is level with 4 + 4 with 20 on LIBERO, but on the 1,400 perturbed cases it is 64.07
  (pilot 63.93, guard 63.57, new 64.43), -2.43 (se 1.02) from 4 + 4 with 20 actions, for 6% less model time.
- **So for total model time the setting to change is the number of executed actions (15, or 20 for about a
  point), and no reduction of loops measured here improves on it**, alone or on top of it. What fewer loops
  change and executed actions do not is the time of one query (89 to 52 ms), i.e. how old the observation is
  when the first action of a chunk is executed; LIBERO and LIBERO-Plus are static scenes and do not measure
  that, so a benefit of fewer loops would have to be shown on a task with moving objects or a tight control
  period.
