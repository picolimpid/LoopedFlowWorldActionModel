# Driving extension: does a per-scene loop count help a looped driving planner on long-tail scenes?

Self-contained hand-off. Nothing here depends on the rest of the repository or on any machine-specific path.

**Question.** LoopDrive (arXiv 2612.06316) loops its image encoder 8, 10, 12 or 15 times; the count is set by hand
(10 by default). On NAVSIM v2 `navhard_two_stage` (450 hard real scenes plus 5,462 synthetic follow-up scenes):
1. How much would the best loop count *per scene* gain over one fixed count at the same mean compute?
2. Can a cheap judge that looks at the front camera pick the scenes that need more loops, better than chance?

**Status.** The analysis code is tested on synthetic data (`python tests/test_driving.py <navsim checkout>`,
5 checks, including equality with the official aggregation function). The three scripts that touch NAVSIM data or
LoopDrive (`run_depths.sh`, `score_submission.sh` + `score_dump.py`, `export_frames.py`) were written from the
LoopDrive and NAVSIM source and **have not been run**: their author had no navhard data. Expect to fix small
things there; `headroom.py` stops with a clear message if the dumped scores do not reproduce the official score.

## What you need

| Item | Size | Where |
|---|---|---|
| LoopDrive code and its two NAVSIM checkouts | small | github.com/AFARI-Research/LoopDrive (Apache-2.0), then `bash scripts/setup_navsim.sh` |
| LoopDrive checkpoint `weights/navhard-navtrain-best.ckpt` (others optional) | about 85 MB each | huggingface.co/AFARI-Research/LoopDrive |
| DINOv2 ViT-S weights | about 90 MB | `timm/vit_small_patch14_reg4_dinov2.lvd142m` (command in the LoopDrive README) |
| navhard two-stage data: current sensors, history sensors, scene pickles | 12.8 + 25.5 + 0.2 GB compressed | NAVSIM `download/download_navhard_two_stage.sh` (CC BY-NC-SA 4.0) |
| nuPlan maps; test-split logs for the metric cache | about 1 GB + 0.5 GB | NAVSIM `download/download_maps.sh`, `openscene_metadata_test.tgz` |

About 41 GB compressed in total. LoopDrive's evaluation layout reads stage-one cameras from the navhard package
itself, so the 128 GB of test-split cameras should not be needed; this follows from its `configs/README.md` and is
not verified. The planner has 21M parameters: one GPU of any current size is enough, and scoring runs on CPU.

Environment: the `loopdrive` conda env of the LoopDrive README (Python 3.10, torch 2.5.1). `headroom.py`,
`allocate.py` and the tests need only numpy, pandas and Pillow. `judge.py` uses the standard library.

## Steps

```bash
# 0. LoopDrive set up as in its README, metric cache built for navhard_two_stage, then:
export LOOPDRIVE_ROOT=/path/to/LoopDrive
export EVAL_LAYOUT=/path/to/eval-layout.yaml          # LoopDrive configs/README.md, "Evaluation inputs"
export DINO_WEIGHTS=/path/to/model.safetensors
OUT=/path/to/outputs/depths

# 1. One checkpoint at 8, 10, 12 and 15 encoder loops (4 passes over 5,912 scenes + 8 official scorings)
bash run_depths.sh $LOOPDRIVE_ROOT/checkpoints/weights/navhard-navtrain-best.ckpt $OUT

# 2. Question 1: hindsight headroom of a per-scene loop count
python headroom.py oracle --root $OUT --out headroom.csv

# 3. Question 2: a judge, an information-free baseline and an image-statistics baseline at the cost of 10 loops
PYTHONPATH=$LOOPDRIVE_ROOT/.deps/navsim-navhard python export_frames.py --data $EVAL_LAYOUT --out frames/
python judge.py --frames frames/ --out scores.csv --base-url http://localhost:8000/v1 --model <served model>
python allocate.py --scores scores.csv --out alloc_judge.csv --low 8 --high 15 --match 10
python allocate.py --scores image:frames/ --out alloc_image.csv --low 8 --high 15 --match 10
python headroom.py allocation --root $OUT --alloc alloc_judge.csv
python headroom.py allocation --root $OUT --alloc alloc_image.csv
```

Step 1 checks itself: LoopDrive's evaluation refuses a wrong scene count, and `headroom.py` compares its group
scores with the official `extended_pdm_score_combined` of every run. At 10 loops the score should be near the
48.6 EPDMS that LoopDrive reports for this checkpoint (its README notes that navhard scores vary across seeds).

Whether one checkpoint may be run at all four counts: the released model was trained with sampled counts and
`set_inference_counts` accepts 8, 10, 12 and 15 (`navsim/agents/loopdrive/encoder.py`, `EVAL_COUNTS`). The README's
S / M / L / Max rows link a separate best checkpoint for each count; running those too (`run_depths.sh <ckpt> <dir>
"<count>"`) shows how much is lost by using one checkpoint for all counts.

## Reading the result

- Scores are per **group** (a stage-one scene, its previous frame and their follow-up scenes): the official score
  multiplies stage one by a weighted stage two inside a group, with weights that depend on the stage-one plan, so a
  loop count is chosen per group. There are 225 groups. That is a small sample: differences of one or two EPDMS
  points will not be separable, and every interval printed is a bootstrap over these 225 groups.
- `oracle`: `headroom` is the gain of the hindsight-best per-group choice over the fixed count at the same mean
  GFLOPs (an exact knapsack). It is an upper bound that no decider is expected to reach. If it is below about 2
  points at every budget, stop: per-scene loop counts cannot matter for this planner on this benchmark.
- `allocation`: the number to look at is the last one, the share of placebo draws (the same loop counts handed to
  random groups) that do at least as well as the allocation. A judge is useful only if that share is small
  (below 0.05) **and** the allocation beats the fixed count of equal cost.
- To give different loop counts to scenes of one group, build a submission with `mix_submission.py` and score it
  with `score_submission.sh`; `headroom.py` cannot score that case.

## The judge

`judge.py` asks one yes/no question per scene and stores P(yes) from the answer token's log-probabilities. It works
with any OpenAI-compatible endpoint that returns `logprobs`, for example an open vision-language or decision model
served by vLLM. Suggested open decision models (Apache-2.0, 0.8B to 9B): `MachinePulseAI/karpo-decision-*`.
The Jev API (TypeSafe) is not OpenAI-compatible and is not implemented here. Cost note: one such call takes
about as long as the planner itself, so this experiment tests whether a judge can **rank** scenes by needed
depth; it does not claim a latency saving.

## Files

| File | Purpose | Tested |
|---|---|---|
| `run_depths.sh` | evaluate one checkpoint at each loop count | no (needs data) |
| `score_submission.sh`, `score_dump.py` | official scorer, plus the per-scene rows with weights that its CSV drops | no (needs data) |
| `export_frames.py` | front-camera JPEG per stage-one scene | no (needs data) |
| `headroom.py` | group scores, same-cost oracle, allocation against fixed counts and placebo | yes |
| `allocate.py` | scores to loop counts at a matched mean cost; random and image-statistics baselines | yes |
| `mix_submission.py` | scene-by-scene mixture of the per-count submissions | yes |
| `judge.py` | yes/no judge client | yes, against a mock endpoint |
| `tests/test_driving.py` | the checks above | - |

Please send back the `enc*/dump/` directories, `headroom.csv`, the allocation outputs and `scores.csv` (a few MB).
