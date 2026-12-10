# Looped Flow World Action Model

Research notes and experiments on adaptive computation in world action models (WAMs).

**Question.** A WAM spends most of its inference time in loops: denoising / flow-matching steps,
autoregressive chunk generation, repeated (looped) transformer passes, and the imagine-act-observe
replanning cycle. Can a fast "System One" decision model (Jev, or an open equivalent such as Kev)
decide

1. how many loops a given state needs,
2. whether a loop can be skipped, for example when most of its key/value states can be reused from
   the previous loop, and
3. whether gradient-free weight rewrites (rank-1 / rank-k / full-matrix edits, as in our
   jev-rewrite and Unifiedmodel-Rewrite projects) can make a WAM tolerate fewer loops?

**Status (2026-12-10).** Survey, benchmark choice and plan are written; the LIBERO experiments on the released
LoopedWAM checkpoints are run; results are in `docs/RESULTS.md`. In short:

- The fixed LoopedWAM run with 2 loops instead of 4 falls from 95.6% to 59.5% on LIBERO. Letting the 2 loops read
  the video cache of loops 2 and 3 (not the last two) and scaling the core's update by 1.75 brings it back to 95.4%
  with no weight changed.
- With 1 loop (13.4% unedited), one gradient-free change of the weight-tied feed-forward matrix gives 91.9%.
- Deciding the number of loops per state has little to give on this testbed: nothing on LoopedWAM-E in closed loop,
  9-26% of action error at equal compute offline on the fixed model. Key/value similarity between loops is a weak
  signal for skipping one.
- The driving extension (`driving/`) is code for a collaborator and has not been run on data here.

- `docs/RESULTS.md`: all numbers, with the commands' outputs under `results/`.
- `docs/REWRITE_LAB.md`: the rewrite lab (editor-LLM sessions, pass rule, commands).
- `docs/DOWNLOADS.md`: what is on disk and when to delete it.
- `docs/SURVEY.md`: what exists, by loop level and by who decides the compute; the two cells found open.
- `docs/BENCHMARKS.md`: robotics and long-tail driving benchmarks, testbed models, hardware map, download sizes.
- `docs/PROPOSAL.md`: three arms on LoopedWAM-E with go / no-go gates; gradient-free rewrites (Q3) first.
- `docs/READING_LIST.md`: all 311 candidate papers by direction, with how far each was read.

"Loop flow" refers to LiFT, Loop Flow Transformers (arXiv 2610.05538); its WAM instances are LoopedWAM
(arXiv 2611.25595) and Looped-WAM (arXiv 2611.36219).

## Layout

| Path | Content |
|---|---|
| `docs/` | survey, benchmarks, proposal, reading list |
| `docs/feasibility/` | one report per candidate testbed or benchmark (licence, sizes, knobs, blockers) |
| `lit/notes/<direction>/` | reading notes (`.md`) and their summary cards (`.json`); `anchor/` and `lead/` are the lead's own notes |
| `lit/candidates.json` | every paper the scouting pass found, with its abstract-level remarks |
| `lwm/` | evaluation (`libero_eval.py`, `plus_cases.py`), edits (`edits.py`, `armc_fit.py`), which loops to keep and deciders (`skip_signal.py`), the rewrite lab (`rewrite/`) |
| `scripts/run_rows.sh`, `run_edits.sh`, `closed_table.py` | closed-loop rows on a server03 card, and their table on matched episodes |
| `results/` | summaries and tables (arrays and weights are not committed) |
| `driving/` | the driving extension (code only) |
| `scripts/fetch_arxiv.py` | download a paper and extract its text |
| `scripts/make_reading_list.py` | rebuild `docs/READING_LIST.md` |

PDFs and extracted text are kept locally under `lit/pdf` and `lit/txt` and are not committed.
