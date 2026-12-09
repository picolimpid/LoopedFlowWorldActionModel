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

**Status (2026-12-09).** Literature survey, benchmark selection and a draft plan are written. Nothing
has been run and no model or dataset has been downloaded.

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
| `scripts/fetch_arxiv.py` | download a paper and extract its text |
| `scripts/make_reading_list.py` | rebuild `docs/READING_LIST.md` |

PDFs and extracted text are kept locally under `lit/pdf` and `lit/txt` and are not committed.
