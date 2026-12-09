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

**Status (2026-12-09).** Literature survey and benchmark selection in progress. Nothing has been
run yet. See `docs/` for the survey, benchmark notes and the experiment plan once they land, and
`lit/` for per-paper reading notes.

## Layout

| Path | Content |
|---|---|
| `docs/` | survey synthesis, benchmark selection, experiment plan |
| `lit/notes/` | one reading note per paper, grouped by direction |
| `lit/papers.json` | manifest of every paper considered (id, venue, direction, how it was read) |
| `scripts/` | helper scripts (paper fetching, later experiments) |

PDFs and extracted text are kept locally under `lit/pdf` and `lit/txt` and are not committed.
