#!/usr/bin/env python3
"""Run the official NAVSIM v2 submission scorer unchanged, and also save what its CSV drops.

The official CSV (run_pdm_score_from_submission.py) has one score per scene but not the pseudo-closed-loop weight
of each stage-two scene, so the per-group scores behind `extended_pdm_score_combined` cannot be rebuilt from it.
This wrapper replaces one function of the official module, `calculate_individual_mapping_scores`, by a version that
first writes its two arguments to $LWM_SCORE_DUMP and then calls the original:

    per_token.csv   token, weight, score and the sub-metrics, exactly as the official aggregation receives them
    mapping.json    [[stage-one token, previous-frame token, [[stage-two token, stage-two token], ...]], ...]

Everything else, including the hydra configuration, is the official `main`. Call it with the official arguments
(see score_submission.sh). Written against navsim commit 359c7f72 (the one LoopDrive pins for navhard).
"""
import json
import os
from pathlib import Path

import navsim.planning.script.run_pdm_score_from_submission as official

_original = official.calculate_individual_mapping_scores


def _dump_then_score(pdm_score_df, all_mappings):
    out = Path(os.environ["LWM_SCORE_DUMP"])
    out.mkdir(parents=True, exist_ok=True)
    pdm_score_df.to_csv(out / "per_token.csv", index=False)
    mapping = [[orig, prev, [list(pair) for pair in pairs]] for (orig, prev), pairs in all_mappings.items()]
    (out / "mapping.json").write_text(json.dumps(mapping))
    return _original(pdm_score_df, all_mappings)


official.calculate_individual_mapping_scores = _dump_then_score

if __name__ == "__main__":
    official.main()
