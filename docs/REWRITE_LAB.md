# The rewrite lab (Arm C): gradient-free weight edits for fewer loops

Goal: change the action expert of the released fixed LoopedWAM so that it acts with k < 4 loops as it does with 4.
Two kinds of writers use the same lab and are judged by the same rule:

- **scripted** closed-form writes (`lwm/armc_fit.py`): ridge maps next to the model (B1-B3) and a tied rewrite of
  one core matrix (C1), with a same-norm random control (B5);
- **an editor LLM** in a session (`lwm/rewrite/session.py`): it reads tensors and hidden states, writes replacement
  tensors, and measures them with paired forward passes.

The session protocol, the paired statistics and the pass rule are those of our `jev-rewrite` and
`trading-agent-self-write` projects (after Fan et al., arXiv 2611.21885), carried over from a language model to an
action model. What was kept and what had to change:

| jev-rewrite / trading-agent-self-write | here |
|---|---|
| record = a labelled question; metric = class-balanced log-loss | record = one saved query observation; metric `mae` = mean absolute difference between the edited k-loop action chunk and the unedited 4-loop chunk (10 executed actions, same noise), and `grip` = agreement of the gripper command |
| paired difference per item, standard error clustered by record | paired per record, standard error clustered by episode (`lwm/rewrite/stats.py`) |
| second reference `start x T` (one scalar on the logits) | second reference `gain` (one scalar on the core's total update, chosen on FIT) |
| exam guard: accuracy on other benchmarks must not fall | guard: on LIBERO-Plus (perturbed) observations the edit must not be worse than the unedited k-loop pass |
| FIT / SELECT-A / REPORT | LIBERO episodes of the 4-loop policy from non-benchmark initial states, split by episode per task: 0-4 FIT, 5 reserved check, 6-7 report; LIBERO-Plus cases alternate into SHIFT (the editor may measure) and guard (reserved) |
| edit = full replacement tensors, no rank or norm limit; rescales refused | the same (`lwm/rewrite/store.py`); tensors on the text path are not editable because their keys/values are cached per observation |
| kernel helpers `load`, `save_edit`, `mean_diff`, `remove_direction`, `ridge`, variants | the same names (`lwm/rewrite/prelude.py`) |
| requests score / read / finish, budgets, restart from notes, reserved check, SUBMIT / WITHDRAW | the same (`lwm/rewrite/session.py`, `task_text.py`) |
| a GPU server held for the session | one short engine process per request on a server03 card (`lwm/rewrite/engine.py`, `remote.py`): nothing holds a card while the editor thinks |

## The pass rule (version 1)

For an edit that runs k loops, on reserved records, differences edit minus reference:

- (a) d.mae against the unedited k-loop pass < -2 se
- (b) d.mae against the gain reference < -2 se
- (c) d.grip against the unedited k-loop pass >= -1 se
- (d) on the reserved perturbed records d.mae against the unedited k-loop pass <= 0, and no non-finite action

`mae` is a proxy. A kept edit is then tested closed loop (`scripts/run_edits.sh`): LIBERO's own initial states and
LIBERO-Plus cases, against the unedited model with k, 3 and 4 loops.

## Commands

```bash
source env.sh
# a session (server01; forward passes go to server03 card 5); --script replies.json for a free dry run
$LWM_PY -m lwm.rewrite.session --name astra_k2_a --loops 2 --gpu 5 --dollars 10 --turns 40
$LWM_PY -m lwm.rewrite.session --name astra_k2_a --resume
# the same rule for any edit file (.pt of lwm.armc_fit, or a session's submitted.safetensors)
$LWM_PY -m lwm.rewrite.judge --loops 2 --split select --gain 2.0 --out results/armc/judge/select_k2.json \
    C1_full=results/armc/offline/edits/C1_k2_full@k2.pt
# another alignment: the 2 executed loops read video loops 2 and 3 instead of the last two (docs/RESULTS.md, section 4)
$LWM_PY -m lwm.rewrite.session --name astra_k2_b --loops 2 --slots 2,3 --gpu 3
$LWM_PY -m lwm.rewrite.judge --loops 2 --slots 2,3 --gain 1.75 --split report --out ... name=edit.pt
CUDA_VISIBLE_DEVICES=3 $LWM_PY -m lwm.armc_fit --states data/states/fixed_k4_n2_reset7 --out results/armc/offline_align \
    --loops 1,2 --objectives "2;1" --forms full,16 --align "2:2,3;1:2" --batch 8          # on server03
# which loops to keep, and deciders for the number of loops (question 2 and question 1 offline)
$LWM_PY -m lwm.skip_signal run --gpu 3 ; $LWM_PY -m lwm.skip_signal report
$LWM_PY -m lwm.skip_signal decide-run --gpu 3 ; $LWM_PY -m lwm.skip_signal decide-report
```

An engine process takes about 29 GB at its batch of 32 observations. Two of them beside a closed-loop evaluation
filled a 96 GB card on 2026-12-09 and the evaluation's policy servers died of out-of-memory, leaving their parent
waiting: send engine requests to the card that is not running a batched evaluation.

The editor is GPT-6.2 Astra through the OpenAI API (`lwm/rewrite/editor.py`, the client of Unifiedmodel-Rewrite);
the key is read in code from that project's env file, every call is written to `runs/openai_ledger.jsonl`, and no
call starts beyond the caps (US$20 for all sessions, US$10 per session by default here).

Files of `runs/<name>/`: `WORK/` (what the editor's kernel works in) and `private/` (index with the reserved records,
request files, `log.jsonl` with every reply and observation, `check.txt`, `result.json`). `runs/` is not committed;
a finished session's summary is copied to `results/rewrite/`.

The kernel is a plain CPU process, not a security boundary: the reserved arrays are kept out of `WORK/`, the task
text forbids opening files outside it, and the logged code can be audited afterwards.
