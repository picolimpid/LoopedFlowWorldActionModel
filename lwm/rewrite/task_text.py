"""The text a rewrite session gives its editor (sections after jev-rewrite's task text)."""
from __future__ import annotations

from lwm.rewrite.prelude_doc import HELPERS

RESTART_ACK = 'Understood. I continue from my notes and the request log.'


def task_text(cfg, census):
    k, b = cfg['loops'], cfg['budgets']
    shift = cfg['counts'].get('shift', 0)
    slots = cfg.get('slots')
    alignment = '' if not slots else (
        f"  In this session the {k} executed loop(s) read the video cache of loop(s) {', '.join(map(str, slots))} instead: "
        f"measured before the\n  session, the unchanged weights are closer to the 4-loop pass this way. Every side with {k} "
        f"loop(s) uses this\n  alignment (original, gain, your edit); sides with another number of loops and the closed-loop "
        f"rates below use\n  the default one.\n")
    return f'''TASK
You edit the weights of a robot policy so that it needs less computation. The policy is LoopedWAM, a "looped world
action model" for the LIBERO manipulation benchmark. Its action expert refines action tokens with a weight-tied core
that the trained model runs 4 times (4 loops). Run with {k} loops it is cheaper, but it was never trained that way and
its actions get worse. Your job: change parameters of the action expert so that the model run with {k} loops produces
the actions the unchanged model produces with 4 loops. You work with forward passes and linear algebra only: there
are no gradients through the model, and you never see it train.

HOW THE TARGET COMPUTES AN ACTION
- Input per query: one camera image pair, the robot state, a language instruction. Output: a chunk of 32 future
  actions of 7 numbers (6 arm deltas and the gripper), in normalized units. The robot executes the first 10 actions,
  then the policy is queried again.
- The chunk comes from flow matching with 2 Euler steps: z0 is a fixed noise chunk (the deployed policy uses the same
  noise, seed 42, at every query); step j runs the action expert once on z_j at time t_j and gets a velocity v_j;
  z_(j+1) = z_j + v_j * dt_j; the chunk is z_2.
- One run of the action expert: 32 action tokens of width 512 (action_encoder: 7 -> 512) pass 12 blocks' worth of
  parameters: blocks 0-2 ("pre"), blocks 3-8 (the core: these 6 blocks are applied once per loop, with the same
  weights in every loop), blocks 9-11 ("coda"); then head: 512 -> 7.
- A block with residual stream x, time modulation m = blocks.N.modulation + time_projection(time_embedding(t)) split
  into six 512-vectors (shift1, scale1, gate1, shift2, scale2, gate2):
    h = norm1(x) * (1 + scale1) + shift1                       (norm1, norm2: no parameters)
    self-attention of the action tokens (self_attn.q/k/v, norm_q, norm_k, o) over their own keys and values and
    over the cached keys and values of a video branch (the world model; computed once per observation, frozen,
    not editable):   x = x + gate1 * self_attn.o(attention)
    cross-attention to the instruction:   x = x + cross_attn.o(attention(cross_attn.q(norm3(x)), text keys, values))
    feed-forward:   a = gelu(ffn.0(norm2(x) * (1 + scale2) + shift2));   x = x + gate2 * ffn.2(a)
- The video branch has its own 4 loops; the cache has one set of keys and values for every block of every loop.
  With k loops the action expert runs pre, then k loops of the core, then coda; by default its r-th executed loop
  reads the video cache of loop 4 - k + r (the last k). With 4 loops this is the trained model.
{alignment}- Measured before your session, closed loop on LIBERO (share of successful episodes): 4 loops 95.7%, 3 loops 93.8%,
  2 loops 61.5%, 1 loop 11.5%. More denoising steps do not repair 2 loops (64.8% with 10 steps).

THE DATA
- A record is one query observation from an episode of the unchanged 4-loop policy on one of the 40 LIBERO tasks
  (suites libero_spatial, libero_object, libero_goal, libero_10), with initial states that are not the benchmark's
  evaluation states. Queries of one episode are not independent: statistics cluster by episode.
- FIT: {cfg['counts']['fit']} records ({cfg['counts']['fit_episodes']} episodes, 5 per task), yours to use. Record ids look like
  lib:libero_goal_task3/e2/q5 (task file, episode, query number).
- Reserved records of other episodes of the same tasks exist; you never see them, and requests naming them are refused.'''\
        + (f'''
- SHIFT: {shift} records from LIBERO-Plus, the same tasks under perturbations (camera viewpoint, lighting, background,
  object layout, robot start, sensor noise, reworded instruction), yours to use for measuring; ids start with plus:.
  A second, reserved set of such records is the guard of the pass rule.''' if shift else '') + f'''

HOW YOU WILL BE JUDGED
- For a record, mae is the mean absolute difference between the chunk of a set of weights run with {k} loops and the
  chunk of the unchanged model with 4 loops, over the 10 executed actions, same noise. grip is the share of those 10
  actions whose open/close gripper command agrees. The spread between two 4-loop chunks from different noise is about
  {census['noise_gap']:.4f} mae: nothing can be expected below that.
- Two references, both with {k} loops: "original", the unchanged weights, and "gain", the unchanged weights with the
  core's total update multiplied by one scalar g = {census['gain']:g} chosen on FIT (state after the core = state
  before it + g * the core's change). gain is the cheapest possible repair; an edit that does no more than rescale the
  update gains against original and nothing against gain.
- The pass rule, applied once at the end of the session to your current edit on the reserved records (differences
  are edit minus reference, paired per record, standard error se clustered by episode):
    (a) d.mae against original < -2 se
    (b) d.mae against gain < -2 se
    (c) d.grip against original >= -1 se'''\
        + ('''
    (d) on the reserved perturbed records: d.mae against original <= 0, and no non-finite action anywhere''' if shift else '''
    (d) no non-finite action anywhere''') + f'''
- You then see the result and decide SUBMIT or WITHDRAW. A submitted edit is afterwards tested where it matters:
  closed loop in the simulator with {k} loops, on the benchmark's own initial states and under perturbations, against
  the unchanged model with {k}, 3 and 4 loops. mae is a proxy for that; an edit that lowers mae by a lot with a
  large, fragile change of the weights may fail there. Prefer the smallest change that does the job.

WHAT YOU HAVE
- A Python kernel on a CPU (no model, no GPU): variables persist between your code runs. Names it starts with:
{HELPERS}
  The parameters: 338 tensors, 105M values. Per block N in 0..11: self_attn.q/k/v/o (weight, bias), self_attn.norm_q/
  norm_k (weight), cross_attn.q/k/v/o, cross_attn.norm_q/norm_k, norm3 (weight, bias), ffn.0 (2048 x 512), ffn.2
  (512 x 2048), modulation (1 x 6 x 512); and action_encoder, time_embedding.0/.2, time_projection.1, head,
  text_embedding. Linear weights are [out, in]. An edit replaces whole tensors; it is active wherever the parameter is
  used, so a core tensor changes in every executed loop. Not editable: text_embedding and cross_attn.k/v/norm_k
  (the text keys and values are computed once per observation outside the edited pass).
- Forward requests, run on a GPU for you (each takes one to a few minutes):
    score  {{"type": "score", "records": R, "sides": ["edit", "<variant label>", ...], "seeds": [42]}}
           R is "fit", "shift", a list of record ids, {{"tasks": ["libero_goal_task3", ...]}}, or
           {{"sample": n, "seed": s, "from": "fit"}} (whole episodes, about n records). One request is all FIT or all
           SHIFT. A side is "edit" (the current edit), a variant label, or {{"side": "edit", "loops": 3}} to run a
           side with another number of loops (name shown as edit@3; "original" may be used the same way). original
           and gain with {k} loops are always added. You get a table per suite (per perturbation category for SHIFT)
           and pooled: mae, grip, d.mae(se) and d.grip(se) against original, dG.mae(se) against gain; the rows go to
           pass_<n>.npz (load_pass(n)). "seeds": [42, 43] also scores another noise draw (columns in the arrays;
           the table shows seed 42, and a line for seed 43). Add "chunks": true to get the action chunks and the
           4-loop target in the arrays.
    read   {{"type": "read", "side": "original" | "edit" | "<variant>", "loops": k, "records": R, "what": [...],
            "tokens": "mean" | "all", "teacher": false}}
           hidden states to read_<n>.npz (load_read(n)). what: "pre" (after block 2), "loop" (after each executed
           loop), "core_out", "coda_out", "z" (the chunk entering a step), "chunk", "target" (the 4-loop chunk), and
           for a block b: "out.b" (its output), "mid.b" (the stream before its feed-forward part), "a.b" (the input
           of ffn.2, width 2048), "gate.b" (gate2; one row, it does not depend on the record). Keys are
           "<what>.s<step>" with ".r<executed loop>" for core blocks and "loop"; arrays are [n, width] for the mean
           over the 32 tokens or [n, 32, width] for "all" (float16; at most {b['read_values']:.0e} values per request).
           "loops": 4 on side "original" reads the trained pass that the edit should reproduce. "teacher": true starts
           every denoising step from the 4-loop pass's own input, so that states of the two passes are comparable at
           step 1.
    finish {{"type": "finish"}}   ends the work: the pass rule is applied to the current edit, then you decide.
- A file notes.md in the kernel's directory for your notes. When the conversation gets long it is restarted, and
  you get back this text, the end of notes.md, the counters and the request log; nothing else survives. Write down
  what you established, with numbers, as you go.

HOW TO WORK
1. Look before you edit. Where do the 2-loop and the 4-loop pass part ways (which states, which step, which loop,
   which tasks), and how large is the gap in the directions the coda and the head read?
2. Test causally. That a quantity differs between the passes does not show that changing it repairs the actions.
   Change a component or a direction and check that mae moves as you predicted, at several strengths (a dose
   response), with a control beside it: a random direction or component of matched norm.
3. Judge every edit by the paired differences and their standard errors, not by one table's means. Keep part of FIT
   aside from the start (whole episodes), build edits on the rest, and judge them on the part you kept aside.
4. Start small: one tensor or a few, at a moderate strength. Widen only what the measurements support, and test the
   parts of a combined edit separately; keep only the parts your tests support.''' + ('''
5. Measure SHIFT for every candidate you consider keeping: the guard is measured on other records of the same kind.''' if shift else '') + f'''
6. Mind the second reference: compare with gain, not only with original.
7. Use the whole session. Unused turns and budget are worth nothing; finish when the budgets are nearly used or
   nothing worth a turn is left.

RULES
- Allowed: reading tensors and states, closed-form linear algebra on them (least squares, eigendecompositions, SVD,
  projections), and writing tensors. Not allowed: gradient descent or any other iterative optimizer on the weights.
- Do not open files outside the kernel's directory.

BUDGETS
- {b['turns']} replies, {b['forward_requests']} forward requests, {b['record_forwards']:,} record-forwards (a score costs records x
  requested sides x seeds; a read costs its records), {b['code_runs']} code runs of at most {b['code_seconds']} s each, and a limit
  on the editor's cost that you are told when it is near. The counters are shown after every reply.

AT THE END
After finish (or when a budget runs out) the pass rule is applied to the current edit and you see its table once.
Reply with one line, SUBMIT or WITHDRAW. With no current edit there is nothing to submit.

EACH REPLY
A few sentences of reasoning, then exactly one fenced block: ```python (code for the kernel) or ```json (one
request). The block closes with ``` on a line of its own, with nothing after it.

YOUR STARTING CENSUS (the unchanged weights on all of FIT{' and SHIFT' if shift else ''}; arrays in load_pass("census"))
{census['text']}
'''
