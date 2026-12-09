# Feasibility: System-One judges we can run (Jev API, open decision models, RoboJev)

Checked 2026-12-09 against vendor pages, model cards, the Hugging Face API, repositories and local disk. No weights
were downloaded, nothing was installed, no GPU job was run, no `.env` or key was read.

**Verdict: ready** for the open 0.8B-9B judges on one RTX A6000 (weights, env and a working HTTP judge are already on
local disk and were run on server01 in November). **Possible with work** for Jev (needs an API key cleared for this
project and the experimental image header) and for RoboJev-27B (server03 only, new vLLM env). No judge of any kind has
been trained or tested on "how many loops does this state need"; that part is ours to build.

## 1. Jev (TypeSafe, closed API)

| Fact | Value | Source |
|---|---|---|
| Model ids | `jev-1.14.0` (from 14 Oct 2026), `jev-1.13.0`; aliases `jev-latest` and `jev-preview` both point to 1.14.0 | https://docs.typesafe.ai/models.md (re-fetched today) |
| Endpoint | `POST https://api.typesafe.ai/v1/systemone`, body `{model, state, questions{type: choice/score/noul/box}}` | same page; https://docs.typesafe.ai/concepts/system-one.md |
| Price | $0.042 per million input tokens, output free, images billed as input tokens at the same rate | https://typesafe.ai/pricing ; https://docs.typesafe.ai/images.md |
| Context | 64k per request / 32k per question; 262k with header `TypeSafe-Danger-Zone-Long-Context: true` | https://docs.typesafe.ai/models.md |
| Images | PNG/JPEG stills on both 1.13 and 1.14, anywhere in state / instructions / criteria; needs header `TypeSafe-Danger-Zone-Images: true`; labelled "dreamer-ready", not production; each side 280-1568 px (smaller is rejected, not resized); no video | https://docs.typesafe.ai/images.md |
| Image token count | not documented ("guidance soon") | https://docs.typesafe.ai/images.md |
| Also on OpenRouter | `typesafe/jev-1.14`, `typesafe/jev-1.13`, text+image, same $0.042/M | https://openrouter.ai/api/v1/models?output_modalities=decisions |
| Latency, text | 0.52 s per decision, about $0.00008 each (terminal-agent states) | lit/txt/2610.24649.txt lines 34, 249 |
| Latency, text | mean 0.36 s per request at 32 concurrent, 630 tokens per request, 346,009 requests for $9.15 | lit/txt/2609.37647.txt sec. 4.7, Table 6 |
| Latency, text | p50 321 ms, $0.052 per 1,000 requests | lit/txt/2610.21244.txt Table 1 |
| Latency, 4 robot frames | median 0.72 s, $0.094 per 1,000 answers (4 frames, 288 px short side, Jev 1.13 and 1.14) | https://huggingface.co/datasets/josefchen/RoboJev-evals `summary.json` |
| Latency, up to 15 frames | P50 / P95 0.328 / 0.581 s per request (13 recent frames + 2 references) | lit/txt/2611.40847.txt Table 5, sec. 5.1 |
| Latency, one 1024x576 frame | median 0.54 s per frame over 1-2 requests | https://docs.typesafe.ai/cookbooks/feeder_watch.md |
| Known weak spots | numbers, counting, dates, indirection, option order; "may become less accurate as a request gets longer" | https://docs.typesafe.ai/model-jaggedness.md |
| Robot-video quality, zero-shot | success detection from 4 frames: AUROC 0.975 (SO-101), 0.841 (unseen labs); balanced accuracy 82.9 / 72.1 | lit/txt/2610.33718.txt Table 3 |
| As online failure detector, zero-shot | "JEV direct": balanced accuracy 50-51.5%, recall 0-7.7% on four datasets; it only works inside OLED's rule + temporal layer (BA 83.0 / 71.0 / 69.7 on three sets, 54.1 on SAFE-Franka) | lit/txt/2611.40847.txt Table 3 |
| As controller | AUROC 0.78 but miscalibrated; raised agent cost 19% at equal pass rate | lit/txt/2610.24649.txt abstract |
| In sequential tasks | per-step calibration does not carry over; ALFWorld 35% against 54.5% for Qwen3.8-27B | lit/txt/2609.37647.txt Table 9, sec. 5 |

Derived (not a vendor figure): $0.094 per 1,000 four-frame answers means about 2,200 input tokens per request, so
roughly 500 tokens per 288-px frame. Two frames plus instruction and one question is then about 1.1-1.3k tokens,
about $0.00005 per decision; 10,000 decisions cost about $0.5.

## 2. Open decision models with weights

| Model | HF id | Size | Licence | Gated | Images | Reported latency | Source |
|---|---|---|---|---|---|---|---|
| karpo-decision 0.8B / 2B / 4B / 9B (Qwen3.5) | `MachinePulseAI/karpo-decision-{0.8B,2B,4B,9B}` | 1.7 / 4.5 / 9.1 / 16.8 GB | Apache-2.0 | no | yes, at `state.viewport_screenshot` and `images` (Qwen checkpoints do not take images placed inside text); card says image inputs "were not evaluated" | text requests, median / mean per request: 53/65, 52/72, 72/123, 71/155 ms plain; 8/31, 11/41, 19/87, 31/130 ms with `--graphs`. GPU for this table not stated (the quantisation table in the same README is on one RTX PRO 6000 Blackwell) | HF API; https://huggingface.co/MachinePulseAI/karpo-decision-4B ; https://github.com/machinepulse-ai/karpo-decision README (commit fd8c6f3) |
| karpo-decision 12B / 31B (Gemma 4) | `MachinePulseAI/karpo-decision-12B`, `-31B`, `-31B-FP8`, `-31B-NVFP4` | 24.0 / 62.6 GB (FP8 33.3, NVFP4 20.5) | Apache-2.0 | no | yes, also placed images; up to 560 tokens per image | 57/214 and 114/510 ms | same README |
| karpo-decision-27B-act | `MachinePulseAI/karpo-decision-27B-act` | 52.2 GB | Apache-2.0 | no | browser-agent action model, not relevant here | - | HF API, model card |
| Jeff 1.1 (recipe paper 2610.17205) | `jgeuter/Jeff-1.1-Qwen-4B`, `-Medium` (Gemma 12B), `-Qwen-27B`, `-Large` (Gemma 31B) | 9.2 / 25.4 / 56.4 / 64.4 GB | CC BY-NC 4.0 | no | no image input mentioned in card or paper (text only) | 4B: 0.049 s median on one H200; Large: 58 ms | HF API; https://huggingface.co/jgeuter/Jeff-1.1-Qwen-4B ; lit/txt/2610.17205.txt line 378; code https://github.com/j-geuter/Jeff |
| Recipe result | zero-shot letter readout of Gemma 4 31B scores 79.6 against 80.1 for Jev; LoRA + head adds up to 9.4 points (31B: 89.0); the 4B scores 79.3 | - | - | - | - | - | lit/txt/2610.17205.txt abstract, sec. 5 |
| pplx-decider-flash v1.2 (4B) | `perplexity-ai/pplx-decider-flash-v1.2` | 9.1 GB | Apache-2.0 | no | yes, `images` list, cap 1.6 MP (about 1,600 positions), min 65,536 px | not on card; via API 0.83 s | HF API; model card; RoboJev-evals `summary.json` |
| Intern-Decision 0.8B / 2B / 4B | `internlm/Intern-Decision-{0.8B,2B,4B}` | 1.7 / 4.5 / 9.1 GB | Apache-2.0 | no | yes, up to 8 images | 34 / 33 / 44 ms per query on one RTX 4090; 0.083 s with 4 robot frames | HF API; https://huggingface.co/internlm/Intern-Decision-4B ; RoboJev-evals `summary.json` |
| Decision-2.0 Kai 0.6B / Nox 4B | `vllm-sr/Decision-2.0-Kai-0.6B`, `-Nox-4B` | 1.5 / 9.7 GB | Apache-2.0 | no | not checked | p50 72 / 114 ms | HF API; lit/txt/2610.21244.txt Table 1 |
| **RoboJev-27B** (2610.33718) | `josefchen/RoboJev-27B` | 54.7 GB bf16 | Apache-2.0 | no | yes: instruction + 10 primary-camera frames (288 px short side) + last frame of other cameras; one `true`/`false` readout = P(task completed) | 0.257 s median on one H100; "requires 1x 80 GB GPU" | HF API; model card; `decision.json`, `robojev.py` in the repo; lit/txt/2610.33718.txt |
| RoboJev base | `autotrust/JEV-27B-VL` | 56.0 GB | Apache-2.0 | no | yes, general typed questions over images | not stated | HF API |
| RoboJev-4B variants | not released (only in the result tables; `author=josefchen` lists one model) | - | - | - | - | - | https://huggingface.co/api/models?author=josefchen |
| JevAny-Robotics-4B-LoRA | `SimpleJev/JevAny-Robotics-4B-LoRA` (adapter + head on `Qwen/Qwen3.5-4B`) | 0.09 GB + 8.8 GB base | CC BY-NC-SA 4.0 | no | yes, images and video frames; progress, 1-5 score, success, failure mode | median 83-165 ms per item on one A100-40GB | HF API; model card; code https://github.com/BruceSheng1202/JevAny |
| robo-jev 2B (Steerix) | `Steerix-org/robo-jev-2b` (+ `-lora`) | 3.8 GB | Apache-2.0 | no | no, text only (vision tower removed); trained on simulated physical judgment | about 50 ms short request on one L4 | HF API; model card |
| RoboJEV LIBERO-Spatial 0.6B | `shijianjian/robojev-libero-spatial` | 2.4 GB | none stated | no | no, text scene description from simulator poses; drives the arm 45-46/50; hosted Jev zero-shot 3/10 | one action per 0.25 s | model card |
| Robometer-4B | `robometer/Robometer-4B`, `aliangdw/Robometer-4B-LIBERO` | 8.9 / 9.2 GB | Apache-2.0 | no | video; per-frame progress and success | not stated | HF API; model cards |

Zero-shot robot success detection, 4 frames, same episodes (lit/txt/2610.33718.txt Table 3; AUROC SO-101 / unseen
labs): JEV-27B-VL 0.983 / 0.880, Jev 1.14 0.975 / 0.841, pplx-decider-flash-v1.2 (4B) 0.915 / 0.848,
Intern-Decision-4B 0.772 / 0.808, Robometer-4B 0.777 / 0.818. RoboJev-27B (10 frames) 0.993 / 0.890. The karpo family
was not in that comparison.

System1-Arena (2610.21244; code https://github.com/TianyuCodings/S1-Arena, Apache-2.0; data
`C-Tianyu/S1-Arena`, open, licence "other"): 92,125 questions, 105 tasks, 138 closed-loop environments. Per domain,
the best System-One model trails the best model (a reasoning LLM) by 0.5-6 points on filtering, retrieval, dialogue,
safety, classification and routing, and by 9-13 points on knowledge, structured data, code and forecasting (Figure 3;
forecasting 48.3% against 61.6%). Robotics and driving
are present (Meta-World, Gymnasium MuJoCo, highway-env, PyFlyt; 2,992 static embodied questions), but the harness
"converts the current state and interaction history into text": no images, no video. In closed loops the four small
System-One models reach at most 3.1% success; Jev on Meta-World solves reach, drawer-close and window tasks and 0%
of pick-place, push and peg-insert (Table 5).

OLED (2611.40847): Jev through the official API as visual assessor, one call per monitoring window with all
questions. Code link in the PDF (https://github.com/xinshangqiu/OLED) is not publicly readable today (git asks for
credentials, raw README 404).

**None of these papers or cards uses Jev or an open decision model to set loop count, denoising steps, replan
interval or K/V reuse of a WAM, and none rewrites weights** (grep over the six texts; closest are OLED, a failure
monitor, and RoboJEV-LIBERO, where the decision model is the policy).

## 3. Already on local disk (`/mnt/disk1/hanqim2/models`, `du -sh`, nothing modified)

karpo-decision-0.8B 1.7G, -2B 4.2G, -4B 8.5G, -9B 16G, -12B 23G; pplx-decider-flash-v1.2 8.5G; Qwen3.5-4B 8.8G
(base for JevAny-Robotics LoRA), Qwen3.5-9B 19G, Qwen3.5-27B 52G (+ Qwen3.5-27B-chain1 2.1G); Qwen3-VL-2B/4B/8B-Instruct 4.0G / 8.3G / 17G
(+ Eagle3 heads 262M / 763M); Qwen3-8B 16G, Qwen3-1.7B 3.8G, Qwen2.5-1.5B-Instruct 2.9G; other projects' fine-tunes
(indomain_* 6 x 4.0G, rewardjev_sft_policy_merged 4.0G, geneval 1.9G). Not on disk: karpo-31B, RoboJev-27B,
JEV-27B-VL, Jeff, Intern-Decision, JevAny adapter.

- Env: `/mnt/disk1/hanqim2/envs/karpo` (Python 3.12.16, torch 2.14.1+cu126, transformers 5.24.1,
  flash-linear-attention 0.6.0, karpo_decision 0.1.0 at commit c52d350; twin `envs/karpo_s2`). cu126 has no sm_120
  kernels, so this env is for the A6000s, not server03.
- Working judge server: `/mnt/disk1/hanqim2/reward-jev/pilot/karpo_server.py` (image + goal + one noul question).
- Local survey `/mnt/disk1/hanqim2/scientific-jev/OPEN_DECISION_MODELS.md` (17 Nov): 300 Decision Index entries, 269
  open; Jev 1.13 = 59.22, karpo-31B 73.86; its re-test found leaderboard score a poor predictor on a new domain. It
  says scientific-jev calls the Jev API pinned to `jev-1.13.0`, so an account exists; whether this project may use it
  was not checked.

## 4. Cheapest input for a loop-budget decision, and seconds per decision on one A6000

Request, once per action chunk: `images` = current third-person frame and wrist frame (LIBERO renders 256x256: Jev
rejects sides under 280 px, so upscale to 288; open models take them as they are); `state` = instruction, chunk index,
gripper open/closed and the previous chunk's budget in words (Jev and its clones are weak on raw numbers); questions
in the same pass = one `choice` over the budgets (for LoopedWAM-E: Ka in {1,2,4}) or several `noul` probes (near
contact? target occluded? fine alignment needed?) whose probabilities feed a small ridge or logistic head trained on
measured gain.

| Judge | Seconds per decision | Basis |
|---|---|---|
| karpo-decision 0.8B / 2B / 4B / 9B, one screenshot (request builder caps it at 1024 px) + goal + history + 1 noul | 0.18 / 0.30 / 0.36 / 0.36 s per request, end to end through the local HTTP judge (1,791 requests in 325 / 543 / 643 / 640 s), image decoding included, batched by the client, no `--graphs` | measured on a server01 A6000, 24 Nov: `/mnt/disk1/hanqim2/reward-jev/logs/chain_karpo_screen.log`, `chain_karpo_screen_9B.log` |
| same models, two 256-288 px frames, single request | not measured; fewer image tokens than a screenshot, so expected below the row above | - |
| same models, text only | not measured on A6000; vendor medians 8-72 ms on unstated hardware | karpo-decision README |
| GPU memory | 2B: 6 GB loaded, 11 GB while scoring 48 items | `/mnt/disk1/hanqim2/reward-jev/BATCH2_PLAN.md` line 14 |
| pplx-decider-flash-v1.2, Intern-Decision, JevAny-4B on A6000 | not measured | - |
| Jev API, two frames | not measured; 0.33-0.72 s reported for 1-15 frames, about $0.00005 | section 1 |

## Blockers and risks

1. Judge latency against what it can save. LoopedWAM-E takes 24.7-86.2 ms per query on an H100, so the most a
   per-chunk rule can save is about 60 ms; every image judge here costs 80-720 ms. An image judge only pays on slow
   WAMs (Fast-WAM's three variants take 190-810 ms per call), if called every k chunks, or if used offline to label
   states for a cheap probe on the policy's own features.
2. Nothing is trained for the question. Zero-shot evidence is negative for control: direct Jev failure detection is
   at chance (OLED Table 3), Jev as agent controller added cost (2610.24649), small System-One models fail closed
   loops (S1-Arena). Expect to need labels from measured loop gain and a small head or LoRA.
3. Jev images are experimental (header, format may change), image token cost is undocumented, API access for this
   project is unconfirmed, and network latency of 0.3-0.7 s rules it out inside a real-time loop.
4. RoboJev-27B does not fit a 48 GB A6000 (54.7 GB bf16, "1x 80 GB GPU"); it needs a server03 Blackwell card and a
   vLLM build that knows `qwen3_5` (config saved with transformers 5.14.1; local `envs/vllm0191` has transformers
   5.5.4, so probably a new env; not verified). It answers "was the task completed", from 10 frames of a whole
   attempt, not a per-state question. No RoboJev-4B is released.
5. karpo Qwen checkpoints: image input is unevaluated by the authors; on our own GUI screening the 0.8B is near
   useless (AUROC 0.67) and the 9B good (0.84) (`reward-jev/results/screen_karpo.md`), so size matters for images.
   Robot frames are out of distribution for all of them except RoboJev / JevAny / Robometer.
6. Licences: Jeff (CC BY-NC 4.0) and JevAny-Robotics (CC BY-NC-SA 4.0) are non-commercial; fine for research.
7. Judges for SAPIEN benchmarks on server03 need a torch cu128+ env (the karpo env is cu126), or the judge stays on
   server01 and is called over the network.
8. Not checked: GitHub stars and issue trackers (unauthenticated API quota was exhausted), S1-Arena and JevAny code
   internals, OLED code (not readable).

Cached pages and cards from this check are in `tmp/feas/judges/` (3.7 MB, git-ignored); the karpo-decision clone left
there by the earlier run was deleted.
