# What this project has put on disk1, and when to delete it

The user's rule (2026-12-09): downloads are allowed, and are deleted when the experiments that need them are done.
Everything is under `/mnt/disk1/hanqim2/`. Paths are relative to the repository unless they start with `/`.

| Item | Path | Size | Source | Needed for | Delete when |
|---|---|---|---|---|---|
| LoopedWAM and LoopedWAM-E, LIBERO checkpoints | `models/LoopedWAM/` | 4.8 GB | huggingface.co/anhdao69/LoopedWAM (Apache-2.0); SHA-256 verified | all LIBERO-family experiments | Arms A-C are finished |
| Wan2.1 VAE, UMT5-XXL text encoder, tokenizer | `models/Wan2.1-T2V-1.3B/` | 12 GB | huggingface.co/Wan-AI/Wan2.1-T2V-1.3B (Apache-2.0) | image encoding (VAE, 0.5 GB); the text encoder (11.4 GB) only to encode new instructions | text encoder: once all instructions are cached in `data/text_cache`; VAE: with the checkpoints |
| LIBERO code, task files and initial states | `ext/LIBERO/` | 0.64 GB | github.com/Lifelong-Robot-Learning/LIBERO (MIT) | simulation | end of project |
| LoopedWAM code | `ext/LoopedWAM/` | 1 MB | github.com/anhdao69/LoopedWAM at 51aac25 (MIT) | model code | end of project |
| Instruction embeddings | `data/text_cache/` | 41 MB | computed here | evaluation | end of project |
| Python environment (simulators, torch 2.7.1+cu128) | `/mnt/disk1/hanqim2/envs/lwam_sim` | 8.2 GB | pip | everything | end of project |
| OSMesa libraries | `/mnt/disk1/hanqim2/envs/lwam_osmesa` | 0.37 GB | conda-forge | software rendering on server01 | end of project |

Planned, not downloaded yet: LIBERO-Plus assets (6.4 GB) for Arm A; RoboCasa-GR1 (about 21 GB) only if Arm A
reaches it. The driving data (about 41 GB for LoopDrive on navhard) is **not** downloaded here: `driving/` holds code for a
collaborator.

Removed so far: about 6 GB of repositories cloned for the feasibility checks (2026-12-09).
