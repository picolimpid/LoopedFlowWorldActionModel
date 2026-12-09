#!/usr/bin/env python3
"""Save the current front-camera image of every navhard stage-one scene as a JPEG (input for judge.py).

    PYTHONPATH=$LOOPDRIVE_ROOT/.deps/navsim-navhard python export_frames.py --data $EVAL_LAYOUT --out frames/

Uses NAVSIM's own SceneLoader with only the front camera of the current frame switched on. Writes
<out>/<token>.jpg and <out>/index.csv (token, file). NOT RUN by its author: no navhard data was available; the
loader call mirrors `evaluation_loader` in LoopDrive's evaluate_loopdrive.py.
"""
import argparse
import csv
from pathlib import Path

import navsim
from hydra.utils import instantiate
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader
from omegaconf import OmegaConf
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="LoopDrive evaluation layout YAML")
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=1024, help="resize to this width (keeps the aspect ratio)")
    p.add_argument("--history-frames", type=int, default=4, help="num_history_frames of the scene filter")
    a = p.parse_args()
    layout = OmegaConf.load(a.data)["navhard_two_stage"]
    upstream = Path(navsim.__file__).resolve().parent.parent
    filters = upstream / "navsim/planning/script/config/common/train_test_split/scene_filter"
    scene_filter = instantiate(OmegaConf.load(filters / "navhard_two_stage.yaml"))
    current = a.history_frames - 1   # index of the current frame in the history
    off = dict(cam_l0=False, cam_l1=False, cam_l2=False, cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False,
               lidar_pc=False)
    loader = SceneLoader(data_path=Path(layout.logs), original_sensor_path=Path(layout.sensors),
                         synthetic_sensor_path=Path(layout.synthetic_sensors),
                         synthetic_scenes_path=Path(layout.synthetic_scenes), scene_filter=scene_filter,
                         sensor_config=SensorConfig(cam_f0=[current], **off))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for token in sorted(loader.tokens_stage_one):
        image = loader.get_agent_input_from_token(token).cameras[-1].cam_f0.image
        if image is None:
            raise SystemExit(f"{token}: the loader returned no front-camera image; check --history-frames")
        picture = Image.fromarray(image)
        picture = picture.resize((a.width, round(picture.height * a.width / picture.width)))
        picture.save(out / f"{token}.jpg", quality=90)
        rows.append((token, f"{token}.jpg"))
    with open(out / "index.csv", "w", newline="") as handle:
        csv.writer(handle).writerows([("token", "file")] + rows)
    print(f"{len(rows)} frames -> {out}")


if __name__ == "__main__":
    main()
