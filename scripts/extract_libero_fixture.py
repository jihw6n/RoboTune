"""Extract a small, fixed set of real LIBERO observations used as RoboTune's evaluation inputs.

Source: `lerobot/libero` (Apache-2.0), the dataset `lerobot/smolvla_libero` was fine-tuned on.
Episodes are sampled evenly across the dataset so the observations cover different tasks; only the
video files containing those episodes are downloaded (~50 MB per episode) into the HF dataset cache.

Run once (extra decode deps are not project dependencies):

    uv run --with av --with pyarrow --with pandas --with huggingface_hub --with numpy \
        python scripts/extract_libero_fixture.py --cache-dir /work1/dataset

Output: src/robotune/assets/libero_obs_v1.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "lerobot/libero"
CAMS = ("observation.images.image", "observation.images.image2")
HORIZON = 50


def fetch(path: str, cache_dir: str | None) -> str:
    return hf_hub_download(REPO, path, repo_type="dataset", cache_dir=cache_dir)


def decode_at(video_path: str, timestamp: float, fps: float) -> np.ndarray:
    """Decode the frame closest to `timestamp` (seconds from the start of the video file)."""
    target = round(timestamp * fps)
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        # Jump to the keyframe at or before the target, then decode forward to the exact frame.
        container.seek(max(int((timestamp - 0.5) / stream.time_base), 0), stream=stream, backward=True)
        for frame in container.decode(stream):
            idx = round(float(frame.pts * stream.time_base) * fps)
            if idx == target:
                return frame.to_ndarray(format="rgb24")
            if idx > target:
                break
    raise RuntimeError(f"frame {target} (t={timestamp:.2f}s) not decoded from {video_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None, help="HF dataset cache (e.g. /work1/dataset)")
    ap.add_argument("--num-episodes", type=int, default=8)
    ap.add_argument("--out", default="src/robotune/assets/libero_obs_v1.npz")
    args = ap.parse_args()

    info = json.load(open(fetch("meta/info.json", args.cache_dir)))
    fps = float(info["fps"])
    episodes = pd.read_parquet(fetch("meta/episodes/chunk-000/file-000.parquet", args.cache_dir))
    tasks = pd.read_parquet(fetch("meta/tasks.parquet", args.cache_dir))
    task_by_index = {int(row["task_index"]): str(name) for name, row in tasks.iterrows()}

    # Evenly spaced episodes; episodes are grouped by task, so this covers distinct tasks.
    candidates = np.linspace(0, len(episodes) - 1, args.num_episodes * 3).round().astype(int)
    phases = (0.10, 0.45, 0.75)  # early / middle / late part of the motion
    rows, seen_tasks = [], set()
    images = {cam: [] for cam in CAMS}
    for ep_idx in candidates:
        if len(rows) == args.num_episodes:
            break
        ep = episodes.iloc[int(ep_idx)]
        chunk_i, file_i = int(ep["data/chunk_index"]), int(ep["data/file_index"])
        df = pd.read_parquet(fetch(f"data/chunk-{chunk_i:03d}/file-{file_i:03d}.parquet", args.cache_dir))
        ep_df = df[df["episode_index"] == int(ep["episode_index"])].sort_values("frame_index").reset_index(drop=True)
        length = int(ep["length"])
        assert len(ep_df) == length, (len(ep_df), length)
        task = task_by_index[int(ep_df.loc[0, "task_index"])]
        if task in seen_tasks:
            continue
        seen_tasks.add(task)
        frame = min(int(length * phases[len(rows) % len(phases)]), length - 1)
        actions = np.stack(ep_df["action"].to_numpy()).astype(np.float32)
        chunk = actions[frame : frame + HORIZON]
        valid = len(chunk)
        if valid < HORIZON:  # pad with the last action, like LeRobot's action padding
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], HORIZON - valid, axis=0)])
        for cam in CAMS:
            video = fetch(
                f"videos/{cam}/chunk-{int(ep[f'videos/{cam}/chunk_index']):03d}/file-{int(ep[f'videos/{cam}/file_index']):03d}.mp4",
                args.cache_dir,
            )
            images[cam].append(decode_at(video, float(ep[f"videos/{cam}/from_timestamp"]) + frame / fps, fps))
        rows.append(
            {
                "episode_index": int(ep["episode_index"]),
                "frame_index": frame,
                "episode_length": length,
                "task": task,
                "state": np.asarray(ep_df.loc[frame, "observation.state"], dtype=np.float32),
                "gt_actions": chunk,
                "gt_valid": valid,
            }
        )
    if len(rows) < args.num_episodes:
        raise RuntimeError(f"only found {len(rows)} distinct-task episodes")
    images = {cam: np.stack(v) for cam, v in images.items()}
    for cam in CAMS:
        print(cam, images[cam].shape, images[cam].dtype, "mean", images[cam].mean().round(1))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        image=images[CAMS[0]],  # agent-view camera, uint8 HWC
        image2=images[CAMS[1]],  # wrist camera, uint8 HWC
        state=np.stack([r["state"] for r in rows]),
        gt_actions=np.stack([r["gt_actions"] for r in rows]),
        gt_valid=np.array([r["gt_valid"] for r in rows], dtype=np.int32),
        task=np.array([r["task"] for r in rows]),
        episode_index=np.array([r["episode_index"] for r in rows], dtype=np.int32),
        frame_index=np.array([r["frame_index"] for r in rows], dtype=np.int32),
        meta=np.array(json.dumps({"source": REPO, "license": "apache-2.0", "fps": fps, "horizon": HORIZON})),
    )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) with {len(rows)} observations")
    for r in rows:
        print(f"  ep {r['episode_index']:4d} frame {r['frame_index']:3d}/{r['episode_length']:3d}  {r['task']}")


if __name__ == "__main__":
    main()
