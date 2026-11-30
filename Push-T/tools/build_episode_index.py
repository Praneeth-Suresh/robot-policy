"""Build the per-episode index of pusht_cchi_v7_replay.zarr.zip (issue #30).

The zarr holds ``data/{action, img, keypoint, n_contacts, state}`` and ``meta/episode_ends``
only. This reads the recorded ``state`` (agent xy, block xy, block angle) and writes one CSV
row per episode with its start state, final and maximum coverage and a success flag, using
the env's own coverage geometry. It does not replay: the recorded states are the data.

    python -m tools.build_episode_index data/pusht_cchi_v7_replay.zarr.zip out.csv

Run from ``Push-T/``. The CSV header records the dataset sha256, so a stale index is
detectable.
"""

import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.pusht_env import PushTEnv, pymunk_to_shapely  # noqa: E402

__all__ = ["episode_rows", "write_index", "COLUMNS"]

COLUMNS = ("episode", "first_step", "last_step", "length", "start_agent_x", "start_agent_y",
           "start_block_x", "start_block_y", "start_block_angle", "final_coverage",
           "max_coverage", "success", "reaches_090", "reaches_085")


def _coverage(env, goal_geom, state):
    env.block.angle = float(state[4])
    env.block.position = (float(state[2]), float(state[3]))
    block_geom = pymunk_to_shapely(env.block, env.block.shapes)
    return goal_geom.intersection(block_geom).area / goal_geom.area


def episode_rows(states, episode_ends):
    """One dict per episode. ``success`` is the env's own rule, coverage above 0.95 at some
    step. The human demonstrations rarely get that tight (their final block pose is within
    about 5 px of the goal, worth roughly 0.85-0.9), so ``reaches_090`` and ``reaches_085``
    give the looser criteria that experiments fall back on."""
    env = PushTEnv(render_action=False)
    env.reset()
    goal_geom = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
    rows, first = [], 0
    for index, end in enumerate(np.asarray(episode_ends, dtype=int)):
        chunk = np.asarray(states[first:end], dtype=float)
        covered = [_coverage(env, goal_geom, state) for state in chunk]
        rows.append({
            "episode": index, "first_step": first, "last_step": int(end) - 1,
            "length": int(end) - first,
            "start_agent_x": chunk[0, 0], "start_agent_y": chunk[0, 1],
            "start_block_x": chunk[0, 2], "start_block_y": chunk[0, 3],
            "start_block_angle": chunk[0, 4], "final_coverage": covered[-1],
            "max_coverage": max(covered), "success": max(covered) > env.success_threshold,
            "reaches_090": max(covered) > 0.90, "reaches_085": max(covered) > 0.85})
        first = int(end)
    return rows


def write_index(rows, path, dataset_sha256="unknown"):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        stream.write(f"# dataset_sha256={dataset_sha256}\n")
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv):
    import zarr

    dataset, out = Path(argv[1]), Path(argv[2])
    root = zarr.open(str(dataset), "r")
    rows = episode_rows(root["data"]["state"][:], root["meta"]["episode_ends"][:])
    write_index(rows, out, hashlib.sha256(dataset.read_bytes()).hexdigest())
    print(f"wrote {len(rows)} episodes to {out}")


if __name__ == "__main__":
    main(sys.argv)
