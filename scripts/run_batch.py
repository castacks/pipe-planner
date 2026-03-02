#!/usr/bin/env python3
import subprocess
from pathlib import Path

MAP_STARTS = {
    "50052749": [(818, 580), (668, 730)],
    "50052750": [(818, 579), (668, 729)],
    "50010535_PLAN1": [(765, 564), (645, 1020)],
    "50010535_PLAN2": [(765, 564), (636, 1020)],
    "50010536_PLAN3": [(757, 507), (650, 1020)],
    "50015847": [(927, 544), (720, 1189)],
    "50015848": [(900, 547), (718, 1174)],
}

MODES = ["pipe", "mapex", "nbv-2d"]

EXCLUDE = {
    ("50052749", (818, 580)): {"pipe", "nbv-2d"},
}


def should_skip(map_id, pose, mode):
    return mode in EXCLUDE.get((map_id, pose), set())


def main():
    repo_root = Path(__file__).resolve().parents[1]
    explore_script = repo_root / "pipe_scripts" / "explore.py"

    for map_id, poses in MAP_STARTS.items():
        for pose in poses:
            for mode in MODES:
                if should_skip(map_id, pose, mode):
                    print(f"Skipping {map_id} pose {pose} mode {mode} (excluded)")
                    continue

                cmd = [
                    "python",
                    str(explore_script),
                    "--collect_world_list",
                    map_id,
                    "--start_pose",
                    str(pose[0]),
                    str(pose[1]),
                    "--mode",
                    mode,
                ]

                print("=" * 80)
                print(f"Running map {map_id}, pose {pose}, mode {mode}")
                print("Command:", " ".join(cmd))
                print("=" * 80)

                result = subprocess.run(cmd)
                if result.returncode != 0:
                    print(
                        f"Run failed for map {map_id}, pose {pose}, mode {mode}. "
                        "Stopping batch."
                    )
                    return

    print("Batch collection complete.")


if __name__ == "__main__":
    main()

