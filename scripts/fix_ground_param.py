#!/usr/bin/env python3
"""
Batch-fix ground_param.pkl for all processed nuScenes scenes.

Problem: COLMAP 3.9.1 bundle_adjuster does not support rig constraints,
causing ~50% of CAM_FRONT poses in ground_param.pkl to drift to positions
of other cameras (e.g. CAM_FRONT_LEFT).  This produces ground-height
oscillation and visible camera jitter during simulation.

Fix strategy (per scene):
  1. If meta_data_init.json exists (pre-COLMAP poses) → rebuild
     front_cam_poses from it.
  2. Otherwise → filter outlier poses in existing ground_param.pkl
     via median-deviation check on the y (height) coordinate.

Usage:
    python scripts/fix_ground_param.py                # fix all scenes
    python scripts/fix_ground_param.py scene-0167     # fix one scene
    python scripts/fix_ground_param.py --dry-run      # only report
"""

import argparse
import json
import os
import pickle
import shutil
import sys

import numpy as np


def extract_front_cam_poses(frames):
    poses = []
    for frame in frames:
        if "/CAM_FRONT/" in frame["rgb_path"]:
            poses.append(np.array(frame["camtoworld"]))
    return poses


def compute_commands(front_cam_poses, forecast=20, threshold=2.5):
    cmds = []
    n = len(front_cam_poses)
    for i in range(n):
        j = min(i + forecast, n - 1)
        inv_pose = np.linalg.inv(front_cam_poses[i])
        rel = inv_pose @ front_cam_poses[j]
        if rel[0, 3] > threshold:
            cmds.append(0)
        elif rel[0, 3] < -threshold:
            cmds.append(1)
        else:
            cmds.append(2)
    return cmds


def diagnose(cam_poses, label=""):
    """Detect COLMAP-corrupted poses via frame-to-frame position jumps.

    COLMAP corruption displaces a pose by ~1-2m in a single frame (the
    offset between two cameras on the rig).  Legitimate terrain variation
    (hills) produces smooth, gradual changes.  We flag frames where the
    position deviates significantly from the linear interpolation of its
    two neighbours.
    """
    n = len(cam_poses)
    if n < 3:
        return 0, n, 0.0, 0.0

    pos = cam_poses[:, :3, 3]  # (N, 3)
    interp = (pos[:-2] + pos[2:]) / 2  # expected mid-point
    actual = pos[1:-1]
    deviation = np.linalg.norm(actual - interp, axis=1)

    # Threshold: if a single frame jumps > 0.8m from the interpolated
    # midpoint of its neighbours, it's almost certainly COLMAP corruption
    # (vehicle at 50 km/h ≈ 7 m per 0.5s; inter-camera offset ≈ 1.7m)
    threshold = 0.8
    bad_inner = deviation > threshold
    n_bad = int(bad_inner.sum())
    max_dev = float(deviation.max()) if len(deviation) > 0 else 0.0
    med_y = float(np.median(cam_poses[:, 1, 3]))
    return n_bad, n, med_y, max_dev


def fix_scene(preproc_dir, asset_dir, dry_run=False):
    """Fix one scene.  Returns (scene_name, n_bad_before, n_total, action)."""
    scene_name = os.path.basename(preproc_dir)

    # --- load existing ground_param.pkl ---
    gp_preproc = os.path.join(preproc_dir, "ground_param.pkl")
    gp_asset = os.path.join(asset_dir, "ground_param.pkl") if asset_dir else None

    if not os.path.exists(gp_preproc) and (gp_asset and os.path.exists(gp_asset)):
        gp_source = gp_asset
    elif os.path.exists(gp_preproc):
        gp_source = gp_preproc
    else:
        return scene_name, 0, 0, "skip (no ground_param.pkl)"

    with open(gp_source, "rb") as f:
        old_poses, old_height, old_cmds = pickle.load(f)

    n_bad, n_total, _, _ = diagnose(old_poses)
    if n_bad == 0:
        return scene_name, 0, n_total, "ok"

    if dry_run:
        return scene_name, n_bad, n_total, "needs fix (dry-run)"

    # --- try meta_data_init.json first ---
    init_path = os.path.join(preproc_dir, "meta_data_init.json")
    front_info_path = os.path.join(preproc_dir, "front_info.json")

    if os.path.exists(init_path):
        with open(init_path, "r") as f:
            meta_init = json.load(f)
        new_poses_list = extract_front_cam_poses(meta_init["frames"])
        if len(new_poses_list) == n_total:
            new_poses = np.stack(new_poses_list)
            action = "rebuilt from meta_data_init.json"
        else:
            new_poses = _filter_outliers(old_poses)
            action = "filtered outliers (init frame count mismatch)"
    else:
        new_poses = _filter_outliers(old_poses)
        action = "filtered outliers (no meta_data_init.json)"

    # Recompute height from front_info.json if available
    if os.path.exists(front_info_path):
        with open(front_info_path, "r") as f:
            fi = json.load(f)
        height = fi["height"]
    else:
        height = old_height

    cmds = compute_commands(new_poses)

    n_bad_after, _, _, _ = diagnose(new_poses)

    # Backup and save
    for path in [gp_preproc, gp_asset]:
        if path and os.path.exists(path):
            bak = path + ".bak"
            if not os.path.exists(bak):
                shutil.copy2(path, bak)
            with open(path, "wb") as f:
                pickle.dump((new_poses, height, cmds), f)

    return scene_name, n_bad, n_total, f"{action} ({n_bad}→{n_bad_after} bad)"


def _filter_outliers(cam_poses, jump_threshold=0.8):
    """Replace outlier poses detected via neighbour-interpolation deviation."""
    cam_poses = cam_poses.copy()
    n = len(cam_poses)
    if n < 3:
        return cam_poses

    pos = cam_poses[:, :3, 3]
    outlier = np.zeros(n, dtype=bool)

    # Multi-pass: iteratively find and fix outliers
    for _ in range(3):
        interp = (pos[:-2] + pos[2:]) / 2
        dev = np.linalg.norm(pos[1:-1] - interp, axis=1)
        new_outliers = np.zeros(n, dtype=bool)
        new_outliers[1:-1] = dev > jump_threshold
        if not new_outliers.any():
            break
        outlier |= new_outliers

        good = np.where(~outlier)[0]
        for idx in np.where(outlier)[0]:
            left = good[good < idx]
            right = good[good > idx]
            if len(left) > 0 and len(right) > 0:
                li, ri = left[-1], right[0]
                a = (idx - li) / (ri - li)
                cam_poses[idx, :3, 3] = (1 - a) * cam_poses[li, :3, 3] + a * cam_poses[ri, :3, 3]
                cam_poses[idx, :3, :3] = cam_poses[li, :3, :3]
            elif len(left) > 0:
                cam_poses[idx] = cam_poses[left[-1]]
            elif len(right) > 0:
                cam_poses[idx] = cam_poses[right[0]]
        pos = cam_poses[:, :3, 3]

    return cam_poses


def main():
    parser = argparse.ArgumentParser(description="Fix ground_param.pkl for nuScenes scenes")
    parser.add_argument("scene", nargs="?", default=None, help="Fix a single scene (e.g. scene-0167)")
    parser.add_argument("--dry-run", action="store_true", help="Only report, do not modify files")
    parser.add_argument("--preproc-root", default="outputs/preprocessing/nuscenes")
    parser.add_argument("--asset-root", default="assets/scenes/nuscenes")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    preproc_root = os.path.join(project_root, args.preproc_root)
    asset_root = os.path.join(project_root, args.asset_root)

    if args.scene:
        scenes = [args.scene]
    else:
        scenes = sorted(os.listdir(preproc_root)) if os.path.isdir(preproc_root) else []

    total_fixed = 0
    total_ok = 0
    total_skip = 0
    results = []

    for scene in scenes:
        pdir = os.path.join(preproc_root, scene)
        adir = os.path.join(asset_root, scene)
        if not os.path.isdir(pdir):
            continue
        name, n_bad, n_total, action = fix_scene(pdir, adir if os.path.isdir(adir) else None, args.dry_run)
        results.append((name, n_bad, n_total, action))
        if "ok" in action:
            total_ok += 1
        elif "skip" in action:
            total_skip += 1
        else:
            total_fixed += 1

    print("\n" + "=" * 70)
    print(f"{'Scene':<16} {'Bad/Total':>10}  Action")
    print("-" * 70)
    for name, n_bad, n_total, action in results:
        if n_bad > 0 or "skip" not in action:
            ratio = f"{n_bad}/{n_total}" if n_total > 0 else "-"
            print(f"{name:<16} {ratio:>10}  {action}")

    print("-" * 70)
    print(f"Total: {len(results)} scenes  |  OK: {total_ok}  |  Fixed: {total_fixed}  |  Skipped: {total_skip}")
    if args.dry_run:
        print("(dry-run mode — no files were modified)")
    print("=" * 70)


if __name__ == "__main__":
    main()
