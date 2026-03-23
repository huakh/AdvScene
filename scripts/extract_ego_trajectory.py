"""
Extract ego trajectory summaries from preprocessing meta_data.json
and inject into scene_detailed_descriptions.json.

Adds two fields per scene:
  - ego_trajectory_summary: overall behavior description (e.g. "先直行后右转")
  - ego_initial_25pct: description of first 25% trajectory trend
"""

import json, math, os, sys
import numpy as np
from pathlib import Path

PREPROC_ROOT = Path("outputs/preprocessing/nuscenes")
DESC_JSON = Path("workdir/scene_detailed_descriptions.json")

YAW_STRAIGHT_THRESH = 8.0     # degrees: below this is "straight"
YAW_SLIGHT_THRESH = 25.0      # degrees: slight turn
YAW_MODERATE_THRESH = 60.0    # degrees: moderate turn
# above moderate is "sharp turn"

SPEED_SLOW = 2.0   # m/s
SPEED_FAST = 8.0   # m/s


def extract_front_trajectory(meta_path: str):
    with open(meta_path) as f:
        meta = json.load(f)

    frames = meta["frames"]
    front_frames = [
        f for f in frames
        if "CAM_FRONT/" in f["rgb_path"]
        and "CAM_FRONT_LEFT" not in f["rgb_path"]
        and "CAM_FRONT_RIGHT" not in f["rgb_path"]
    ]
    if not front_frames:
        return None

    positions = []
    yaws = []
    timestamps = []
    for f in front_frames:
        c2w = np.array(f["camtoworld"])
        pos = c2w[:3, 3]
        forward = c2w[:3, 2]
        yaw = math.degrees(math.atan2(forward[0], forward[2]))
        positions.append(pos)
        yaws.append(yaw)
        timestamps.append(f.get("timestamp", 0.0))

    return np.array(positions), np.array(yaws), np.array(timestamps)


def classify_segment(yaw_change: float, distance: float, positions: np.ndarray) -> str:
    """Classify a trajectory segment's behavior."""
    abs_yaw = abs(yaw_change)

    if abs_yaw < YAW_STRAIGHT_THRESH:
        return "直行"
    elif abs_yaw < YAW_SLIGHT_THRESH:
        direction = "右" if yaw_change > 0 else "左"
        return f"微{direction}转"
    elif abs_yaw < YAW_MODERATE_THRESH:
        direction = "右" if yaw_change > 0 else "左"
        return f"{direction}转"
    else:
        direction = "右" if yaw_change > 0 else "左"
        return f"大幅{direction}转"


def compute_segment_stats(positions, yaws, timestamps, start_idx, end_idx):
    seg_pos = positions[start_idx:end_idx + 1]
    seg_yaw = yaws[start_idx:end_idx + 1]
    seg_ts = timestamps[start_idx:end_idx + 1]

    seg_dist = float(np.sum(np.linalg.norm(np.diff(seg_pos, axis=0), axis=1)))
    yaw_change = float(seg_yaw[-1] - seg_yaw[0])
    duration = float(seg_ts[-1] - seg_ts[0]) if len(seg_ts) > 1 else 0.0
    avg_speed = seg_dist / duration if duration > 0 else 0.0

    return {
        "distance": seg_dist,
        "yaw_change": yaw_change,
        "duration": duration,
        "avg_speed": avg_speed,
        "behavior": classify_segment(yaw_change, seg_dist, seg_pos),
    }


def summarize_trajectory(positions, yaws, timestamps):
    n = len(positions)
    total_dist = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
    total_duration = float(timestamps[-1] - timestamps[0]) if n > 1 else 0.0
    total_yaw_change = float(yaws[-1] - yaws[0])
    avg_speed = total_dist / total_duration if total_duration > 0 else 0.0

    quarter_stats = []
    for q in range(4):
        s = q * n // 4
        e = min((q + 1) * n // 4, n - 1)
        stats = compute_segment_stats(positions, yaws, timestamps, s, e)
        quarter_stats.append(stats)

    behaviors = [qs["behavior"] for qs in quarter_stats]

    def merge_behaviors(b_list):
        merged = []
        for b in b_list:
            if not merged or merged[-1] != b:
                merged.append(b)
        return merged

    merged_full = merge_behaviors(behaviors)
    merged_initial = behaviors[0]

    overall_desc = "→".join(merged_full)

    initial_25_desc = f"前25%: {merged_initial}({quarter_stats[0]['distance']:.0f}m)"

    speed_desc = ""
    if avg_speed < SPEED_SLOW:
        speed_desc = "低速"
    elif avg_speed > SPEED_FAST:
        speed_desc = "高速"
    else:
        speed_desc = "中速"

    speed_changes = []
    for i in range(3):
        spd_diff = quarter_stats[i + 1]["avg_speed"] - quarter_stats[i]["avg_speed"]
        if spd_diff > 1.5:
            speed_changes.append(f"Q{i+1}→Q{i+2}加速")
        elif spd_diff < -1.5:
            speed_changes.append(f"Q{i+1}→Q{i+2}减速")

    result = {
        "overall_trajectory": overall_desc,
        "initial_25pct": initial_25_desc,
        "total_distance_m": round(total_dist, 1),
        "total_duration_s": round(total_duration, 1),
        "avg_speed_ms": round(avg_speed, 1),
        "speed_class": speed_desc,
        "total_yaw_change_deg": round(total_yaw_change, 1),
        "quarter_behaviors": behaviors,
        "quarter_distances_m": [round(qs["distance"], 1) for qs in quarter_stats],
        "quarter_yaw_changes_deg": [round(qs["yaw_change"], 1) for qs in quarter_stats],
    }

    return result


def process_all_scenes():
    scene_dirs = sorted(PREPROC_ROOT.glob("scene-*"))
    results = {}

    for sd in scene_dirs:
        scene_id = sd.name
        meta_path = sd / "meta_data.json"
        if not meta_path.exists():
            print(f"  SKIP {scene_id}: no meta_data.json")
            continue

        try:
            traj_data = extract_front_trajectory(str(meta_path))
            if traj_data is None:
                print(f"  SKIP {scene_id}: no front camera frames")
                continue
            positions, yaws, timestamps = traj_data
            summary = summarize_trajectory(positions, yaws, timestamps)
            results[scene_id] = summary
        except Exception as e:
            print(f"  ERROR {scene_id}: {e}")
            continue

    print(f"Extracted trajectory for {len(results)} scenes")
    return results


def inject_into_descriptions(traj_results: dict):
    with open(DESC_JSON) as f:
        descriptions = json.load(f)

    updated = 0
    for entry in descriptions:
        sid = entry["scene_id"]
        if sid in traj_results:
            entry["ego_trajectory"] = traj_results[sid]
            updated += 1

    with open(DESC_JSON, "w") as f:
        json.dump(descriptions, f, ensure_ascii=False, indent=2)

    print(f"Updated {updated}/{len(descriptions)} scene entries in {DESC_JSON}")


def main():
    os.chdir(Path(__file__).resolve().parent.parent)

    print("=== Extracting ego trajectories from preprocessing data ===")
    traj_results = process_all_scenes()

    for sid in ["scene-0167", "scene-0001", "scene-0045", "scene-0004"]:
        if sid in traj_results:
            r = traj_results[sid]
            print(f"\n{sid}:")
            print(f"  Overall: {r['overall_trajectory']}")
            print(f"  Initial: {r['initial_25pct']}")
            print(f"  Quarters: {r['quarter_behaviors']}")
            print(f"  Yaw changes: {r['quarter_yaw_changes_deg']}")

    print("\n=== Injecting into scene_detailed_descriptions.json ===")
    inject_into_descriptions(traj_results)


if __name__ == "__main__":
    main()
