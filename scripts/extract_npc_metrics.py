#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
extract_npc_metrics.py - 从闭环仿真输出中提取 NPC 相关指标并写入 eval.json

支持的指标:
  1. NPC 可行域行驶率 (NPC DAC)
  2. NPC 运动学参数 (速度/加速度/横摆率/jerk)
  3. NPC 舒适度 (运动学参数是否在合理范围)
  4. 碰撞责任分析
  5. Ego-NPC 距离历史与 TTC

用法:
  # 处理单个场景
  python scripts/extract_npc_metrics.py --dir outputs/simulation/vad/scene-0637_1npc_rear_standard

  # 批量处理 outputs/simulation 下所有场景（含 iteropt_baseline 等深层目录）
  python scripts/extract_npc_metrics.py --base outputs/simulation

  # 仅处理 hdscore=0 的场景
  python scripts/extract_npc_metrics.py --base outputs/simulation --hdscore-zero

  # 强制重新计算（覆盖已有 npc_metrics 字段）
  python scripts/extract_npc_metrics.py --base outputs/simulation --force
"""

import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np

try:
    import open3d as o3d
    HAS_O3D = True
except ImportError:
    HAS_O3D = False

COMFORT_BOUNDS = {
    "max_abs_lat_accel": 4.89,
    "max_lon_accel": 2.40,
    "min_lon_accel": -4.05,
    "max_abs_yaw_accel": 1.93,
    "max_abs_lon_jerk": 8.37,
    "max_abs_yaw_rate": 0.95,
}


# =====================================================================
#  核心计算函数
# =====================================================================

def load_ground_xy(ground_ply_path):
    if not HAS_O3D or not os.path.exists(ground_ply_path):
        return None
    pcd = o3d.io.read_point_cloud(ground_ply_path)
    xyz = np.asarray(pcd.points)
    return np.stack([xyz[:, 2], -xyz[:, 0]], axis=1)


def single_frame_dac(ground_xy, x, y, yaw, width, length):
    """与 score_calculator._single_frame_drivable_area_compliance 一致"""
    if ground_xy is None:
        return None
    m, n = 2, 2
    c, s = np.cos(yaw), np.sin(yaw)
    R_inv = np.array([[c, s], [-s, c]])
    local = (R_inv @ (ground_xy - np.array([x, y])).T).T
    x_bins = np.linspace(-length / 2, length / 2, m + 1)
    y_bins = np.linspace(-width / 2, width / 2, n + 1)
    cnt = 0
    for xi in range(m):
        for yi in range(n):
            mask = (
                (x_bins[xi] < local[:, 0]) & (local[:, 0] < x_bins[xi + 1]) &
                (y_bins[yi] < local[:, 1]) & (local[:, 1] < y_bins[yi + 1])
            )
            if mask.sum() > 0:
                cnt += 1
    ratio = cnt / (m * n)
    if ratio < 0.3:
        return 0.0
    elif ratio < 0.5:
        return 0.5
    return 1.0


def compute_kinematics(positions, dt):
    if len(positions) < 2:
        return None
    pos = np.asarray(positions, dtype=float)
    x, y, yaw = pos[:, 0], pos[:, 1], pos[:, 2]
    dx = np.diff(x) / dt
    dy = np.diff(y) / dt
    speed = np.sqrt(dx ** 2 + dy ** 2)
    dyaw = np.diff(yaw)
    dyaw = np.where(dyaw > np.pi, dyaw - 2 * np.pi, dyaw)
    dyaw = np.where(dyaw < -np.pi, dyaw + 2 * np.pi, dyaw)
    yaw_rate = dyaw / dt
    lon_accel = np.diff(speed) / dt if len(speed) > 1 else np.array([])
    lon_jerk = np.diff(lon_accel) / dt if len(lon_accel) > 1 else np.array([])
    yaw_accel = np.diff(yaw_rate) / dt if len(yaw_rate) > 1 else np.array([])
    return dict(speed=speed, lon_accel=lon_accel, yaw_rate=yaw_rate,
                lon_jerk=lon_jerk, yaw_accel=yaw_accel)


def assess_comfort(kin):
    if kin is None:
        return None
    violations = {}
    n_checks = 0
    if len(kin["lon_accel"]) > 0:
        violations["lon_accel_over"] = int(np.sum(kin["lon_accel"] > COMFORT_BOUNDS["max_lon_accel"]))
        violations["lon_accel_under"] = int(np.sum(kin["lon_accel"] < COMFORT_BOUNDS["min_lon_accel"]))
        n_checks += len(kin["lon_accel"]) * 2
    if len(kin["yaw_rate"]) > 0:
        violations["yaw_rate"] = int(np.sum(np.abs(kin["yaw_rate"]) > COMFORT_BOUNDS["max_abs_yaw_rate"]))
        n_checks += len(kin["yaw_rate"])
    if len(kin["lon_jerk"]) > 0:
        violations["lon_jerk"] = int(np.sum(np.abs(kin["lon_jerk"]) > COMFORT_BOUNDS["max_abs_lon_jerk"]))
        n_checks += len(kin["lon_jerk"])
    if len(kin["yaw_accel"]) > 0:
        violations["yaw_accel"] = int(np.sum(np.abs(kin["yaw_accel"]) > COMFORT_BOUNDS["max_abs_yaw_accel"]))
        n_checks += len(kin["yaw_accel"])
    total_v = sum(violations.values())
    return dict(violations=violations, total_checks=n_checks, total_violations=total_v,
                comfort_rate=round(1.0 - total_v / max(n_checks, 1), 4))


def compute_distance_and_ttc(ego_traj, npc_traj, ego_dims, npc_dims, dt):
    n = min(len(ego_traj), len(npc_traj))
    if n < 2:
        return None
    ego = np.asarray(ego_traj[:n])
    npc = np.asarray(npc_traj[:n])
    rel = npc[:, :2] - ego[:, :2]
    center_dist = np.sqrt(np.sum(rel ** 2, axis=1))
    half_diag_ego = 0.5 * np.sqrt(ego_dims[0] ** 2 + ego_dims[1] ** 2)
    half_diag_npc = 0.5 * np.sqrt(npc_dims[0] ** 2 + npc_dims[1] ** 2)
    safe_gap = center_dist - half_diag_ego - half_diag_npc
    rel_vel = np.diff(rel, axis=0) / dt
    approach_speed = -np.sum(
        rel_vel * rel[1:] / np.clip(center_dist[1:, None], 1e-6, None), axis=1)
    ttc = np.full(len(approach_speed), np.inf)
    mask = approach_speed > 0.1
    ttc[mask] = safe_gap[1:][mask] / approach_speed[mask]
    ttc = np.clip(ttc, 0, 30.0)
    return dict(
        center_distance=[round(float(d), 3) for d in center_dist],
        safe_gap=[round(float(g), 3) for g in safe_gap],
        min_distance=round(float(np.min(center_dist)), 3),
        min_safe_gap=round(float(np.min(safe_gap)), 3),
        ttc_history=[round(float(t), 3) if np.isfinite(t) else None for t in ttc],
        min_ttc=round(float(np.min(ttc)), 3) if np.any(np.isfinite(ttc)) else None,
    )


def analyze_collision(ego_traj, npc_traj, ego_kin, npc_kin, eval_data, dt):
    meta = eval_data.get("episode_meta", {})
    term = meta.get("termination_reason", "")
    if term != "collision":
        collision_flag = any(
            f.get("collision", False) for f in eval_data.get("details", {}).values()
            if isinstance(f, dict)
        )
        if not collision_flag:
            return {"occurred": False}

    n = min(len(ego_traj), len(npc_traj))
    if n < 3:
        return {"occurred": True, "analysis": "insufficient_data"}

    ego = np.asarray(ego_traj)
    npc = np.asarray(npc_traj)
    coll_idx = n - 1
    rel_pos = npc[coll_idx, :2] - ego[coll_idx, :2]
    dist = float(np.linalg.norm(rel_pos))

    ego_heading = ego[coll_idx, 2]
    c, s = np.cos(-ego_heading), np.sin(-ego_heading)
    R = np.array([[c, -s], [s, c]])
    rel_in_ego = R @ rel_pos
    approach_angle = float(np.degrees(np.arctan2(rel_in_ego[1], rel_in_ego[0])))

    ego_speed = float(ego_kin["speed"][min(coll_idx - 1, len(ego_kin["speed"]) - 1)]) if ego_kin and len(ego_kin["speed"]) > 0 else 0.0
    npc_speed = float(npc_kin["speed"][min(coll_idx - 1, len(npc_kin["speed"]) - 1)]) if npc_kin and len(npc_kin["speed"]) > 0 else 0.0

    npc_disp = npc[coll_idx, :2] - npc[coll_idx - 1, :2]
    ego_disp = ego[coll_idx, :2] - ego[coll_idx - 1, :2]
    closing_speed = float(np.linalg.norm(npc_disp - ego_disp)) / dt

    abs_angle = abs(approach_angle)
    if abs_angle < 45:
        region = "front"
    elif abs_angle > 135:
        region = "rear"
    else:
        region = "side"

    if region == "front":
        if npc_speed < ego_speed * 0.5:
            resp, reason = "shared", "NPC slow ahead"
        else:
            resp, reason = "ego", "ego rear-end"
    elif region == "rear":
        resp, reason = "npc", "NPC rear-end"
    else:
        if npc_speed > ego_speed:
            resp, reason = "npc", "NPC lateral high-speed"
        elif closing_speed > 2.0:
            resp, reason = "npc", "NPC lateral cut-in"
        else:
            resp, reason = "shared", "lateral shared"

    return dict(
        occurred=True, collision_step=coll_idx,
        ego_speed=round(ego_speed, 3), npc_speed=round(npc_speed, 3),
        closing_speed=round(closing_speed, 3),
        distance_at_collision=round(dist, 3),
        approach_angle_deg=round(approach_angle, 1),
        npc_region=region, responsibility=resp, reason=reason,
    )


# =====================================================================
#  单目录处理 → 返回写入 eval.json 的 npc_metrics 字段
# =====================================================================

def build_npc_metrics(sim_dir):
    """处理单个仿真目录，返回要注入 eval.json 的 npc_metrics dict (或 None)"""
    infos_path = os.path.join(sim_dir, "infos.pkl")
    eval_path = os.path.join(sim_dir, "eval.json")
    ground_path = os.path.join(sim_dir, "ground.ply")
    stats_path = os.path.join(sim_dir, "adversarial_stats.json")

    if not os.path.exists(eval_path) or not os.path.exists(infos_path):
        return None, None

    with open(eval_path) as f:
        eval_data = json.load(f)
    with open(infos_path, "rb") as f:
        infos = pickle.load(f)

    if len(infos) < 2:
        return eval_data, None

    dt = eval_data.get("episode_meta", {}).get("dt", 0.25)
    ground_xy = load_ground_xy(ground_path)

    adv_stats = None
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            adv_stats = json.load(f)

    # ---- ego 轨迹 ----
    ego_traj, ego_dims = [], None
    for frame in infos:
        eb = frame["ego_box"]
        ego_traj.append([float(eb[0]), float(eb[1]), float(eb[6])])
        if ego_dims is None:
            ego_dims = (float(eb[3]), float(eb[4]))
    ego_kin = compute_kinematics(ego_traj, dt)

    # ---- NPC 轨迹 & 指标 ----
    max_npcs = max(len(f.get("obj_boxes", [])) for f in infos)
    if max_npcs == 0:
        return eval_data, None

    per_npc = {}
    for npc_idx in range(max_npcs):
        positions, dac_list, npc_dims = [], [], None
        for frame in infos:
            boxes = frame.get("obj_boxes", [])
            if npc_idx >= len(boxes):
                continue
            box = np.asarray(boxes[npc_idx], dtype=float)
            x, y, yaw, w, l = box[0], box[1], box[6], box[3], box[4]
            positions.append([x, y, yaw])
            if npc_dims is None:
                npc_dims = (w, l)
            if ground_xy is not None:
                dac_list.append(single_frame_dac(ground_xy, x, y, yaw, w, l))

        if len(positions) < 2:
            continue

        kin = compute_kinematics(positions, dt)
        comfort = assess_comfort(kin)
        agent = {"active_steps": len(positions)}

        if npc_dims:
            agent["dimensions"] = {"width": round(npc_dims[0], 3), "length": round(npc_dims[1], 3)}

        valid_dac = [d for d in dac_list if d is not None]
        if valid_dac:
            agent["npc_dac"] = {
                "mean": round(float(np.mean(valid_dac)), 4),
                "min": float(min(valid_dac)),
                "steps_off_road": sum(1 for d in valid_dac if d < 1.0),
                "steps_fully_off": sum(1 for d in valid_dac if d == 0.0),
                "per_step": valid_dac,
            }

        if kin is not None and len(kin["speed"]) > 0:
            agent["kinematics"] = {
                "speed_mean": round(float(np.mean(kin["speed"])), 3),
                "speed_max": round(float(np.max(kin["speed"])), 3),
                "speed_min": round(float(np.min(kin["speed"])), 3),
                "accel_max": round(float(np.max(np.abs(kin["lon_accel"]))), 3) if len(kin["lon_accel"]) > 0 else 0,
                "accel_mean": round(float(np.mean(kin["lon_accel"])), 3) if len(kin["lon_accel"]) > 0 else 0,
                "yaw_rate_max": round(float(np.max(np.abs(kin["yaw_rate"]))), 4) if len(kin["yaw_rate"]) > 0 else 0,
                "jerk_max": round(float(np.max(np.abs(kin["lon_jerk"]))), 3) if len(kin["lon_jerk"]) > 0 else 0,
                "speed_profile": [round(float(s), 3) for s in kin["speed"]],
            }

        if comfort is not None:
            agent["comfort"] = comfort

        if npc_dims and ego_dims:
            dist_ttc = compute_distance_and_ttc(ego_traj, positions, ego_dims, npc_dims, dt)
            if dist_ttc:
                agent["distance_ttc"] = dist_ttc

        adv_key = f"agent_{npc_idx}"
        if adv_stats and adv_key in adv_stats:
            ast = adv_stats[adv_key]
            agent["adversarial_behavior"] = {
                "behavior_distribution": ast.get("behavior_distribution", {}),
                "behavior_transitions": ast.get("behavior_transitions", []),
                "sampler_fallback_rate": ast.get("sampler_fallback_rate"),
            }

        per_npc[f"npc_{npc_idx}"] = agent

    # ---- 碰撞分析 ----
    collision_analysis = {"occurred": False}
    if per_npc and len(ego_traj) >= 3:
        first_positions = []
        for frame in infos:
            boxes = frame.get("obj_boxes", [])
            if len(boxes) > 0:
                box = np.asarray(boxes[0], dtype=float)
                first_positions.append([box[0], box[1], box[6]])
        first_kin = compute_kinematics(first_positions, dt)
        collision_analysis = analyze_collision(
            ego_traj, first_positions, ego_kin, first_kin, eval_data, dt)

    # ---- 汇总 ----
    dac_means = [a["npc_dac"]["mean"] for a in per_npc.values() if "npc_dac" in a]
    comfort_rates = [a["comfort"]["comfort_rate"] for a in per_npc.values() if "comfort" in a]

    npc_metrics = {
        "total_npcs": len(per_npc),
        "total_steps": len(infos),
        "collision_analysis": collision_analysis,
        "per_npc": per_npc,
    }
    if dac_means:
        npc_metrics["avg_npc_dac"] = round(float(np.mean(dac_means)), 4)
    if comfort_rates:
        npc_metrics["avg_npc_comfort"] = round(float(np.mean(comfort_rates)), 4)

    return eval_data, npc_metrics


# =====================================================================
#  批量处理 & CLI
# =====================================================================

def find_all_eval_dirs(base_dir, hdscore_zero=False):
    dirs = []
    for root, _, files in os.walk(base_dir):
        if "eval.json" not in files:
            continue
        if hdscore_zero:
            try:
                with open(os.path.join(root, "eval.json")) as f:
                    ev = json.load(f)
                if ev.get("hdscore", 1) != 0.0:
                    continue
            except Exception:
                continue
        dirs.append(root)
    dirs.sort()
    return dirs


def main():
    parser = argparse.ArgumentParser(
        description="从闭环仿真输出中提取 NPC 指标并写入 eval.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dir", type=str, help="处理单个仿真输出目录")
    group.add_argument("--base", type=str, help="批量处理：仿真输出根目录")
    parser.add_argument("--hdscore-zero", action="store_true", help="仅处理 hdscore=0 的场景")
    parser.add_argument("--force", action="store_true", help="覆盖已有的 npc_metrics 字段")
    parser.add_argument("--verbose", action="store_true", help="打印每个场景结果")
    args = parser.parse_args()

    if not HAS_O3D:
        print("[WARN] open3d 不可用，NPC DAC 指标将被跳过", flush=True)

    if args.dir:
        dirs = [args.dir]
    else:
        t_scan = time.time()
        print(f"扫描目录: {args.base} {'(仅 hdscore=0)' if args.hdscore_zero else '(全部)'}...", flush=True)
        dirs = find_all_eval_dirs(args.base, args.hdscore_zero)
        print(f"找到 {len(dirs)} 个仿真目录 (扫描耗时 {time.time()-t_scan:.1f}s)\n", flush=True)

    success, skip, fail = 0, 0, 0
    agg_dacs, agg_comforts = [], []
    agg_collisions = defaultdict(int)
    agg_regions = defaultdict(int)
    t0 = time.time()

    for i, sim_dir in enumerate(dirs):
        # 检查是否已处理
        if not args.force:
            try:
                with open(os.path.join(sim_dir, "eval.json")) as f:
                    existing = json.load(f)
                if "npc_metrics" in existing:
                    skip += 1
                    continue
            except Exception:
                pass

        try:
            eval_data, npc_metrics = build_npc_metrics(sim_dir)
            if eval_data is None or npc_metrics is None:
                skip += 1
                continue

            # 将 npc_metrics 写入 eval.json
            eval_data["npc_metrics"] = npc_metrics
            eval_path = os.path.join(sim_dir, "eval.json")
            with open(eval_path, "w", encoding="utf-8") as f:
                json.dump(eval_data, f, indent=2, ensure_ascii=False)

            success += 1

            # 收集统计
            if "avg_npc_dac" in npc_metrics:
                agg_dacs.append(npc_metrics["avg_npc_dac"])
            if "avg_npc_comfort" in npc_metrics:
                agg_comforts.append(npc_metrics["avg_npc_comfort"])
            ca = npc_metrics.get("collision_analysis", {})
            if ca.get("occurred"):
                agg_collisions[ca.get("responsibility", "unknown")] += 1
                agg_regions[ca.get("npc_region", "unknown")] += 1

            if args.verbose:
                rel = os.path.relpath(sim_dir, args.base if args.base else ".")
                dac_s = f"dac={npc_metrics.get('avg_npc_dac', '-')}"
                com_s = f"comfort={npc_metrics.get('avg_npc_comfort', '-')}"
                coll_s = f"coll={ca.get('responsibility', '-')}({ca.get('npc_region', '-')})" if ca.get("occurred") else "no_coll"
                print(f"  [{success}] {rel}  {dac_s}  {com_s}  {coll_s}", flush=True)

        except Exception as e:
            fail += 1
            if args.verbose:
                print(f"  [ERROR] {sim_dir}: {e}", flush=True)

        # 进度
        done_count = success + skip + fail
        if len(dirs) > 100 and done_count % 500 == 0 and done_count > 0:
            elapsed = time.time() - t0
            rate = done_count / elapsed
            eta = (len(dirs) - done_count) / max(rate, 0.01)
            print(f"  --- 进度: {done_count}/{len(dirs)}  "
                  f"成功={success} 跳过={skip} 失败={fail}  "
                  f"{elapsed:.0f}s elapsed  ETA {eta:.0f}s ---", flush=True)

    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"完成: 成功={success}  跳过={skip}  失败={fail}  总计={len(dirs)}  耗时={elapsed:.1f}s")

    if success > 0:
        print(f"\n--- 汇总 ({success} 个场景写入 npc_metrics) ---")
        if agg_dacs:
            print(f"  NPC 可行域行驶率: mean={np.mean(agg_dacs):.4f}  "
                  f"min={np.min(agg_dacs):.4f}  max={np.max(agg_dacs):.4f}")
        if agg_comforts:
            print(f"  NPC 舒适度:      mean={np.mean(agg_comforts):.4f}  "
                  f"min={np.min(agg_comforts):.4f}  max={np.max(agg_comforts):.4f}")
        n_coll = sum(agg_collisions.values())
        if n_coll > 0:
            print(f"  碰撞场景: {n_coll}/{success}")
            print(f"    责任分布: {dict(agg_collisions)}")
            print(f"    碰撞方位: {dict(agg_regions)}")


if __name__ == "__main__":
    main()
