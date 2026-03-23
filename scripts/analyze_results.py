#!/usr/bin/env python3
"""
HUGSIM Experiment Results Analyzer
- Task 1: Log Replay — best of 3 runs per scene, per AD model
- Task 2: Closed-loop IDM (best of 3) + Attack (best of 2), per AD model
- Task 3: Closed-loop Standard (single run), per AD model

Physical Compliance Score (PCS):
  Continuous [0,1] metric for NPC physical plausibility.
  Per-frame scoring: within threshold → 1.0; exceeded → threshold / |actual|.
  Aggregation: per-metric mean across frames, then geometric mean across metrics.

All outputs saved as JSON to workdir/result/.
hdscore == 0 results are excluded from all statistics.
"""

import json
import os
import pickle
import re
import sys
from pathlib import Path
from collections import defaultdict
from typing import Optional, Dict, List, Any, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
BASE_DIR = PROJECT_ROOT / "outputs" / "simulation"
LOG_REPLAY_DIR = BASE_DIR / "log_replay_output"
OUTPUT_DIR = PROJECT_ROOT / "workdir" / "result"

AD_MODELS = ["vad", "ltf", "uniad"]
EGO_METRIC_KEYS = ["nc", "dac", "ttc", "c", "pdms", "rc", "hdscore"]

# ── Comfort bounds (existing, stricter) ──────────────────────────────────
COMFORT_BOUNDS = {
    "max_lon_accel": 2.40,
    "min_lon_accel": -4.05,
    "max_abs_yaw_rate": 0.95,
    "max_abs_lon_jerk": 8.37,
    "max_abs_yaw_accel": 1.93,
}

# ── Physical plausibility bounds (new, more lenient) ─────────────────────
# These represent what a real vehicle CAN physically do under extreme
# conditions, NOT what is comfortable.  Each is ~1.6-2.4× the comfort
# threshold, derived from vehicle dynamics literature and the adversarial
# controller's kinematic limits.
PLAUSIBILITY_BOUNDS = {
    "max_lon_accel": 5.0,        # typical non-race-car peak
    "min_lon_accel": -8.0,       # ABS emergency braking
    "max_abs_yaw_rate": 1.5,     # tight turn at low-medium speed
    "max_abs_lon_jerk": 20.0,    # sudden emergency manoeuvre
    "max_abs_yaw_accel": 3.5,    # rapid steering change
    "max_speed": 30.0,           # ~108 km/h urban ceiling
}


# =========================================================================
#  Low-level helpers
# =========================================================================

def load_eval_json(dir_path: Path) -> Optional[Dict]:
    p = dir_path / "eval.json"
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return None


def safe_mean(values: List[float]) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 6) if values else None


# =========================================================================
#  PCS computation
# =========================================================================

def _score_symmetric(values: np.ndarray, threshold: float):
    """Score for symmetric bound |value| <= threshold."""
    if len(values) == 0:
        return None, 0
    absv = np.abs(values)
    scores = np.where(absv <= threshold, 1.0,
                      threshold / np.clip(absv, 1e-9, None))
    return float(np.mean(scores)), int(np.sum(absv > threshold))


def _score_asymmetric(values: np.ndarray, upper: float, lower: float):
    """Score for asymmetric bound lower <= value <= upper."""
    if len(values) == 0:
        return None, 0
    scores = np.ones_like(values, dtype=float)
    over = values > upper
    under = values < lower
    scores[over] = upper / np.clip(values[over], 1e-9, None)
    scores[under] = abs(lower) / np.clip(np.abs(values[under]), 1e-9, None)
    return float(np.mean(scores)), int(np.sum(over | under))


def _score_upper(values: np.ndarray, threshold: float):
    """Score for upper-only bound value <= threshold."""
    if len(values) == 0:
        return None, 0
    scores = np.where(values <= threshold, 1.0,
                      threshold / np.clip(values, 1e-9, None))
    return float(np.mean(scores)), int(np.sum(values > threshold))


def _compute_pcs_single_npc(
    speed_arr: np.ndarray,
    dt: float,
    yaw_rate_arr: Optional[np.ndarray] = None,
    yaw_accel_arr: Optional[np.ndarray] = None,
    bounds: Dict = None,
) -> Optional[Dict]:
    """Compute PCS for one NPC given per-step arrays."""
    if bounds is None:
        bounds = PLAUSIBILITY_BOUNDS
    if len(speed_arr) < 2:
        return None

    sub: Dict[str, float] = {}
    viol: Dict[str, int] = {}
    frames: Dict[str, int] = {}

    # Speed
    s, n = _score_upper(speed_arr, bounds["max_speed"])
    if s is not None:
        sub["speed"] = s; viol["speed"] = n; frames["speed"] = len(speed_arr)

    # Longitudinal acceleration
    accel = np.diff(speed_arr) / dt
    s, n = _score_asymmetric(accel, bounds["max_lon_accel"],
                             bounds["min_lon_accel"])
    if s is not None:
        sub["lon_accel"] = s; viol["lon_accel"] = n; frames["lon_accel"] = len(accel)

    # Longitudinal jerk
    if len(accel) > 1:
        jerk = np.diff(accel) / dt
        s, n = _score_symmetric(jerk, bounds["max_abs_lon_jerk"])
        if s is not None:
            sub["lon_jerk"] = s; viol["lon_jerk"] = n; frames["lon_jerk"] = len(jerk)

    # Yaw rate (needs positions → infos.pkl)
    if yaw_rate_arr is not None and len(yaw_rate_arr) > 0:
        s, n = _score_symmetric(yaw_rate_arr, bounds["max_abs_yaw_rate"])
        if s is not None:
            sub["yaw_rate"] = s; viol["yaw_rate"] = n; frames["yaw_rate"] = len(yaw_rate_arr)

    # Yaw acceleration
    if yaw_accel_arr is not None and len(yaw_accel_arr) > 0:
        s, n = _score_symmetric(yaw_accel_arr, bounds["max_abs_yaw_accel"])
        if s is not None:
            sub["yaw_accel"] = s; viol["yaw_accel"] = n; frames["yaw_accel"] = len(yaw_accel_arr)

    if not sub:
        return None

    vals = list(sub.values())
    pcs = float(np.prod(vals) ** (1.0 / len(vals)))

    return {
        "pcs": round(pcs, 6),
        "sub_scores": {k: round(v, 6) for k, v in sub.items()},
        "violation_frames": viol,
        "total_frames": frames,
        "metrics_used": len(sub),
    }


def _load_yaw_data_from_infos(sim_dir: Path, dt: float) -> Optional[Dict[int, Dict]]:
    """Load per-NPC yaw_rate & yaw_accel arrays from infos.pkl."""
    infos_path = sim_dir / "infos.pkl"
    if not infos_path.exists():
        return None
    try:
        with open(infos_path, "rb") as f:
            infos = pickle.load(f)
    except Exception:
        return None
    if len(infos) < 3:
        return None

    max_npcs = max(len(f.get("obj_boxes", [])) for f in infos)
    result: Dict[int, Dict] = {}
    for npc_idx in range(max_npcs):
        yaws = []
        for frame in infos:
            boxes = frame.get("obj_boxes", [])
            if npc_idx < len(boxes):
                yaws.append(float(boxes[npc_idx][6]))
        if len(yaws) < 3:
            continue
        yaw = np.array(yaws, dtype=float)
        dyaw = np.diff(yaw)
        dyaw = np.where(dyaw > np.pi, dyaw - 2 * np.pi, dyaw)
        dyaw = np.where(dyaw < -np.pi, dyaw + 2 * np.pi, dyaw)
        yaw_rate = dyaw / dt
        yaw_accel = np.diff(yaw_rate) / dt if len(yaw_rate) > 1 else np.array([])
        result[npc_idx] = {"yaw_rate": yaw_rate, "yaw_accel": yaw_accel}
    return result if result else None


def compute_scene_pcs(eval_data: Dict, sim_dir: Path) -> Optional[Dict]:
    """Compute PCS for every NPC in a scene, return summary."""
    dt = (eval_data.get("episode_meta") or {}).get("dt", 0.25)
    per_npc_data = (eval_data.get("npc_metrics") or {}).get("per_npc", {})
    if not per_npc_data:
        return None

    yaw_map = _load_yaw_data_from_infos(sim_dir, dt)

    npc_results: Dict[str, Any] = {}
    pcs_values: List[float] = []

    for npc_id, nd in per_npc_data.items():
        sp = (nd.get("kinematics") or {}).get("speed_profile")
        if not sp or len(sp) < 2:
            continue

        speed_arr = np.array(sp, dtype=float)
        npc_idx = int(npc_id.split("_")[1]) if "_" in npc_id else 0
        yr_arr = ya_arr = None
        if yaw_map and npc_idx in yaw_map:
            yr_arr = yaw_map[npc_idx]["yaw_rate"]
            ya_arr = yaw_map[npc_idx]["yaw_accel"]

        pcs_result = _compute_pcs_single_npc(
            speed_arr, dt,
            yaw_rate_arr=yr_arr, yaw_accel_arr=ya_arr)
        if pcs_result:
            npc_results[npc_id] = pcs_result
            pcs_values.append(pcs_result["pcs"])

    if not npc_results:
        return None

    return {
        "scene_pcs": round(float(np.mean(pcs_values)), 6),
        "per_npc": npc_results,
    }


# =========================================================================
#  Metric extraction (per-scene)
# =========================================================================

def extract_ego_metrics(data: Dict) -> Dict:
    return {k: data.get(k) for k in EGO_METRIC_KEYS}


def extract_episode_meta(data: Dict) -> Optional[Dict]:
    meta = data.get("episode_meta")
    if not meta:
        return None
    return {
        "dt": meta.get("dt"),
        "total_sim_steps": meta.get("total_sim_steps"),
        "horizon_sec_actual": meta.get("horizon_sec_actual"),
        "expected_horizon_sec": meta.get("expected_horizon_sec"),
        "termination_reason": meta.get("termination_reason"),
    }


def _summarize_per_npc(per_npc: Dict) -> Dict:
    out = {}
    for npc_id, nd in per_npc.items():
        ns: Dict[str, Any] = {"active_steps": nd.get("active_steps")}

        dims = nd.get("dimensions")
        if dims:
            ns["dimensions"] = dims

        dac = nd.get("npc_dac", {})
        ns["dac"] = {
            "mean": dac.get("mean"),
            "min": dac.get("min"),
            "steps_off_road": dac.get("steps_off_road"),
            "steps_fully_off": dac.get("steps_fully_off"),
        }

        kin = nd.get("kinematics", {})
        ns["kinematics"] = {
            "speed_mean": kin.get("speed_mean"),
            "speed_max": kin.get("speed_max"),
            "speed_min": kin.get("speed_min"),
            "accel_max": kin.get("accel_max"),
            "accel_mean": kin.get("accel_mean"),
            "yaw_rate_max": kin.get("yaw_rate_max"),
            "jerk_max": kin.get("jerk_max"),
        }

        comf = nd.get("comfort", {})
        ns["comfort"] = {
            "comfort_rate": comf.get("comfort_rate"),
            "total_violations": comf.get("total_violations"),
            "total_checks": comf.get("total_checks"),
            "violations": comf.get("violations", {}),
        }

        dttc = nd.get("distance_ttc", {})
        safe_gap_arr = dttc.get("safe_gap", [])
        ns["distance_ttc"] = {
            "min_distance": dttc.get("min_distance"),
            "min_safe_gap": dttc.get("min_safe_gap"),
            "min_ttc": dttc.get("min_ttc"),
            "last_safe_gap": round(safe_gap_arr[-1], 3) if safe_gap_arr else None,
        }

        adv = nd.get("adversarial_behavior")
        if adv:
            ns["adversarial_behavior"] = {
                "behavior_distribution": adv.get("behavior_distribution"),
                "sampler_fallback_rate": adv.get("sampler_fallback_rate"),
            }

        out[npc_id] = ns
    return out


def extract_npc_metrics(data: Dict) -> Optional[Dict]:
    npc = data.get("npc_metrics")
    if not npc:
        return None
    collision = npc.get("collision_analysis", {})
    result: Dict[str, Any] = {
        "total_npcs": npc.get("total_npcs"),
        "total_steps": npc.get("total_steps"),
        "avg_npc_dac": npc.get("avg_npc_dac"),
        "avg_npc_comfort": npc.get("avg_npc_comfort"),
        "collision": {
            "occurred": collision.get("occurred", False),
            "collision_step": collision.get("collision_step"),
            "ego_speed": collision.get("ego_speed"),
            "npc_speed": collision.get("npc_speed"),
            "closing_speed": collision.get("closing_speed"),
            "approach_angle_deg": collision.get("approach_angle_deg"),
            "npc_region": collision.get("npc_region"),
            "responsibility": collision.get("responsibility"),
            "reason": collision.get("reason"),
        },
    }
    per_npc = npc.get("per_npc", {})
    if per_npc:
        result["per_npc"] = _summarize_per_npc(per_npc)
    return result


def extract_npc_audit(data: Dict) -> Optional[Dict]:
    audit = data.get("npc_audit")
    if not audit:
        return None
    ep = audit.get("episode_summary", {})
    result: Dict[str, Any] = {
        "episode_summary": {
            "iag_invalid_strict": ep.get("iag_invalid_strict"),
            "iag_invalid_extended": ep.get("iag_invalid_extended"),
            "total_adversarial_agents": ep.get("total_adversarial_agents"),
            "agents_with_L3_override": ep.get("agents_with_L3_override"),
            "agents_with_L4_shield_override": ep.get("agents_with_L4_shield_override"),
        },
    }
    per_agent = audit.get("per_agent", {})
    if per_agent:
        agent_out = {}
        for aid, ad in per_agent.items():
            a: Dict[str, Any] = {
                "active_steps": ad.get("active_steps"),
                "iag_invalid_strict": ad.get("iag_invalid_strict"),
                "iag_invalid_extended": ad.get("iag_invalid_extended"),
            }
            for layer in ("L2_sat", "L3_guard", "L4_shield", "L4_postprocess"):
                ld = ad.get(layer, {})
                a[layer] = {"count": ld.get("any"), "ratio": ld.get("ratio")}
            agent_out[aid] = a
        result["per_agent"] = agent_out
    return result


def build_scene_record(data: Dict, sim_dir: Optional[Path] = None) -> Dict:
    rec = extract_ego_metrics(data)
    meta = extract_episode_meta(data)
    if meta:
        rec["episode_meta"] = meta
    npc = extract_npc_metrics(data)
    if npc:
        rec["npc_metrics"] = npc
    audit = extract_npc_audit(data)
    if audit:
        rec["npc_audit"] = audit
    if sim_dir is not None:
        pcs = compute_scene_pcs(data, sim_dir)
        if pcs:
            rec["physical_compliance"] = pcs
    return rec


# =========================================================================
#  Aggregation
# =========================================================================

def compute_averages(scenes: List[Dict]) -> Dict:
    if not scenes:
        return {"total_scenes": 0}

    n = len(scenes)
    avg: Dict[str, Any] = {"total_scenes": n}

    for k in EGO_METRIC_KEYS:
        vals = [s[k] for s in scenes if s.get(k) is not None]
        avg[k] = safe_mean(vals)

    # ── NPC-level aggregates ──
    has_npc = [s for s in scenes if s.get("npc_metrics")]
    if has_npc:
        avg["avg_npc_dac"] = safe_mean(
            [s["npc_metrics"]["avg_npc_dac"] for s in has_npc
             if s["npc_metrics"].get("avg_npc_dac") is not None])
        avg["avg_npc_comfort"] = safe_mean(
            [s["npc_metrics"]["avg_npc_comfort"] for s in has_npc
             if s["npc_metrics"].get("avg_npc_comfort") is not None])

    # Collision rate: all collisions (termination_reason == "collision")
    coll_count = sum(
        1 for s in scenes
        if (s.get("episode_meta") or {}).get("termination_reason") == "collision")
    if has_npc or coll_count > 0:
        avg["collision_rate"] = round(coll_count / n, 6)

    # Ego-NPC collision rate: collision specifically with an inserted NPC.
    # Checks the LAST simulation step distance (not min across all steps).
    # Threshold 2m on circle-approx safe_gap accounts for box-vs-circle
    # overestimate (~1.5m per vehicle at worst angle).
    _EGO_NPC_LAST_GAP_THRESH = 2.0
    ego_npc_coll = 0
    for s in scenes:
        if (s.get("episode_meta") or {}).get("termination_reason") != "collision":
            continue
        per_npc = (s.get("npc_metrics") or {}).get("per_npc", {})
        for nd in per_npc.values():
            lsg = (nd.get("distance_ttc") or {}).get("last_safe_gap")
            if lsg is not None and lsg <= _EGO_NPC_LAST_GAP_THRESH:
                ego_npc_coll += 1
                break
    if has_npc or ego_npc_coll > 0:
        avg["ego_npc_collision_rate"] = round(ego_npc_coll / n, 6)

        kin_acc: Dict[str, List[float]] = defaultdict(list)
        comf_acc: List[float] = []
        dac_acc: List[float] = []
        dttc_acc: Dict[str, List[float]] = defaultdict(list)

        for s in has_npc:
            for npc_data in s["npc_metrics"].get("per_npc", {}).values():
                kin = npc_data.get("kinematics", {})
                for fld in ("speed_mean", "speed_max", "accel_max",
                            "accel_mean", "yaw_rate_max", "jerk_max"):
                    v = kin.get(fld)
                    if v is not None:
                        kin_acc[fld].append(v)
                cr = npc_data.get("comfort", {}).get("comfort_rate")
                if cr is not None:
                    comf_acc.append(cr)
                dm = npc_data.get("dac", {}).get("mean")
                if dm is not None:
                    dac_acc.append(dm)
                for tf in ("min_distance", "min_safe_gap", "min_ttc"):
                    tv = npc_data.get("distance_ttc", {}).get(tf)
                    if tv is not None:
                        dttc_acc[tf].append(tv)

        if kin_acc:
            avg["npc_kinematics_avg"] = {
                k: round(sum(v) / len(v), 4) for k, v in kin_acc.items()}
        if comf_acc:
            avg["npc_comfort_rate_avg"] = round(sum(comf_acc) / len(comf_acc), 4)
        if dac_acc:
            avg["npc_dac_per_vehicle_avg"] = round(sum(dac_acc) / len(dac_acc), 4)
        if dttc_acc:
            avg["npc_distance_ttc_avg"] = {
                k: round(sum(v) / len(v), 4) for k, v in dttc_acc.items()}

    # ── Termination reason distribution ──
    reasons: Dict[str, int] = defaultdict(int)
    for s in scenes:
        r = (s.get("episode_meta") or {}).get("termination_reason")
        if r:
            reasons[r] += 1
    if reasons:
        avg["termination_reasons"] = dict(reasons)

    # ── NPC audit aggregates ──
    has_audit = [s for s in scenes if s.get("npc_audit")]
    if has_audit:
        iag_strict = sum(1 for s in has_audit
                         if s["npc_audit"]["episode_summary"].get("iag_invalid_strict"))
        iag_ext = sum(1 for s in has_audit
                      if s["npc_audit"]["episode_summary"].get("iag_invalid_extended"))
        avg["npc_audit_summary"] = {
            "total_with_audit": len(has_audit),
            "iag_invalid_strict_count": iag_strict,
            "iag_invalid_strict_rate": round(iag_strict / len(has_audit), 6),
            "iag_invalid_extended_count": iag_ext,
            "iag_invalid_extended_rate": round(iag_ext / len(has_audit), 6),
        }
        l2_ratios, l3_ratios, l4_ratios = [], [], []
        for s in has_audit:
            for agent in s["npc_audit"].get("per_agent", {}).values():
                r2 = agent.get("L2_sat", {}).get("ratio")
                r3 = agent.get("L3_guard", {}).get("ratio")
                r4 = agent.get("L4_shield", {}).get("ratio")
                if r2 is not None: l2_ratios.append(r2)
                if r3 is not None: l3_ratios.append(r3)
                if r4 is not None: l4_ratios.append(r4)
        avg["npc_audit_summary"]["avg_L2_sat_ratio"] = safe_mean(l2_ratios)
        avg["npc_audit_summary"]["avg_L3_guard_ratio"] = safe_mean(l3_ratios)
        avg["npc_audit_summary"]["avg_L4_shield_ratio"] = safe_mean(l4_ratios)

    # ── Physical Compliance Score aggregates ──
    has_pcs = [s for s in scenes if s.get("physical_compliance")]
    if has_pcs:
        pcs_vals = [s["physical_compliance"]["scene_pcs"] for s in has_pcs]
        avg["physical_compliance"] = {
            "scenes_with_pcs": len(has_pcs),
            "avg_pcs": round(float(np.mean(pcs_vals)), 6),
            "min_pcs": round(float(np.min(pcs_vals)), 6),
            "max_pcs": round(float(np.max(pcs_vals)), 6),
            "std_pcs": round(float(np.std(pcs_vals)), 6),
        }
        sub_acc: Dict[str, List[float]] = defaultdict(list)
        viol_acc: Dict[str, int] = defaultdict(int)
        frame_acc: Dict[str, int] = defaultdict(int)
        for s in has_pcs:
            for npc_pcs in s["physical_compliance"]["per_npc"].values():
                for k, v in npc_pcs["sub_scores"].items():
                    sub_acc[k].append(v)
                for k, v in npc_pcs["violation_frames"].items():
                    viol_acc[k] += v
                for k, v in npc_pcs["total_frames"].items():
                    frame_acc[k] += v
        avg["physical_compliance"]["avg_sub_scores"] = {
            k: round(float(np.mean(v)), 6) for k, v in sub_acc.items()}
        avg["physical_compliance"]["total_violation_frames"] = dict(viol_acc)
        avg["physical_compliance"]["total_frames"] = dict(frame_acc)
        avg["physical_compliance"]["violation_rate_per_metric"] = {
            k: round(viol_acc[k] / frame_acc[k], 6) if frame_acc.get(k, 0) > 0 else 0
            for k in viol_acc}

    return avg


# =========================================================================
#  Task 1: Log Replay
# =========================================================================

def analyze_log_replay() -> Dict:
    results = {}
    for model in AD_MODELS:
        model_dir = LOG_REPLAY_DIR / model
        if not model_dir.exists():
            print(f"  [WARN] dir not found: {model_dir}")
            continue

        run_dirs: Dict[str, List[Path]] = defaultdict(list)
        best_links: Dict[str, Path] = {}

        for entry in sorted(model_dir.iterdir()):
            name = entry.name
            if entry.is_symlink() and name.endswith("_best"):
                m = re.match(rf'^(scene-\d+)_logreplay_{model}_best$', name)
                if m:
                    best_links[m.group(1)] = entry
                continue
            if not entry.is_dir():
                continue
            m = re.match(rf'^(scene-\d+)_logreplay_{model}(_run\d+)?$', name)
            if m:
                run_dirs[m.group(1)].append(entry)

        per_scene: List[Dict] = []
        for scene_id in sorted(run_dirs.keys()):
            runs = run_dirs[scene_id]
            best_data, best_dir = None, None

            if scene_id in best_links:
                bl = best_links[scene_id]
                bd = load_eval_json(bl)
                if bd and bd.get("hdscore", 0) > 0:
                    best_data = bd
                    target = os.readlink(str(bl))
                    best_dir = model_dir / Path(target).name

            if best_data is None:
                best_hs = -1.0
                for rd in runs:
                    d = load_eval_json(rd)
                    if d and d.get("hdscore", 0) > best_hs:
                        best_hs = d["hdscore"]
                        best_data = d
                        best_dir = rd

            if not best_data or best_data.get("hdscore", 0) == 0:
                continue

            rec = build_scene_record(best_data, sim_dir=best_dir)
            rec["scene"] = scene_id
            rec["best_run"] = best_dir.name if best_dir else None
            per_scene.append(rec)

        pcs_count = sum(1 for s in per_scene if s.get("physical_compliance"))
        avg = compute_averages(per_scene)
        results[model] = {
            "model": model, "type": "log_replay",
            "total_scenes": len(per_scene),
            "average": avg, "per_scene": per_scene,
        }
        print(f"  {model}: {len(per_scene)} scenes  (PCS: {pcs_count})")
    return results


# =========================================================================
#  Task 2: Closed-loop IDM / Attack
# =========================================================================

def _config_key(dirname: str, sim_type: str) -> Optional[str]:
    m = re.match(rf'^(.+?)_{sim_type}(_run\d+)?$', dirname)
    return m.group(1) if m else None


def analyze_closed_loop(sim_type: str) -> Dict:
    results = {}
    for model in AD_MODELS:
        model_dir = BASE_DIR / model
        if not model_dir.exists():
            print(f"  [WARN] dir not found: {model_dir}")
            continue

        groups: Dict[str, List[Path]] = defaultdict(list)
        for entry in sorted(model_dir.iterdir()):
            if not entry.is_dir():
                continue
            ck = _config_key(entry.name, sim_type)
            if ck:
                groups[ck].append(entry)

        per_scene: List[Dict] = []
        for ck in sorted(groups.keys()):
            runs = groups[ck]
            best_data, best_dir, best_hs = None, None, -1.0
            for rd in runs:
                d = load_eval_json(rd)
                if d and d.get("hdscore", 0) > best_hs:
                    best_hs = d["hdscore"]
                    best_data = d
                    best_dir = rd

            if not best_data or best_data.get("hdscore", 0) == 0:
                continue

            rec = build_scene_record(best_data, sim_dir=best_dir)
            rec["scene_config"] = ck
            rec["best_run"] = best_dir.name if best_dir else None
            rec["total_runs_found"] = len(runs)
            per_scene.append(rec)

        pcs_count = sum(1 for s in per_scene if s.get("physical_compliance"))
        avg = compute_averages(per_scene)
        results[model] = {
            "model": model, "type": sim_type,
            "total_scenes": len(per_scene),
            "average": avg, "per_scene": per_scene,
        }
        print(f"  {model}: {len(per_scene)} scenes  (PCS: {pcs_count})")
    return results


# =========================================================================
#  Task 3: Standard
# =========================================================================

def analyze_standard() -> Dict:
    results = {}
    for model in AD_MODELS:
        model_dir = BASE_DIR / model
        if not model_dir.exists():
            print(f"  [WARN] dir not found: {model_dir}")
            continue

        per_scene: List[Dict] = []
        for entry in sorted(model_dir.iterdir()):
            if not entry.is_dir():
                continue
            name = entry.name
            if not name.endswith("_standard"):
                continue
            data = load_eval_json(entry)
            if not data or data.get("hdscore", 0) == 0:
                continue
            config = name[: -len("_standard")]
            rec = build_scene_record(data, sim_dir=entry)
            rec["scene_config"] = config
            rec["run_dir"] = name
            per_scene.append(rec)

        pcs_count = sum(1 for s in per_scene if s.get("physical_compliance"))
        avg = compute_averages(per_scene)
        results[model] = {
            "model": model, "type": "standard",
            "total_scenes": len(per_scene),
            "average": avg, "per_scene": per_scene,
        }
        print(f"  {model}: {len(per_scene)} scenes  (PCS: {pcs_count})")
    return results


# =========================================================================
#  Task 4: Iteropt Baseline
# =========================================================================

ITEROPT_BASELINE_DIRS = {
    "ltf":   BASE_DIR / "iteropt_baseline_ltf",
    "uniad": BASE_DIR / "iteropt_baseline_uniad",
    "vad":   BASE_DIR / "iteropt_baseline_vad",
}


def analyze_iteropt_baseline(standard_results: Dict) -> Dict[str, Dict]:
    """For each model, scan iteropt_baseline_{model}/ directories.

    Structure:
      iteropt_baseline_{model}/scene-XXXX/{config}_standard/
        ├── final_report.json   (iterations with hdscores)
        ├── iter_00/eval.json   (full metrics)
        ├── iter_01/eval.json
        └── ...

    Filtering:
      1. Only iterations where hdscore DROPPED (< baseline) are considered.
      2. The selected lowest hdscore must be ≤ the corresponding standard
         result's hdscore for the same scene config.
    """
    # Build standard hdscore lookup: config_key → hdscore
    # iteropt config "scene-X_Ynpc_pos_standard" maps to standard "scene-X_Ynpc_pos"
    std_lookup: Dict[str, Dict[str, float]] = {}
    for model in AD_MODELS:
        model_std = standard_results.get(model, {})
        per = model_std.get("per_scene", [])
        std_lookup[model] = {s["scene_config"]: s["hdscore"] for s in per}

    results = {}

    for model in AD_MODELS:
        base = ITEROPT_BASELINE_DIRS.get(model)
        if base is None or not base.exists():
            print(f"  [WARN] dir not found: {base}")
            continue

        model_std_map = std_lookup.get(model, {})
        per_scene: List[Dict] = []
        skipped_no_drop = 0
        skipped_above_std = 0
        skipped_no_std = 0

        for scene_dir in sorted(base.iterdir()):
            if not scene_dir.is_dir():
                continue
            scene_id = scene_dir.name

            for config_dir in sorted(scene_dir.iterdir()):
                if not config_dir.is_dir():
                    continue
                config_name = config_dir.name

                report_path = config_dir / "final_report.json"
                if not report_path.exists():
                    continue
                try:
                    with open(report_path) as f:
                        report = json.load(f)
                except (json.JSONDecodeError, IOError):
                    continue

                iterations = report.get("iterations", [])
                baseline_hs = report.get("baseline_hdscore", 0) or 0
                if not iterations or baseline_hs <= 0:
                    continue

                # Condition 1: only iterations where hdscore DROPPED
                best_iter_idx = None
                best_hs = float("inf")
                for it in iterations:
                    hs = it.get("hdscore", 0)
                    if hs is not None and 0 < hs < baseline_hs and hs < best_hs:
                        best_hs = hs
                        best_iter_idx = it.get("iteration")

                if best_iter_idx is None:
                    skipped_no_drop += 1
                    continue

                # Condition 2: must be ≤ corresponding standard hdscore
                std_key = config_name.replace("_standard", "")
                std_hs = model_std_map.get(std_key)
                if std_hs is None:
                    skipped_no_std += 1
                    continue
                if best_hs > std_hs:
                    skipped_above_std += 1
                    continue

                iter_dir = config_dir / f"iter_{best_iter_idx:02d}"
                eval_data = load_eval_json(iter_dir)
                if not eval_data:
                    continue
                actual_hs = eval_data.get("hdscore", 0)
                if actual_hs == 0:
                    continue

                rec = build_scene_record(eval_data, sim_dir=iter_dir)
                rec["scene_id"] = scene_id
                rec["scene_config"] = config_name
                rec["selected_iteration"] = best_iter_idx
                rec["total_iterations"] = len(iterations)
                rec["baseline_hdscore"] = baseline_hs
                rec["standard_hdscore"] = std_hs
                rec["optimization_success"] = report.get("success", False)
                rec["exit_reason"] = report.get("exit_reason")
                hd_drop = round(
                    (baseline_hs - actual_hs) / max(baseline_hs, 1e-9), 6)
                rec["hdscore_drop_ratio"] = hd_drop
                per_scene.append(rec)

        pcs_count = sum(1 for s in per_scene if s.get("physical_compliance"))
        avg = compute_averages(per_scene)

        drops = [s["hdscore_drop_ratio"] for s in per_scene
                 if s.get("hdscore_drop_ratio") is not None]
        baselines = [s["baseline_hdscore"] for s in per_scene
                     if s.get("baseline_hdscore") is not None]
        std_scores = [s["standard_hdscore"] for s in per_scene
                      if s.get("standard_hdscore") is not None]
        if per_scene:
            avg["iteropt_meta"] = {
                "avg_hdscore_drop_ratio": round(float(np.mean(drops)), 6)
                    if drops else None,
                "avg_baseline_hdscore": round(float(np.mean(baselines)), 6)
                    if baselines else None,
                "avg_standard_hdscore": round(float(np.mean(std_scores)), 6)
                    if std_scores else None,
                "skipped_no_drop": skipped_no_drop,
                "skipped_above_standard": skipped_above_std,
                "skipped_no_standard_match": skipped_no_std,
            }

        results[model] = {
            "model": model,
            "type": "iteropt_baseline",
            "total_scenes": len(per_scene),
            "average": avg,
            "per_scene": per_scene,
        }
        total_scanned = len(per_scene) + skipped_no_drop + skipped_above_std + skipped_no_std
        print(f"  {model}: {len(per_scene)}/{total_scanned} qualified  "
              f"(no_drop={skipped_no_drop} above_std={skipped_above_std} "
              f"no_match={skipped_no_std})  PCS: {pcs_count}")

    return results


# =========================================================================
#  Output
# =========================================================================

def save_json(data: Any, filename: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  -> {path}")


# =========================================================================
#  Main
# =========================================================================

def main():
    print("=" * 60)
    print(" HUGSIM Experiment Results Analysis  (with PCS)")
    print("=" * 60)
    print(f" Plausibility bounds: {PLAUSIBILITY_BOUNDS}")

    print("\n[Task 1] Log Replay — best of 3 runs, per model")
    log_replay = analyze_log_replay()
    save_json(log_replay, "log_replay_summary.json")

    print("\n[Task 2a] Closed-loop IDM — best of 3 runs, per model")
    idm = analyze_closed_loop("idm")
    for model in AD_MODELS:
        if model in idm:
            save_json(idm[model], f"{model}_idm_summary.json")

    print("\n[Task 2b] Closed-loop Attack — best of 2 runs, per model")
    attack = analyze_closed_loop("attack")
    for model in AD_MODELS:
        if model in attack:
            save_json(attack[model], f"{model}_attack_summary.json")

    print("\n[Task 2c] Closed-loop Mild — single run, per model")
    mild = analyze_closed_loop("mild")
    for model in AD_MODELS:
        if model in mild:
            save_json(mild[model], f"{model}_mild_summary.json")

    print("\n[Task 3] Closed-loop Standard — single run, per model")
    standard = analyze_standard()
    save_json(standard, "standard_summary.json")

    print("\n[Task 4] Iteropt Baseline — lowest hdscore per config (filtered)")
    iteropt = analyze_iteropt_baseline(standard)
    for model in AD_MODELS:
        if model in iteropt:
            save_json(iteropt[model], f"iteropt_baseline_{model}_summary.json")

    print("\n" + "=" * 60)
    print(f" Done. All results in: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
