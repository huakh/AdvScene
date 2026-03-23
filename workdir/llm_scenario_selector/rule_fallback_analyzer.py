# -*- coding: utf-8 -*-
"""
rule_fallback_analyzer.py - 无需 LLM 的确定性参数调整规则引擎

当 API 额度耗尽或不可用时，完全替代 LLM1 的分析功能。
基于 eval.json 指标和 adversarial_stats.json 的硬编码规则推断参数调整方向。

三级容错:
  Level 2: 规则引擎 (eval + stats 可用)
  Level 3: 预设升级表 (数据缺失时的最后防线)
"""

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

PARAM_RANGES: Dict[str, Dict[str, Any]] = {
    "chase_speed_offset":        {"min": 5.0,   "max": 35.0},
    "max_accel":                 {"min": 3.0,   "max": 15.0},
    "max_decel":                 {"min": 3.0,   "max": 10.0},
    "force_overtake_threshold":  {"min": 1.5,   "max": 12.0},
    "force_cutin_after_chase":   {"min": 1.5,   "max": 10.0},
    "force_cutin_after_follow":  {"min": 1.0,   "max": 8.0},
    "block_target_offset":       {"min": -10.0, "max": -0.5},
    "brake_target_speed":        {"min": 1.0,   "max": 8.0},
    "min_adversarial_speed":     {"min": 0.5,   "max": 4.0},
    "far_distance_threshold":    {"min": 60.0,  "max": 350.0},
    "longitudinal_threshold":    {"min": 4.0,   "max": 12.0},
    "lateral_threshold":         {"min": 1.0,   "max": 4.0},
    "close_distance":            {"min": 8.0,   "max": 25.0},
    "cutin_lead_distance":       {"min": 4.0,   "max": 15.0},
    "block_distance":            {"min": 15.0,  "max": 40.0},
    "ego_safety_distance":       {"min": 0.5,   "max": 6.0},
    "ego_approach_speed":        {"min": 3.0,   "max": 30.0},
    "npc_collision_threshold":   {"min": 2.0,   "max": 7.0},
    "max_lane_deviation":        {"min": 3.0,   "max": 12.0},
    "max_yaw_rate":              {"min": 0.3,   "max": 1.5},
    "max_yaw_rate_lateral":      {"min": 0.4,   "max": 2.0},
    "planning_horizon":          {"min": 1.5,   "max": 6.0},
    "attack_freq":               {"min": 1,     "max": 3},
    "best_k":                    {"min": 3,     "max": 8},
}

PRESET_ESCALATION: Dict[int, Dict[str, float]] = {
    0: {},
    1: {
        "chase_speed_offset": 1.15,
        "max_accel": 1.10,
        "ego_safety_distance": 0.85,
        "force_cutin_after_chase": 0.90,
    },
    2: {
        "chase_speed_offset": 1.12,
        "max_accel": 1.10,
        "brake_target_speed": 0.85,
        "block_target_offset": 1.15,
        "ego_safety_distance": 0.85,
    },
    3: {
        "chase_speed_offset": 1.10,
        "max_accel": 1.08,
        "max_decel": 1.10,
        "force_overtake_threshold": 0.85,
        "max_yaw_rate_lateral": 1.15,
    },
}


def _clamp(value: float, param_name: str) -> float:
    rng = PARAM_RANGES.get(param_name)
    if rng is None:
        return value
    return max(rng["min"], min(rng["max"], value))


def _suggest(current: float, factor: float, param_name: str, reason: str) -> Dict[str, Any]:
    raw = current * factor
    clamped = _clamp(raw, param_name)
    if isinstance(PARAM_RANGES.get(param_name, {}).get("min"), int):
        clamped = int(round(clamped))
    else:
        clamped = round(clamped, 2)
    return {"current": current, "suggested": clamped, "reason": reason}


class RuleFallbackAnalyzer:
    """
    无需 LLM 的确定性参数调整规则引擎。

    基于 eval 指标 + adversarial_stats 中的 L2 饱和、行为分布、
    L4 shield 等信号，推断参数调整方向。
    """

    def analyze(
        self,
        eval_data: Dict[str, Any],
        baseline_data: Dict[str, Any],
        stats_data: Optional[Dict[str, Any]],
        current_params: Dict[str, Any],
        iteration: int,
    ) -> Dict[str, Dict[str, Any]]:
        """
        返回 parameter_suggestions，格式与 LLM1 输出一致:
        {"param_name": {"current": X, "suggested": Y, "reason": "..."}, ...}
        """
        suggestions: Dict[str, Dict[str, Any]] = {}
        base_hdscore = baseline_data.get("hdscore", 1.0)
        adv_hdscore = eval_data.get("hdscore", 0.0)
        drop = 1.0 - adv_hdscore / max(base_hdscore, 1e-6)

        if stats_data:
            self._analyze_stats(stats_data, eval_data, current_params, suggestions)

        if drop < 0.05 and len(suggestions) < 3:
            self._force_escalate(current_params, suggestions)

        aggression = 1.0 + iteration * 0.05
        for sug in suggestions.values():
            val = sug.get("suggested")
            cur = sug.get("current", val)
            if isinstance(val, (int, float)) and isinstance(cur, (int, float)):
                delta = val - cur
                sug["suggested"] = round(cur + delta * aggression, 2)

        logger.info(
            f"[RuleFallback] iter={iteration}, drop={drop:.2%}, "
            f"suggestions={len(suggestions)}: {list(suggestions.keys())}"
        )
        return suggestions

    def _analyze_stats(
        self,
        stats_data: Dict[str, Any],
        eval_data: Dict[str, Any],
        params: Dict[str, Any],
        suggestions: Dict[str, Dict[str, Any]],
    ):
        for agent_stats in stats_data.values():
            if not isinstance(agent_stats, dict):
                continue

            self._check_l2_saturation(agent_stats, params, suggestions)
            self._check_behavior_distribution(agent_stats, params, suggestions)
            self._check_l4_shield(eval_data, params, suggestions)
            break  # 单 NPC 场景只取第一个

    def _check_l2_saturation(self, agent_stats, params, suggestions):
        l2 = agent_stats.get("L2_sat", {})
        by_type = l2.get("by_type_ratio", {})

        accel_clip = by_type.get("accel_clip", 0)
        if accel_clip > 0.30:
            cur = params.get("max_accel", 6.0)
            suggestions["max_accel"] = _suggest(
                cur, 1.25, "max_accel",
                f"[运动学] accel_clip 饱和 {accel_clip:.0%} > 30%",
            )

        yaw_clip = by_type.get("yaw_clip", 0)
        if yaw_clip > 0.20:
            cur_yaw = params.get("max_yaw_rate", 0.6)
            suggestions["max_yaw_rate"] = _suggest(
                cur_yaw, 1.2, "max_yaw_rate",
                f"[运动学] yaw_clip 饱和 {yaw_clip:.0%} > 20%",
            )
            cur_lat = params.get("max_yaw_rate_lateral", 0.8)
            suggestions["max_yaw_rate_lateral"] = _suggest(
                cur_lat, 1.2, "max_yaw_rate_lateral",
                f"[运动学] yaw_clip 饱和 {yaw_clip:.0%} > 20%",
            )

        speed_clip = by_type.get("speed_clip", 0)
        if speed_clip > 0.20:
            cur = params.get("ego_approach_speed", 8.0)
            suggestions["ego_approach_speed"] = _suggest(
                cur, 1.2, "ego_approach_speed",
                f"[运动学] speed_clip 饱和 {speed_clip:.0%} > 20%",
            )

    def _check_behavior_distribution(self, agent_stats, params, suggestions):
        bdist = agent_stats.get("behavior_distribution", {})
        if not bdist:
            return

        dominant = max(
            bdist.items(),
            key=lambda x: x[1].get("ratio", 0) if isinstance(x[1], dict) else 0,
        )
        dom_name, dom_info = dominant
        dom_ratio = dom_info.get("ratio", 0) if isinstance(dom_info, dict) else 0

        if dom_name == "chase" and dom_ratio > 0.4:
            cur = params.get("chase_speed_offset", 15.0)
            suggestions.setdefault("chase_speed_offset", _suggest(
                cur, 1.15, "chase_speed_offset",
                f"[追赶] chase 占比 {dom_ratio:.0%}, 提高追赶速度",
            ))
            cur_fc = params.get("force_cutin_after_chase", 5.0)
            suggestions.setdefault("force_cutin_after_chase", _suggest(
                cur_fc, 0.85, "force_cutin_after_chase",
                f"[超车触发] chase 占比 {dom_ratio:.0%}, 缩短超车触发时间",
            ))

        elif dom_name == "brake" and dom_ratio > 0.3:
            cur_bt = params.get("brake_target_speed", 5.0)
            suggestions.setdefault("brake_target_speed", _suggest(
                cur_bt, 0.8, "brake_target_speed",
                f"[阻挡] brake 占比 {dom_ratio:.0%}, 降低制动目标速度",
            ))
            cur_bo = params.get("block_target_offset", -2.0)
            suggestions.setdefault("block_target_offset", _suggest(
                cur_bo, 1.2, "block_target_offset",
                f"[阻挡] brake 占比 {dom_ratio:.0%}, 增强阻挡力度",
            ))

        elif dom_name in ("approach", "NOMINAL") and dom_ratio > 0.5:
            cur_cd = params.get("close_distance", 15.0)
            suggestions.setdefault("close_distance", _suggest(
                cur_cd, 1.2, "close_distance",
                f"[距离] {dom_name} 占比 {dom_ratio:.0%}, 扩大贴近触发距离",
            ))
            cur_ea = params.get("ego_approach_speed", 8.0)
            suggestions.setdefault("ego_approach_speed", _suggest(
                cur_ea, 1.2, "ego_approach_speed",
                f"[距离] {dom_name} 占比 {dom_ratio:.0%}, 提高接近速度",
            ))

        elif dom_name == "cutin" and dom_ratio > 0.3:
            cur_cld = params.get("cutin_lead_distance", 8.0)
            suggestions.setdefault("cutin_lead_distance", _suggest(
                cur_cld, 0.85, "cutin_lead_distance",
                f"[超车触发] cutin 占比 {dom_ratio:.0%}, 缩小别车距离",
            ))

    def _check_l4_shield(self, eval_data, params, suggestions):
        npc_audit = eval_data.get("npc_audit", {})
        for _aid, adata in npc_audit.get("per_agent", {}).items():
            l4s = adata.get("L4_shield", {})
            boundary_rate = l4s.get("by_type_ratio", {}).get("boundary_slowdown", 0)
            if boundary_rate > 0.10:
                suggestions.pop("max_accel", None)
                cur_mld = params.get("max_lane_deviation", 5.0)
                suggestions["max_lane_deviation"] = _suggest(
                    cur_mld, 1.2, "max_lane_deviation",
                    f"[L4] boundary_slowdown {boundary_rate:.0%} > 10%",
                )
            break

    def _force_escalate(self, params, suggestions):
        cur_cs = params.get("chase_speed_offset", 15.0)
        suggestions.setdefault("chase_speed_offset", _suggest(
            cur_cs, 1.2, "chase_speed_offset", "[强制] drop < 5%",
        ))
        cur_es = params.get("ego_safety_distance", 3.0)
        suggestions.setdefault("ego_safety_distance", _suggest(
            cur_es, 0.8, "ego_safety_distance", "[强制] drop < 5%",
        ))
        cur_ma = params.get("max_accel", 6.0)
        suggestions.setdefault("max_accel", _suggest(
            cur_ma, 1.15, "max_accel", "[强制] drop < 5%",
        ))


def apply_preset_escalation(
    current_params: Dict[str, Any],
    iteration: int,
) -> Dict[str, Dict[str, Any]]:
    """
    Level 3 最后防线: 使用预设乘数因子逐轮升级。
    当 eval/stats 数据缺失时使用。
    """
    factors = PRESET_ESCALATION.get(iteration, PRESET_ESCALATION[3])
    suggestions: Dict[str, Dict[str, Any]] = {}
    for pname, factor in factors.items():
        cur = current_params.get(pname)
        if cur is None or not isinstance(cur, (int, float)):
            continue
        raw = cur * factor
        clamped = _clamp(raw, pname)
        if isinstance(cur, int):
            clamped = int(round(clamped))
        else:
            clamped = round(clamped, 2)
        suggestions[pname] = {
            "current": cur,
            "suggested": clamped,
            "reason": f"[预设升级] iter {iteration}, factor={factor}",
        }
    logger.info(
        f"[PresetEscalation] iter={iteration}, "
        f"adjusting {len(suggestions)} params: {list(suggestions.keys())}"
    )
    return suggestions
