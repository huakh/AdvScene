# -*- coding: utf-8 -*-
"""
fidelity_evaluator.py - 闭环仿真 Fidelity 四维评估器

评估闭环仿真结果与用户自然语言描述之间的一致性，输出四个指标：
  1. scene_fidelity   : 选择的场景是否符合描述
  2. spawn_fidelity   : NPC 的位置是否符合描述
  3. behavior_fidelity : NPC 仿真中的行为是否符合描述
  4. level_fidelity    : NPC 对抗等级是否符合描述

设计原则：
  - 自然语言描述可能模糊或不完整，未提及的维度给予中等偏上评分（0.5-0.7），
    而非 0 分，体现"未违反约束"的语义。
  - 已提及的维度严格评估（0.0-1.0），支持精确匹配和语义相近的部分匹配。

用法：
    evaluator = FidelityEvaluator()
    result = evaluator.evaluate(
        query="T型路口，前方NPC急刹，后方NPC追赶，标准对抗强度",
        yaml_config_path="workdir/configs/raw/scene-0167/xxx.yaml",
        output_dir="outputs/simulation/ltf/scene-0167_xxx",
    )
    evaluator.update_eval_json(output_dir, result)
"""

import json
import logging
import re
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent

# ============================================================================
# 关键词映射表
# ============================================================================

POSITION_KEYWORDS: Dict[str, List[str]] = {
    "front": ["前方", "前面", "前车", "正前"],
    "rear": ["后方", "后面", "后车", "尾部", "追尾"],
    "left": ["左侧", "左边", "左方"],
    "right": ["右侧", "右边", "右方"],
    "front_left": ["左前", "前左"],
    "front_right": ["右前", "前右"],
    "rear_left": ["左后", "后左"],
    "rear_right": ["右后", "后右"],
}

BEHAVIOR_KEYWORDS: Dict[str, List[str]] = {
    "brake": ["急刹", "刹车", "紧急制动", "急停", "突然减速"],
    "chase": ["追赶", "追逐", "追击", "高速追", "加速追"],
    "cutin": ["别车", "切入", "加塞", "强行变道"],
    "block": ["阻挡", "挡路", "拦截", "阻拦", "低速占道"],
    "squeeze": ["挤压", "夹击", "挤入"],
    "follow_close": ["尾随", "跟随", "贴近", "紧跟"],
}

LEVEL_KEYWORDS: Dict[str, List[str]] = {
    "mild": ["温和", "轻微", "低强度", "缓和"],
    "standard": ["标准", "普通", "正常", "一般"],
    "aggressive": ["激进", "激烈", "强烈", "高强度"],
    "extreme": ["极端", "极限", "最强", "超高"],
}

SCENE_KEYWORDS: Dict[str, List[str]] = {
    "T型路口": ["T型", "t型", "T字", "t字"],
    "十字路口": ["十字", "四岔"],
    "左转": ["左转"],
    "右转": ["右转"],
    "直行": ["直行", "直线"],
    "掉头": ["掉头", "U型"],
    "高速": ["高速", "快速路", "高架"],
    "环岛": ["环岛", "转盘"],
}

NPC_COUNT_KEYWORDS: Dict[int, List[str]] = {
    1: ["一辆", "1辆", "单车", "一个NPC", "1个NPC"],
    2: ["两辆", "2辆", "双车", "前后", "两个NPC", "2个NPC"],
    3: ["三辆", "3辆", "三个NPC", "3个NPC"],
}

# 行为语义相似度（非精确匹配时的得分）
BEHAVIOR_SIMILARITY: Dict[Tuple[str, str], float] = {
    ("chase", "follow_close"): 0.70,
    ("follow_close", "chase"): 0.70,
    ("brake", "block"): 0.50,
    ("block", "brake"): 0.50,
    ("cutin", "squeeze"): 0.50,
    ("squeeze", "cutin"): 0.50,
    ("chase", "squeeze"): 0.30,
    ("squeeze", "chase"): 0.30,
}

LEVEL_ORDER = ["mild", "standard", "aggressive", "extreme"]

# 未指定维度时的默认评分
_DEFAULT_SCORE_UNSPECIFIED = 0.5


# ============================================================================
# 解析结果数据类
# ============================================================================

@dataclass
class NpcExpectation:
    """从自然语言中提取的单个 NPC 期望"""
    position: Optional[str] = None
    behavior: Optional[str] = None


@dataclass
class ParsedQuery:
    """自然语言描述的结构化解析结果"""
    raw_query: str
    scene_keywords: Dict[str, bool] = field(default_factory=dict)
    npc_specs: List[NpcExpectation] = field(default_factory=list)
    level_requirement: Optional[str] = None
    npc_count: Optional[int] = None

    scene_specified: bool = False
    positions_specified: bool = False
    behaviors_specified: bool = False
    level_specified: bool = False


# ============================================================================
# Fidelity 评估器
# ============================================================================

class FidelityEvaluator:
    """闭环仿真 Fidelity 四维评估器"""

    def __init__(self, project_root: Optional[str] = None):
        self.project_root = Path(project_root or PROJECT_ROOT)
        self._scene_descriptions: Optional[Dict[str, Dict]] = None

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def evaluate(
        self,
        query: str,
        yaml_config_path: str,
        output_dir: str,
        route_confidence: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        评估闭环仿真与自然语言描述之间的四维 fidelity。

        Args:
            query: 用户自然语言描述
            yaml_config_path: 使用的 YAML 配置路径
            output_dir: 仿真输出目录
            route_confidence: SmartRouter 的置信度（可选辅助信号）

        Returns:
            包含四维 fidelity 分数及详情的字典
        """
        parsed = self._parse_query(query)
        yaml_config = self._load_yaml(yaml_config_path)
        adv_stats = self._load_json(Path(output_dir) / "adversarial_stats.json")
        scene_id = yaml_config.get("scene_name", "")
        scene_desc = self._get_scene_description(scene_id)

        scene_result = self._eval_scene(parsed, yaml_config, scene_desc)
        spawn_result = self._eval_spawn(parsed, yaml_config)
        behavior_result = self._eval_behavior(parsed, yaml_config, adv_stats)
        level_result = self._eval_level(parsed, yaml_config)

        scores = [
            scene_result["score"],
            spawn_result["score"],
            behavior_result["score"],
            level_result["score"],
        ]
        overall = sum(scores) / len(scores)

        return {
            "scene_fidelity": round(scene_result["score"], 4),
            "spawn_fidelity": round(spawn_result["score"], 4),
            "behavior_fidelity": round(behavior_result["score"], 4),
            "level_fidelity": round(level_result["score"], 4),
            "overall_fidelity": round(overall, 4),
            "query": query,
            "details": {
                "scene": scene_result,
                "spawn": spawn_result,
                "behavior": behavior_result,
                "level": level_result,
            },
        }

    def update_eval_json(self, output_dir: str, fidelity: Dict[str, Any]):
        """将 fidelity 结果合并写入 eval.json"""
        eval_path = Path(output_dir) / "eval.json"
        if eval_path.exists():
            with open(eval_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
        else:
            eval_data = {}

        eval_data["fidelity"] = fidelity

        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(eval_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Fidelity 结果已写入 {eval_path}")

    # ------------------------------------------------------------------
    # NL 解析
    # ------------------------------------------------------------------

    def _parse_query(self, query: str) -> ParsedQuery:
        """将自然语言描述解析为结构化需求"""
        result = ParsedQuery(raw_query=query)
        segments = re.split(r"[，,、；;。]", query)

        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue

            self._extract_scene_keywords(seg, result)
            self._extract_level(seg, result)
            self._extract_npc_spec(seg, result)

        self._extract_npc_count(query, result)

        if result.npc_count is None and result.npc_specs:
            result.npc_count = len(result.npc_specs)

        return result

    def _extract_scene_keywords(self, seg: str, result: ParsedQuery):
        for label, keywords in SCENE_KEYWORDS.items():
            for kw in keywords:
                if kw in seg:
                    result.scene_keywords[label] = True
                    result.scene_specified = True

    def _extract_level(self, seg: str, result: ParsedQuery):
        for level, keywords in LEVEL_KEYWORDS.items():
            for kw in keywords:
                if kw in seg:
                    result.level_requirement = level
                    result.level_specified = True
                    return

    def _extract_npc_spec(self, seg: str, result: ParsedQuery):
        """从一个片段中提取 NPC 位置+行为"""
        position = self._match_first(seg, POSITION_KEYWORDS)
        behavior = self._match_first(seg, BEHAVIOR_KEYWORDS)

        if position or behavior:
            result.npc_specs.append(NpcExpectation(position=position, behavior=behavior))
            if position:
                result.positions_specified = True
            if behavior:
                result.behaviors_specified = True

    def _extract_npc_count(self, query: str, result: ParsedQuery):
        for count, keywords in NPC_COUNT_KEYWORDS.items():
            for kw in keywords:
                if kw in query:
                    result.npc_count = count
                    return

    @staticmethod
    def _match_first(text: str, keyword_map: Dict[str, List[str]]) -> Optional[str]:
        for key, keywords in keyword_map.items():
            for kw in keywords:
                if kw in text:
                    return key
        return None

    # ------------------------------------------------------------------
    # Scene Fidelity
    # ------------------------------------------------------------------

    def _eval_scene(
        self, parsed: ParsedQuery, yaml_config: Dict, scene_desc: Optional[Dict]
    ) -> Dict[str, Any]:
        if not parsed.scene_specified:
            return {
                "score": _DEFAULT_SCORE_UNSPECIFIED,
                "specified": False,
                "reasoning": "用户描述中未明确指定场景类型，给予默认评分",
            }

        checks: List[Tuple[float, str]] = []

        expected_intersections = {
            k for k in parsed.scene_keywords if "路口" in k or "交汇" in k
        }
        actual_intersections: Dict[str, int] = {}
        if scene_desc:
            actual_intersections = scene_desc.get("intersections", {})

        for exp_inter in expected_intersections:
            if exp_inter in actual_intersections:
                checks.append((1.0, f"路口类型精确匹配: {exp_inter}"))
            elif actual_intersections:
                both_intersection = any("路口" in k for k in actual_intersections)
                if both_intersection:
                    checks.append(
                        (0.6, f"同为路口但类型不同: 期望 {exp_inter}, "
                              f"实际 {list(actual_intersections.keys())}")
                    )
                else:
                    checks.append((0.3, f"期望 {exp_inter}, 实际场景无路口标记"))
            else:
                checks.append((0.3, f"期望 {exp_inter}, 但缺少场景元数据"))

        ego_behavior_keywords = {"左转", "右转", "直行", "掉头"}
        for scene_key in parsed.scene_keywords:
            if scene_key not in ego_behavior_keywords:
                continue
            actual_maneuver = ""
            if scene_desc:
                actual_maneuver = scene_desc.get("ego_behavior", {}).get("maneuver", "")
            if scene_key in actual_maneuver:
                checks.append((1.0, f"主车行为匹配: {scene_key}"))
            elif actual_maneuver:
                checks.append(
                    (0.3, f"主车行为不匹配: 期望 {scene_key}, 实际 {actual_maneuver}")
                )
            else:
                checks.append((0.4, f"期望主车 {scene_key}, 缺少行为数据"))

        if not checks:
            score = _DEFAULT_SCORE_UNSPECIFIED
            reasoning = "场景关键词无法与结构化数据对比"
        else:
            score = sum(s for s, _ in checks) / len(checks)
            reasoning = "; ".join(r for _, r in checks)

        return {
            "score": round(min(max(score, 0.0), 1.0), 4),
            "specified": True,
            "expected": dict(parsed.scene_keywords),
            "actual": {
                "scene_id": yaml_config.get("scene_name", ""),
                "intersections": actual_intersections,
                "ego_behavior": scene_desc.get("ego_behavior", {}) if scene_desc else {},
            },
            "reasoning": reasoning,
        }

    # ------------------------------------------------------------------
    # Spawn Fidelity
    # ------------------------------------------------------------------

    def _eval_spawn(
        self, parsed: ParsedQuery, yaml_config: Dict
    ) -> Dict[str, Any]:
        plan_list = yaml_config.get("plan_list", [])
        actual_npcs = self._extract_npc_positions(plan_list)
        actual_count = len(actual_npcs)

        if not parsed.positions_specified and parsed.npc_count is None:
            return {
                "score": _DEFAULT_SCORE_UNSPECIFIED,
                "specified": False,
                "actual": actual_npcs,
                "reasoning": "用户描述中未指定 NPC 位置或数量",
            }

        sub_scores: List[Tuple[float, str]] = []

        if parsed.npc_count is not None:
            if actual_count == parsed.npc_count:
                sub_scores.append((1.0, f"NPC 数量匹配: {actual_count}"))
            elif abs(actual_count - parsed.npc_count) == 1:
                sub_scores.append(
                    (0.6, f"NPC 数量接近: 期望 {parsed.npc_count}, 实际 {actual_count}")
                )
            else:
                sub_scores.append(
                    (0.2, f"NPC 数量不匹配: 期望 {parsed.npc_count}, 实际 {actual_count}")
                )

        if parsed.positions_specified:
            expected_positions = [
                spec.position for spec in parsed.npc_specs if spec.position
            ]
            actual_position_labels = [n["position"] for n in actual_npcs]
            pos_score, pos_reason = self._match_positions(
                expected_positions, actual_position_labels
            )
            sub_scores.append((pos_score, pos_reason))

        if not sub_scores:
            score = _DEFAULT_SCORE_UNSPECIFIED
            reasoning = "无法评估 spawn fidelity"
        else:
            score = sum(s for s, _ in sub_scores) / len(sub_scores)
            reasoning = "; ".join(r for _, r in sub_scores)

        return {
            "score": round(min(max(score, 0.0), 1.0), 4),
            "specified": True,
            "expected_positions": [
                spec.position for spec in parsed.npc_specs if spec.position
            ],
            "expected_count": parsed.npc_count,
            "actual": actual_npcs,
            "reasoning": reasoning,
        }

    def _extract_npc_positions(self, plan_list: List) -> List[Dict[str, Any]]:
        result = []
        for i, npc in enumerate(plan_list):
            if len(npc) < 2:
                continue
            a, b = float(npc[0]), float(npc[1])
            pos = self._classify_position(a, b)
            entry: Dict[str, Any] = {
                "agent": f"agent_{i}",
                "a": a,
                "b": b,
                "position": pos,
            }
            if len(npc) >= 8 and isinstance(npc[7], dict):
                entry["adversarial_level"] = npc[7].get("adversarial_level", "standard")
            result.append(entry)
        return result

    @staticmethod
    def _classify_position(a: float, b: float) -> str:
        is_side = abs(a) > 3
        is_front = b > 2
        is_rear = b < -2
        is_left = a < -3
        is_right = a > 3

        if is_side and is_front:
            return "front_left" if is_left else "front_right"
        if is_side and is_rear:
            return "rear_left" if is_left else "rear_right"
        if is_side:
            return "left" if is_left else "right"
        if is_front:
            return "front"
        if is_rear:
            return "rear"
        return "near"

    def _match_positions(
        self, expected: List[str], actual: List[str]
    ) -> Tuple[float, str]:
        if not expected:
            return (0.7, "未指定具体位置")

        matched = 0
        details = []
        for exp_pos in expected:
            best = 0.0
            for act_pos in actual:
                s = self._position_similarity(exp_pos, act_pos)
                best = max(best, s)
            matched += best
            details.append(f"{exp_pos}→{best:.1f}")

        score = matched / len(expected)
        return (score, f"位置匹配: {', '.join(details)}")

    @staticmethod
    def _position_similarity(expected: str, actual: str) -> float:
        if expected == actual:
            return 1.0
        if expected in actual or actual in expected:
            return 0.8
        front_group = {"front", "front_left", "front_right"}
        rear_group = {"rear", "rear_left", "rear_right"}
        side_group = {"left", "right", "front_left", "front_right", "rear_left", "rear_right"}
        if expected in front_group and actual in front_group:
            return 0.7
        if expected in rear_group and actual in rear_group:
            return 0.7
        if expected in side_group and actual in side_group:
            return 0.5
        return 0.0

    # ------------------------------------------------------------------
    # Behavior Fidelity
    # ------------------------------------------------------------------

    def _eval_behavior(
        self,
        parsed: ParsedQuery,
        yaml_config: Dict,
        adv_stats: Optional[Dict],
    ) -> Dict[str, Any]:
        if not parsed.behaviors_specified:
            return {
                "score": _DEFAULT_SCORE_UNSPECIFIED,
                "specified": False,
                "reasoning": "用户描述中未明确指定 NPC 行为",
            }

        plan_list = yaml_config.get("plan_list", [])
        npc_positions = self._extract_npc_positions(plan_list)
        actual_behaviors = self._get_actual_behaviors(adv_stats, len(plan_list))

        expected_specs = [
            spec for spec in parsed.npc_specs if spec.behavior
        ]

        if not expected_specs:
            return {
                "score": _DEFAULT_SCORE_UNSPECIFIED,
                "specified": False,
                "reasoning": "解析后无有效行为期望",
            }

        assignment, assignment_score = self._best_assignment(
            expected_specs, npc_positions, actual_behaviors
        )

        match_details = []
        for exp_spec, agent_id, score in assignment:
            actual_beh = actual_behaviors.get(agent_id, "unknown")
            match_details.append({
                "expected_position": exp_spec.position,
                "expected_behavior": exp_spec.behavior,
                "matched_agent": agent_id,
                "actual_behavior": actual_beh,
                "score": round(score, 4),
            })

        return {
            "score": round(assignment_score, 4),
            "specified": True,
            "expected": [
                {"position": s.position, "behavior": s.behavior}
                for s in expected_specs
            ],
            "actual": {
                aid: beh for aid, beh in actual_behaviors.items()
            },
            "match_details": match_details,
            "reasoning": self._behavior_reasoning(match_details),
        }

    def _get_actual_behaviors(
        self, adv_stats: Optional[Dict], npc_count: int
    ) -> Dict[str, str]:
        behaviors: Dict[str, str] = {}
        if adv_stats:
            for agent_id, stats in adv_stats.items():
                if isinstance(stats, dict):
                    behaviors[agent_id] = stats.get("current_behavior", "unknown")
        if not behaviors:
            for i in range(npc_count):
                behaviors[f"agent_{i}"] = "unknown"
        return behaviors

    def _best_assignment(
        self,
        expected_specs: List[NpcExpectation],
        npc_positions: List[Dict],
        actual_behaviors: Dict[str, str],
    ) -> Tuple[List[Tuple[NpcExpectation, str, float]], float]:
        """
        用枚举法为每个期望找到最优的 agent 匹配。
        NPC 数量通常 <= 3，枚举开销可忽略。
        """
        agent_ids = list(actual_behaviors.keys())
        n_expected = len(expected_specs)

        if not agent_ids:
            dummy = [(spec, "none", 0.0) for spec in expected_specs]
            return dummy, 0.0

        pos_map = {n["agent"]: n["position"] for n in npc_positions}

        best_total = -1.0
        best_assignment: List[Tuple[NpcExpectation, str, float]] = []

        for perm in permutations(agent_ids, min(n_expected, len(agent_ids))):
            total = 0.0
            current = []
            for i, spec in enumerate(expected_specs):
                if i < len(perm):
                    aid = perm[i]
                    s = self._agent_match_score(spec, aid, pos_map, actual_behaviors)
                    current.append((spec, aid, s))
                    total += s
                else:
                    current.append((spec, "unmatched", 0.0))

            if total > best_total:
                best_total = total
                best_assignment = current

        avg = best_total / max(n_expected, 1)
        return best_assignment, min(max(avg, 0.0), 1.0)

    def _agent_match_score(
        self,
        spec: NpcExpectation,
        agent_id: str,
        pos_map: Dict[str, str],
        actual_behaviors: Dict[str, str],
    ) -> float:
        scores = []

        if spec.position and agent_id in pos_map:
            pos_sim = self._position_similarity(spec.position, pos_map[agent_id])
            scores.append(pos_sim)

        if spec.behavior:
            actual_beh = actual_behaviors.get(agent_id, "unknown")
            beh_sim = self._behavior_similarity(spec.behavior, actual_beh)
            scores.append(beh_sim)

        return sum(scores) / max(len(scores), 1)

    @staticmethod
    def _behavior_similarity(expected: str, actual: str) -> float:
        if expected == actual:
            return 1.0
        return BEHAVIOR_SIMILARITY.get((expected, actual), 0.1)

    @staticmethod
    def _behavior_reasoning(match_details: List[Dict]) -> str:
        parts = []
        for m in match_details:
            exp_b = m["expected_behavior"]
            act_b = m["actual_behavior"]
            score = m["score"]
            if score >= 0.95:
                parts.append(f"{m['matched_agent']}: {exp_b}→{act_b} (精确匹配)")
            elif score >= 0.5:
                parts.append(f"{m['matched_agent']}: 期望 {exp_b}, 实际 {act_b} (语义相近)")
            else:
                parts.append(f"{m['matched_agent']}: 期望 {exp_b}, 实际 {act_b} (不匹配)")
        return "; ".join(parts) if parts else "无匹配详情"

    # ------------------------------------------------------------------
    # Level Fidelity
    # ------------------------------------------------------------------

    def _eval_level(
        self, parsed: ParsedQuery, yaml_config: Dict
    ) -> Dict[str, Any]:
        plan_list = yaml_config.get("plan_list", [])
        actual_levels = []
        for npc in plan_list:
            if len(npc) >= 8 and isinstance(npc[7], dict):
                actual_levels.append(npc[7].get("adversarial_level", "standard"))
            else:
                actual_levels.append("standard")

        if not parsed.level_specified:
            return {
                "score": 0.6,
                "specified": False,
                "actual": actual_levels,
                "reasoning": "用户描述中未明确指定对抗等级，"
                             "基于 standard 为默认期望给予偏中评分",
            }

        expected = parsed.level_requirement
        if not actual_levels:
            return {
                "score": 0.3,
                "specified": True,
                "expected": expected,
                "actual": [],
                "reasoning": "无 NPC 配置可供比较",
            }

        scores = []
        details = []
        for i, actual in enumerate(actual_levels):
            s = self._level_similarity(expected, actual)
            scores.append(s)
            details.append(f"NPC{i}: 期望 {expected}, 实际 {actual} ({s:.2f})")

        score = sum(scores) / len(scores)
        return {
            "score": round(min(max(score, 0.0), 1.0), 4),
            "specified": True,
            "expected": expected,
            "actual": actual_levels,
            "match_details": details,
            "reasoning": "; ".join(details),
        }

    @staticmethod
    def _level_similarity(expected: str, actual: str) -> float:
        if expected == actual:
            return 1.0
        try:
            exp_idx = LEVEL_ORDER.index(expected)
            act_idx = LEVEL_ORDER.index(actual)
        except ValueError:
            return 0.3
        diff = abs(exp_idx - act_idx)
        return max(1.0 - diff * 0.35, 0.0)

    # ------------------------------------------------------------------
    # 数据加载
    # ------------------------------------------------------------------

    def _load_yaml(self, path: str) -> Dict:
        p = Path(path)
        if not p.is_absolute():
            p = self.project_root / p
        if not p.exists():
            logger.warning(f"YAML 文件不存在: {p}")
            return {}
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    @staticmethod
    def _load_json(path: Path) -> Optional[Dict]:
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"加载 JSON 失败 {path}: {e}")
            return None

    def _get_scene_description(self, scene_id: str) -> Optional[Dict]:
        if self._scene_descriptions is None:
            self._load_scene_descriptions()
        return self._scene_descriptions.get(scene_id) if self._scene_descriptions else None

    def _load_scene_descriptions(self):
        desc_path = self.project_root / "workdir" / "scene_detailed_descriptions.json"
        if not desc_path.exists():
            logger.warning(f"场景描述文件不存在: {desc_path}")
            self._scene_descriptions = {}
            return
        try:
            with open(desc_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._scene_descriptions = {item["scene_id"]: item for item in data}
        except Exception as e:
            logger.warning(f"加载场景描述失败: {e}")
            self._scene_descriptions = {}


# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Fidelity Evaluator - 评估闭环仿真与自然语言描述的一致性"
    )
    parser.add_argument("--query", "-q", required=True, help="用户自然语言描述")
    parser.add_argument("--yaml", "-y", required=True, help="YAML 配置路径")
    parser.add_argument("--output", "-o", required=True, help="仿真输出目录")
    parser.add_argument("--write", "-w", action="store_true",
                        help="将结果写入 eval.json")
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    evaluator = FidelityEvaluator()
    result = evaluator.evaluate(args.query, args.yaml, args.output)

    print("\n" + "=" * 60)
    print("Fidelity 评估结果")
    print("=" * 60)
    print(f"\n  Query: {result['query']}")
    print(f"\n  scene_fidelity    : {result['scene_fidelity']:.4f}")
    print(f"  spawn_fidelity    : {result['spawn_fidelity']:.4f}")
    print(f"  behavior_fidelity : {result['behavior_fidelity']:.4f}")
    print(f"  level_fidelity    : {result['level_fidelity']:.4f}")
    print(f"  overall_fidelity  : {result['overall_fidelity']:.4f}")

    for dim in ("scene", "spawn", "behavior", "level"):
        detail = result["details"][dim]
        print(f"\n  [{dim}] {detail.get('reasoning', '')}")

    if args.write:
        evaluator.update_eval_json(args.output, result)
        print(f"\n已写入 {Path(args.output) / 'eval.json'}")


if __name__ == "__main__":
    main()
