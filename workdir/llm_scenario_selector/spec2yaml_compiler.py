# -*- coding: utf-8 -*-
"""
spec2yaml_compiler.py - ScenarioSpec → YAML 编译器

将 LLM 输出的 ScenarioSpec JSON 编译为可直接运行的 HUGSIM YAML 配置文件。

编译流程:
  1. 解析 ScenarioSpec（验证字段合法性）
  2. 确定静态场景参数（scene_name → 固定模板参数）
  3. 编译每个 NPC：spawn_relation + spawn_params → plan_list 条目
  4. 组装最终 YAML 并输出

与现有 configs 体系兼容：
  - 生成的 YAML 格式与手写 YAML 完全一致
  - 保存到 configs/raw/{scene_id}/ 目录下
  - 文件名遵循标准命名规范
"""

import json
import logging
import math
import os
import random
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

from .scenario_spec import (
    BehaviorClass,
    DifficultyLevel,
    LaneRelation,
    NpcSpec,
    ScenarioSpec,
    SpawnDirection,
    TriggerType,
)

logger = logging.getLogger(__name__)


# ============================================================================
# 常量
# ============================================================================

LANE_WIDTH = 3.5  # 标准车道宽度 (m)
DEFAULT_HEIGHT = -0.30
DEFAULT_YAW = 0.0

CAR_MODEL_POOL = [
    "2024_07_05_16_10_02",
    "2024_07_01_16_10_59",
    "2024_07_02_13_51_10",
    "2024_07_05_15_31_37",
    "2024_07_02_14_50_36",
    "2024_07_05_12_10_02",
]

STATIC_SCENE_DEFAULTS: Dict[str, Any] = {
    "mode": "adversarial_test",
    "iteration": 30000,
    "sh_degree": 3,
    "load_HD_map": True,
    "white_background": False,
    "data_device": "cpu",
    "data_type": "nuscenes",
    "start_euler": [0.0, 0.0, 0.0],
    "start_ab": [0.0, 0.0],
    "start_velo": 1,
    "start_steer": 0,
    "target": 60,
    "affine": False,
    "quiet": False,
    "ignore_dynamic": False,
    "unicycle": False,
}

# behavior_class → 推荐的 spawn 位置偏好
# 用于在编译时微调 spawn 位置使期望行为更容易被触发
_BEHAVIOR_POSITION_HINTS: Dict[str, Dict[str, Any]] = {
    "cutin": {
        "preferred_directions": ["front_left", "front_right", "left", "right"],
        "preferred_lanes": ["adjacent_left", "adjacent_right"],
        "lateral_bias": 0.5,
    },
    "brake": {
        "preferred_directions": ["front"],
        "preferred_lanes": ["same"],
        "distance_bias": -2.0,
    },
    "block": {
        "preferred_directions": ["front"],
        "preferred_lanes": ["same"],
        "distance_bias": 5.0,
        "speed_bias": -1.0,
    },
    "chase": {
        "preferred_directions": ["rear", "rear_left", "rear_right"],
        "preferred_lanes": ["adjacent_left", "adjacent_right"],
        "speed_bias": 2.0,
    },
    "squeeze": {
        "preferred_directions": ["left", "right"],
        "preferred_lanes": ["adjacent_left", "adjacent_right"],
        "lateral_bias": -0.5,
    },
    "follow_close": {
        "preferred_directions": ["rear", "rear_left", "rear_right"],
        "preferred_lanes": ["adjacent_left", "adjacent_right"],
        "distance_bias": -3.0,
    },
    "nominal": {
        "preferred_directions": ["front", "rear"],
        "preferred_lanes": ["same", "adjacent_left", "adjacent_right"],
    },
}

# 行为是否必须在同车道（仅 brake/block 需要）
_SAME_LANE_REQUIRED_BEHAVIORS = {"brake", "block"}

# 各方向的推荐纵向距离范围 [min, max] (m)
_RECOMMENDED_DISTANCE_RANGES: Dict[str, Tuple[float, float]] = {
    "rear": (15.0, 40.0),
    "rear_left": (15.0, 40.0),
    "rear_right": (15.0, 40.0),
    "front": (10.0, 30.0),
    "front_left": (10.0, 30.0),
    "front_right": (10.0, 30.0),
    "left": (3.0, 15.0),
    "right": (3.0, 15.0),
}

# 行为相关的距离范围覆写：对需要快速接近 Ego 的行为收紧距离
_BEHAVIOR_DISTANCE_OVERRIDES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "chase": {
        "rear": (10.0, 20.0),
        "rear_left": (10.0, 20.0),
        "rear_right": (10.0, 20.0),
    },
    "cutin": {
        "rear": (10.0, 20.0),
        "rear_left": (10.0, 20.0),
        "rear_right": (10.0, 20.0),
        "front_left": (8.0, 18.0),
        "front_right": (8.0, 18.0),
        "left": (3.0, 10.0),
        "right": (3.0, 10.0),
    },
    "follow_close": {
        "rear": (8.0, 18.0),
        "rear_left": (8.0, 18.0),
        "rear_right": (8.0, 18.0),
    },
    "squeeze": {
        "left": (3.0, 10.0),
        "right": (3.0, 10.0),
        "front_left": (5.0, 12.0),
        "front_right": (5.0, 12.0),
    },
}

# 各方向的推荐初始速度范围 [min, max] (m/s)
_RECOMMENDED_SPEED_RANGES: Dict[str, Tuple[float, float]] = {
    "rear": (3.0, 8.0),
    "rear_left": (3.0, 8.0),
    "rear_right": (3.0, 8.0),
    "front": (2.0, 5.0),
    "front_left": (2.0, 5.0),
    "front_right": (2.0, 5.0),
    "left": (2.0, 6.0),
    "right": (2.0, 6.0),
}


# ============================================================================
# 编译器核心
# ============================================================================

@dataclass
class CompileResult:
    """编译结果"""
    yaml_config: Dict[str, Any]
    yaml_string: str
    output_path: Optional[str] = None
    filename: str = ""
    warnings: List[str] = field(default_factory=list)

    def save(self, path: str):
        """保存 YAML 到文件"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.yaml_string)
        self.output_path = path
        logger.info(f"YAML 配置已保存: {path}")


class Spec2YamlCompiler:
    """
    ScenarioSpec → YAML 编译器

    用法:
        compiler = Spec2YamlCompiler(configs_dir="workdir/configs/raw")

        # 从 JSON 编译
        spec = ScenarioSpec.from_json(json_string)
        result = compiler.compile(spec)
        result.save("path/to/output.yaml")

        # 从字典编译
        result = compiler.compile_from_dict(spec_dict)

        # 批量编译
        results = compiler.batch_compile(specs, output_dir="workdir/configs/raw")
    """

    def __init__(
        self,
        configs_dir: str = "workdir/configs/raw",
        static_defaults: Optional[Dict[str, Any]] = None,
        car_models: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ):
        """
        Args:
            configs_dir: 配置文件输出根目录
            static_defaults: 静态场景默认参数（覆盖内置默认值）
            car_models: 可用车辆模型列表
            seed: 随机种子（确保可复现）
        """
        self.configs_dir = Path(configs_dir)
        self.static_defaults = {**STATIC_SCENE_DEFAULTS}
        if static_defaults:
            self.static_defaults.update(static_defaults)
        self.car_models = car_models or CAR_MODEL_POOL
        self.rng = random.Random(seed)
        self._position_refs_cache: Dict[str, Dict[str, List[Dict]]] = {}

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def compile(self, spec: ScenarioSpec) -> CompileResult:
        """
        将 ScenarioSpec 编译为 YAML 配置

        当 spec.metadata 中存在 "raw_plan_list" 时，直接复用原始 NPC 坐标，
        仅更新每个 NPC 的 controller_args（注入 adversarial_params 等），
        避免几何重新计算导致位置漂移。

        Args:
            spec: 对抗场景规格

        Returns:
            CompileResult 包含最终 YAML 和元信息
        """
        warnings: List[str] = []

        scene_id = self._resolve_scene_id(spec, warnings)

        raw_plan_list = spec.metadata.get("raw_plan_list") if spec.metadata else None

        if raw_plan_list and len(raw_plan_list) == len(spec.npcs):
            plan_list = self._patch_raw_plan_list(raw_plan_list, spec.npcs, warnings)
        else:
            refs = self._load_position_references(scene_id)
            plan_list = self._compile_plan_list(spec.npcs, warnings, refs)

        config = deepcopy(self.static_defaults)
        config["scene_name"] = scene_id
        config["plan_list"] = plan_list

        yaml_string = self._render_yaml(config, spec)
        filename = self._generate_filename(spec, scene_id)

        return CompileResult(
            yaml_config=config,
            yaml_string=yaml_string,
            filename=filename,
            warnings=warnings,
        )

    def _patch_raw_plan_list(
        self,
        raw_plan_list: List[List[Any]],
        npcs: List[NpcSpec],
        warnings: List[str],
    ) -> List[List[Any]]:
        """
        在原始 plan_list 基础上仅更新 controller_args。

        保留 (a, b, height, yaw, speed, car_model, controller) 不变，
        只根据当前 NpcSpec 重建 controller_args（含 adversarial_params）。
        """
        patched: List[List[Any]] = []
        for i, (entry, npc) in enumerate(zip(raw_plan_list, npcs)):
            if not isinstance(entry, list) or len(entry) < 8:
                warnings.append(f"raw_plan_list[{i}] 格式异常, 跳过 patch")
                patched.append(entry)
                continue

            new_entry = list(entry)
            sampled_speed = entry[4] if len(entry) > 4 else 2.0
            new_entry[7] = self._build_controller_args(npc, sampled_speed)
            patched.append(new_entry)

        return patched

    def compile_from_dict(self, spec_dict: Dict[str, Any]) -> CompileResult:
        """从字典编译"""
        spec = ScenarioSpec.from_dict(spec_dict)
        return self.compile(spec)

    def compile_from_json(self, json_str: str) -> CompileResult:
        """从 JSON 字符串编译"""
        spec = ScenarioSpec.from_json(json_str)
        return self.compile(spec)

    def compile_and_save(
        self, spec: ScenarioSpec, output_dir: Optional[str] = None
    ) -> CompileResult:
        """编译并保存到文件"""
        result = self.compile(spec)

        if output_dir is None:
            scene_id = result.yaml_config["scene_name"]
            output_dir = str(self.configs_dir / scene_id)

        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, result.filename)
        result.save(output_path)
        return result

    def batch_compile(
        self,
        specs: List[ScenarioSpec],
        output_dir: Optional[str] = None,
    ) -> List[CompileResult]:
        """批量编译多个 ScenarioSpec"""
        results = []
        for spec in specs:
            result = self.compile_and_save(spec, output_dir)
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # 内部方法：场景 ID 解析
    # ------------------------------------------------------------------

    def _resolve_scene_id(
        self, spec: ScenarioSpec, warnings: List[str]
    ) -> str:
        """解析场景ID（精确 scene_id 或从 cluster 映射）"""
        if spec.scene_id:
            return spec.scene_id

        if spec.scene_cluster:
            resolved = self._cluster_to_scene_id(spec.scene_cluster)
            if resolved:
                return resolved
            warnings.append(
                f"无法将 scene_cluster='{spec.scene_cluster}' 映射到具体 scene_id，"
                f"使用默认 scene-0167"
            )
        return "scene-0167"

    def _cluster_to_scene_id(self, cluster: str) -> Optional[str]:
        """
        将场景集群标签映射到具体 scene_id。
        如果 configs_dir 下存在对应场景目录则优先使用。
        """
        cluster_scene_map = {
            "intersection_left_turn": ["scene-0167", "scene-0001", "scene-0002"],
            "intersection_right_turn": ["scene-0004"],
            "intersection_straight": ["scene-0003"],
            "t_junction": ["scene-0001"],
            "urban_straight": ["scene-0003", "scene-0004"],
        }
        candidates = cluster_scene_map.get(cluster, [])
        for scene_id in candidates:
            scene_dir = self.configs_dir / scene_id
            if scene_dir.exists():
                return scene_id
        return candidates[0] if candidates else None

    # ------------------------------------------------------------------
    # 内部方法：场景参考位置加载
    # ------------------------------------------------------------------

    def _load_position_references(self, scene_id: str) -> Dict[str, List[Dict]]:
        """
        从该场景已有的 YAML 文件中提取 NPC 位置参考。

        扫描 configs_dir/{scene_id}/*.yaml，分析每个 NPC 的 (a, b, yaw)，
        按方向分类（front/rear/side），供编译新 NPC 时使用。
        这确保新 NPC 被放在道路上，即使道路有弯道/交叉口。
        """
        if scene_id in self._position_refs_cache:
            return self._position_refs_cache[scene_id]

        refs: Dict[str, List[Dict]] = {
            "front": [], "rear": [], "side": [],
            "front_left": [], "front_right": [],
            "rear_left": [], "rear_right": [],
            "left": [], "right": [],
        }

        scene_dir = self.configs_dir / scene_id
        if not scene_dir.exists():
            self._position_refs_cache[scene_id] = refs
            return refs

        for yaml_file in scene_dir.glob("*.yaml"):
            try:
                with open(yaml_file, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f)
                if not config:
                    continue
                plan_list = config.get("plan_list", [])
                if not plan_list:
                    continue

                for npc_entry in plan_list:
                    if not isinstance(npc_entry, list) or len(npc_entry) < 4:
                        continue
                    a, b, height, yaw = npc_entry[0], npc_entry[1], npc_entry[2], npc_entry[3]
                    speed = npc_entry[4] if len(npc_entry) > 4 else 2
                    direction = self._classify_direction(a, b)
                    ref_entry = {"a": a, "b": b, "yaw": yaw, "speed": speed}
                    refs[direction].append(ref_entry)
            except Exception as e:
                logger.debug(f"读取参考 YAML 失败 {yaml_file}: {e}")

        self._position_refs_cache[scene_id] = refs
        return refs

    @staticmethod
    def _classify_direction(a: float, b: float) -> str:
        """根据 (a, b) 坐标判断 NPC 方向分类"""
        is_front = b > 2
        is_rear = b < -2
        is_left = a < -3
        is_right = a > 3

        if is_left and is_front:
            return "front_left"
        if is_right and is_front:
            return "front_right"
        if is_left and is_rear:
            return "rear_left"
        if is_right and is_rear:
            return "rear_right"
        if is_left:
            return "left"
        if is_right:
            return "right"
        if is_front:
            return "front"
        if is_rear:
            return "rear"
        return "front"

    def _find_best_reference(
        self, direction: str, refs: Dict[str, List[Dict]]
    ) -> Optional[Dict]:
        """
        为指定方向查找最佳参考位置。

        查找顺序：精确匹配 → 近似匹配 → None（降级到几何计算）
        """
        if refs.get(direction):
            return self.rng.choice(refs[direction])

        DIRECTION_FALLBACKS = {
            "front": ["front_left", "front_right"],
            "rear": ["rear_left", "rear_right"],
            "front_left": ["front", "left"],
            "front_right": ["front", "right"],
            "rear_left": ["rear", "left"],
            "rear_right": ["rear", "right"],
            "left": ["front_left", "rear_left"],
            "right": ["front_right", "rear_right"],
        }
        for fallback in DIRECTION_FALLBACKS.get(direction, []):
            if refs.get(fallback):
                return self.rng.choice(refs[fallback])

        return None

    # ------------------------------------------------------------------
    # 内部方法：NPC plan_list 编译
    # ------------------------------------------------------------------

    def _compile_plan_list(
        self, npcs: List[NpcSpec], warnings: List[str],
        refs: Dict[str, List[Dict]] = None,
    ) -> List[List[Any]]:
        """编译所有 NPC 的 plan_list"""
        used_models: List[str] = []
        plan_list = []

        for i, npc in enumerate(npcs):
            self._enforce_spawn_constraints(npc, i, warnings)
            entry = self._compile_single_npc(npc, i, used_models, warnings, refs)
            plan_list.append(entry)
            if entry[5] not in used_models:
                used_models.append(entry[5])

        return plan_list

    def _enforce_spawn_constraints(
        self, npc: NpcSpec, index: int, warnings: List[str]
    ):
        """
        编译前强制校正 NPC 的车道和距离约束。

        规则:
        1. 车道: chase/follow_close/cutin/squeeze 行为若为同车道，自动切换到相邻车道
        2. 距离: 钳位到各方向的推荐范围内
        3. 速度: 钳位到各方向的推荐范围内
        """
        sr = npc.spawn_relation
        sp = npc.spawn_params
        behavior = npc.behavior_class
        direction = sr.direction

        # --- 车道校正 ---
        if behavior not in _SAME_LANE_REQUIRED_BEHAVIORS and sr.lane == "same":
            if behavior in ("chase", "follow_close", "cutin", "squeeze"):
                old_lane = sr.lane
                if "left" in direction:
                    sr.lane = "adjacent_left"
                elif "right" in direction:
                    sr.lane = "adjacent_right"
                else:
                    sr.lane = "adjacent_left"
                warnings.append(
                    f"NPC[{index}] behavior='{behavior}' 不宜同车道, "
                    f"lane 从 '{old_lane}' 自动调整为 '{sr.lane}'"
                )

        # --- 纵向距离钳位（优先使用行为相关覆写，否则用默认范围） ---
        behavior_overrides = _BEHAVIOR_DISTANCE_OVERRIDES.get(behavior, {})
        rec = behavior_overrides.get(direction) or _RECOMMENDED_DISTANCE_RANGES.get(direction)
        if rec is not None:
            d_min_rec, d_max_rec = rec
            orig_dist = list(sp.distance)
            clamped = False
            if sp.distance[0] < d_min_rec:
                sp.distance[0] = d_min_rec
                clamped = True
            if sp.distance[1] > d_max_rec:
                sp.distance[1] = d_max_rec
                clamped = True
            if sp.distance[0] > sp.distance[1]:
                sp.distance[0] = d_min_rec
                sp.distance[1] = d_max_rec
                clamped = True
            if clamped:
                warnings.append(
                    f"NPC[{index}] distance {orig_dist} 超出 {direction}/{behavior} 推荐范围 "
                    f"[{d_min_rec}, {d_max_rec}], 已调整为 {sp.distance}"
                )

        # --- 初始速度钳位 ---
        s_rec = _RECOMMENDED_SPEED_RANGES.get(direction)
        if s_rec is not None:
            s_min_rec, s_max_rec = s_rec
            orig_speed = list(sp.speed)
            clamped = False
            if sp.speed[0] < s_min_rec:
                sp.speed[0] = s_min_rec
                clamped = True
            if sp.speed[1] > s_max_rec:
                sp.speed[1] = s_max_rec
                clamped = True
            if sp.speed[0] > sp.speed[1]:
                sp.speed[0] = s_min_rec
                sp.speed[1] = s_max_rec
                clamped = True
            if clamped:
                warnings.append(
                    f"NPC[{index}] speed {orig_speed} 超出 {direction} 方向推荐范围 "
                    f"[{s_min_rec}, {s_max_rec}], 已调整为 {sp.speed}"
                )

    def _compile_single_npc(
        self,
        npc: NpcSpec,
        index: int,
        used_models: List[str],
        warnings: List[str],
        refs: Dict[str, List[Dict]] = None,
    ) -> List[Any]:
        """
        编译单个 NPC 为 plan_list 条目

        格式: [a, b, height, yaw, speed, car_model, controller, controller_args]

        优先使用场景参考位置（从已有 YAML 学习的道路几何），
        没有参考时降级到几何计算。
        """
        direction = npc.spawn_relation.direction
        ref = self._find_best_reference(direction, refs) if refs else None

        if ref is not None:
            a, b, yaw = self._resolve_position_from_ref(npc, ref)
            logger.debug(
                f"NPC[{index}] 使用参考位置: ref=({ref['a']:.1f},{ref['b']:.1f},yaw={ref['yaw']:.3f}) "
                f"→ ({a:.2f},{b:.2f},yaw={yaw:.3f})"
            )
        else:
            a, b = self._resolve_position_geometric(npc)
            yaw = self._resolve_yaw_geometric(npc)
            warnings.append(
                f"NPC[{index}] direction='{direction}' 无参考位置, "
                f"使用几何计算 (可能不在道路上)"
            )

        height = DEFAULT_HEIGHT
        speed = self._sample_speed(npc)
        car_model = self._select_car_model(npc, used_models)
        controller = npc.controller
        controller_args = self._build_controller_args(npc, speed)

        self._validate_npc_entry(npc, a, b, speed, index, warnings)

        return [a, b, height, yaw, speed, car_model, controller, controller_args]

    def _resolve_position_from_ref(
        self, npc: NpcSpec, ref: Dict
    ) -> Tuple[float, float, float]:
        """
        基于参考位置解析 NPC 坐标。

        策略：
          - a: 使用参考的 a ± 小扰动（车道偏移）
          - b: 根据 spawn_params.distance 缩放参考的 b
          - yaw: 直接使用参考的 yaw ± 小扰动
        """
        sp = npc.spawn_params
        sr = npc.spawn_relation

        ref_a, ref_b, ref_yaw = ref["a"], ref["b"], ref["yaw"]

        # a: 参考横向位置 + 车道偏移
        lane_offset = 0.0
        if sr.lane == LaneRelation.ADJACENT_LEFT.value:
            lane_offset = -LANE_WIDTH
        elif sr.lane == LaneRelation.ADJACENT_RIGHT.value:
            lane_offset = LANE_WIDTH

        if sp.lateral_offset is not None:
            a = ref_a + sp.lateral_offset
        else:
            noise = self.rng.uniform(-0.5, 0.5)
            a = ref_a + lane_offset + noise

        # b: 按 distance 范围缩放
        target_distance = self.rng.uniform(sp.distance[0], sp.distance[1])
        behavior_hints = _BEHAVIOR_POSITION_HINTS.get(npc.behavior_class, {})
        distance_bias = behavior_hints.get("distance_bias", 0.0)
        target_distance += distance_bias

        ref_distance = abs(ref_b)
        if ref_distance > 0.5:
            scale = target_distance / ref_distance
            b = ref_b * scale
        else:
            sign = 1.0 if ref_b >= 0 else -1.0
            b = sign * target_distance

        yaw = ref_yaw + self.rng.uniform(-0.02, 0.02)

        return round(a, 2), round(b, 2), round(yaw, 6)

    def _resolve_position_geometric(self, npc: NpcSpec) -> Tuple[float, float]:
        """
        几何降级：当无参考位置时，用简单直行假设计算。
        仅适合直行道路场景。
        """
        sr = npc.spawn_relation
        sp = npc.spawn_params
        direction = sr.direction
        lane = sr.lane

        distance = self.rng.uniform(sp.distance[0], sp.distance[1])

        if sp.lateral_offset is not None:
            lateral = sp.lateral_offset
        else:
            lateral = self._compute_lateral_offset(lane, direction)

        behavior_hints = _BEHAVIOR_POSITION_HINTS.get(npc.behavior_class, {})
        lateral_bias = behavior_hints.get("lateral_bias", 0.0)
        distance_bias = behavior_hints.get("distance_bias", 0.0)

        a, b = self._direction_to_ab(
            direction, distance + distance_bias, lateral + lateral_bias
        )
        return round(a, 2), round(b, 2)

    def _compute_lateral_offset(self, lane: str, direction: str) -> float:
        """根据车道关系计算横向偏移基准"""
        if lane == LaneRelation.SAME.value:
            return self.rng.uniform(-0.5, 0.5)
        elif lane == LaneRelation.ADJACENT_LEFT.value:
            return -(LANE_WIDTH + self.rng.uniform(-0.3, 0.3))
        elif lane == LaneRelation.ADJACENT_RIGHT.value:
            return LANE_WIDTH + self.rng.uniform(-0.3, 0.3)
        return 0.0

    def _direction_to_ab(
        self, direction: str, distance: float, lateral: float
    ) -> Tuple[float, float]:
        """几何降级的方向→坐标映射（仅直行道路准确）"""
        d = abs(distance)

        if direction == SpawnDirection.FRONT.value:
            return (lateral, d)
        elif direction == SpawnDirection.REAR.value:
            return (lateral, -d)
        elif direction == SpawnDirection.LEFT.value:
            return (-abs(lateral) if lateral != 0 else -LANE_WIDTH, self.rng.uniform(-2, 2))
        elif direction == SpawnDirection.RIGHT.value:
            return (abs(lateral) if lateral != 0 else LANE_WIDTH, self.rng.uniform(-2, 2))
        elif direction == SpawnDirection.FRONT_LEFT.value:
            return (-abs(lateral) if lateral != 0 else -LANE_WIDTH, d)
        elif direction == SpawnDirection.FRONT_RIGHT.value:
            return (abs(lateral) if lateral != 0 else LANE_WIDTH, d)
        elif direction == SpawnDirection.REAR_LEFT.value:
            return (-abs(lateral) if lateral != 0 else -LANE_WIDTH, -d)
        elif direction == SpawnDirection.REAR_RIGHT.value:
            return (abs(lateral) if lateral != 0 else LANE_WIDTH, -d)
        return (lateral, d)

    def _resolve_yaw_geometric(self, npc: NpcSpec) -> float:
        """几何降级的 yaw 计算（假设直行道路 yaw≈0）"""
        direction = npc.spawn_relation.direction
        if direction in (SpawnDirection.LEFT.value, SpawnDirection.RIGHT.value):
            return self.rng.uniform(-0.05, 0.05)
        return round(self.rng.uniform(-0.001, 0.001), 6)

    def _sample_speed(self, npc: NpcSpec) -> float:
        """在速度区间内采样初始速度"""
        sp = npc.spawn_params
        speed = self.rng.uniform(sp.speed[0], sp.speed[1])

        behavior_hints = _BEHAVIOR_POSITION_HINTS.get(npc.behavior_class, {})
        speed_bias = behavior_hints.get("speed_bias", 0.0)
        speed = max(0.5, speed + speed_bias)

        return round(speed, 1)

    def _select_car_model(
        self, npc: NpcSpec, used_models: List[str]
    ) -> str:
        """选择车辆模型，尽量避免重复"""
        if npc.car_model:
            return npc.car_model

        available = [m for m in self.car_models if m not in used_models]
        if not available:
            available = self.car_models

        return self.rng.choice(available)

    def _build_controller_args(
        self, npc: NpcSpec, sampled_speed: float
    ) -> Dict[str, Any]:
        """
        构建 controller_args。

        当 npc.adversarial_params 存在（迭代优化模式）时，将全部 25 个
        可优化参数直接写入 controller_args，控制器侧自动切换到
        "完整参数模式"，跳过 adversarial_level 查表。
        """
        if npc.controller == "AdversarialController":
            args: Dict[str, Any] = {
                "initial_speed": sampled_speed,
                "adversarial_level": npc.difficulty_level,
            }

            if npc.adversarial_params:
                _SKIP = {'level_name', 'level_description', 'planning_dt', 'initial_speed'}
                for k, v in npc.adversarial_params.items():
                    if k not in _SKIP:
                        args[k] = v

            if npc.trigger.type != TriggerType.IMMEDIATE.value:
                args["trigger_type"] = npc.trigger.type
                args["trigger_value"] = npc.trigger.value
            return args

        if npc.controller in ("IDM", "IDMPlanner"):
            return {}

        return {"initial_speed": sampled_speed}

    def _validate_npc_entry(
        self,
        npc: NpcSpec,
        a: float,
        b: float,
        speed: float,
        index: int,
        warnings: List[str],
    ):
        """校验 NPC 条目的合理性"""
        if abs(a) > 20:
            warnings.append(
                f"NPC[{index}] 横向偏移 a={a:.1f}m 过大, 可能超出道路范围"
            )
        if abs(b) > 50:
            warnings.append(
                f"NPC[{index}] 纵向偏移 b={b:.1f}m 过大, NPC 可能不可见"
            )
        if speed > 15:
            warnings.append(
                f"NPC[{index}] 初始速度 {speed:.1f}m/s 过高"
            )

        behavior = npc.behavior_class
        direction = npc.spawn_relation.direction
        hints = _BEHAVIOR_POSITION_HINTS.get(behavior, {})
        preferred = hints.get("preferred_directions", [])
        if preferred and direction not in preferred:
            warnings.append(
                f"NPC[{index}] behavior_class='{behavior}' 通常搭配 "
                f"direction={preferred}, 当前 direction='{direction}'"
            )

    # ------------------------------------------------------------------
    # 内部方法：YAML 渲染
    # ------------------------------------------------------------------

    def _render_yaml(
        self, config: Dict[str, Any], spec: ScenarioSpec
    ) -> str:
        """渲染最终 YAML 字符串（带注释头部）"""
        lines = []

        lines.append(f"# HUGSIM 对抗场景配置 (自动编译)")
        lines.append(f"# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"# 编译源: ScenarioSpec")
        if spec.description:
            desc_lines = spec.description.strip().splitlines()
            lines.append(f"# 场景描述: {desc_lines[0]}")
            for dl in desc_lines[1:]:
                lines.append(f"#   {dl}")
        lines.append("#")
        lines.append("# 对抗等级: mild(温和) / standard(标准) / aggressive(激进) / extreme(极端)")
        lines.append("")

        ordered_config = self._order_config(config)
        yaml_body = yaml.dump(
            ordered_config,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )

        lines.append(yaml_body)
        return "\n".join(lines)

    def _order_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """按标准顺序排列配置键"""
        key_order = [
            "mode", "plan_list", "scene_name",
            "iteration", "sh_degree", "load_HD_map",
            "white_background", "data_device", "data_type",
            "start_euler", "start_ab", "start_velo", "start_steer",
            "target", "affine", "quiet", "ignore_dynamic", "unicycle",
        ]
        ordered: Dict[str, Any] = {}
        for key in key_order:
            if key in config:
                ordered[key] = config[key]
        for key, val in config.items():
            if key not in ordered:
                ordered[key] = val
        return ordered

    _POSITION_ORDER = [
        "front", "frontleft", "frontright",
        "left", "right",
        "rear", "rearleft", "rearright",
    ]

    def _generate_filename(
        self, spec: ScenarioSpec, scene_id: str
    ) -> str:
        """生成标准命名格式的文件名"""
        npc_count = len(spec.npcs)

        positions = []
        for npc in spec.npcs:
            d = npc.spawn_relation.direction
            short = d.replace("_", "")
            if short not in positions:
                positions.append(short)
        positions.sort(
            key=lambda p: self._POSITION_ORDER.index(p)
            if p in self._POSITION_ORDER else 99
        )
        position_layout = "-".join(positions) if positions else "custom"

        levels = [npc.difficulty_level for npc in spec.npcs]
        intensity_order = ["mild", "standard", "aggressive", "extreme"]
        max_level_idx = max(
            (intensity_order.index(l) for l in levels if l in intensity_order),
            default=1,
        )
        intensity = intensity_order[max_level_idx]

        timestamp = datetime.now().strftime("%H%M%S")
        return f"{scene_id}_{npc_count}npc_{position_layout}_{intensity}_{timestamp}.yaml"

    # ------------------------------------------------------------------
    # 静态场景参数管理
    # ------------------------------------------------------------------

    def load_static_from_existing(self, yaml_path: str) -> Dict[str, Any]:
        """
        从已有 YAML 中提取静态场景参数（排除 plan_list）

        用于保持与手写配置的一致性。
        """
        with open(yaml_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        static_keys = set(STATIC_SCENE_DEFAULTS.keys())
        static_keys.add("scene_name")
        static_keys.discard("plan_list")

        static_params = {}
        for key in static_keys:
            if key in config:
                static_params[key] = config[key]

        return static_params

    def set_static_defaults(self, defaults: Dict[str, Any]):
        """更新静态场景默认参数"""
        self.static_defaults.update(defaults)


# ============================================================================
# 便捷函数
# ============================================================================

def compile_spec(
    spec: Union[ScenarioSpec, Dict[str, Any], str],
    output_dir: Optional[str] = None,
    configs_dir: str = "workdir/configs/raw",
    seed: Optional[int] = None,
) -> CompileResult:
    """
    一键编译 ScenarioSpec 为 YAML

    Args:
        spec: ScenarioSpec 实例、字典或 JSON 字符串
        output_dir: 输出目录（默认自动生成）
        configs_dir: 配置文件根目录
        seed: 随机种子

    Returns:
        CompileResult
    """
    compiler = Spec2YamlCompiler(configs_dir=configs_dir, seed=seed)

    if isinstance(spec, str):
        parsed_spec = ScenarioSpec.from_json(spec)
    elif isinstance(spec, dict):
        parsed_spec = ScenarioSpec.from_dict(spec)
    else:
        parsed_spec = spec

    if output_dir:
        return compiler.compile_and_save(parsed_spec, output_dir)
    return compiler.compile(parsed_spec)


def compile_spec_json(json_str: str, output_path: Optional[str] = None) -> str:
    """
    从 JSON 字符串编译并返回 YAML 字符串

    适合直接在 LLM pipeline 中调用。

    Args:
        json_str: ScenarioSpec JSON
        output_path: 可选保存路径

    Returns:
        生成的 YAML 字符串
    """
    result = compile_spec(json_str)
    if output_path:
        result.save(output_path)
    return result.yaml_string


# ============================================================================
# CLI 入口
# ============================================================================

def main():
    """命令行入口：编译 ScenarioSpec JSON 文件为 YAML"""
    import argparse

    parser = argparse.ArgumentParser(
        description="ScenarioSpec → YAML 编译器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  # 编译 JSON 文件
  python -m workdir.llm_scenario_selector.spec2yaml_compiler spec.json

  # 编译并保存到指定目录
  python -m workdir.llm_scenario_selector.spec2yaml_compiler spec.json -o workdir/configs/raw

  # 编译内置示例
  python -m workdir.llm_scenario_selector.spec2yaml_compiler --example front_brake

  # 输出 JSON Schema
  python -m workdir.llm_scenario_selector.spec2yaml_compiler --schema
        """,
    )
    parser.add_argument("input", nargs="?", help="ScenarioSpec JSON 文件路径")
    parser.add_argument("-o", "--output", help="输出目录")
    parser.add_argument("--example", help="使用内置示例 (front_brake / cutin_from_left / front_rear_pincer / side_squeeze_extreme)")
    parser.add_argument("--schema", action="store_true", help="输出 JSON Schema")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--print-yaml", action="store_true", help="打印生成的 YAML 到标准输出")

    args = parser.parse_args()

    if args.schema:
        from .scenario_spec import get_json_schema
        print(json.dumps(get_json_schema(), indent=2, ensure_ascii=False))
        return

    if args.example:
        from .scenario_spec import get_example_spec
        spec = get_example_spec(args.example)
        print(f"使用内置示例: {args.example}")
    elif args.input:
        spec = ScenarioSpec.from_file(args.input)
        print(f"加载 ScenarioSpec: {args.input}")
    else:
        parser.print_help()
        return

    compiler = Spec2YamlCompiler(seed=args.seed)

    if args.output:
        result = compiler.compile_and_save(spec, args.output)
        print(f"已保存: {result.output_path}")
    else:
        result = compiler.compile(spec)

    if args.print_yaml or not args.output:
        print("\n--- 生成的 YAML 配置 ---")
        print(result.yaml_string)

    if result.warnings:
        print("\n⚠ 编译警告:")
        for w in result.warnings:
            print(f"  - {w}")


if __name__ == "__main__":
    main()
