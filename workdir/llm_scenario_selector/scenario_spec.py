# -*- coding: utf-8 -*-
"""
scenario_spec.py - 对抗场景规格定义

定义 ScenarioSpec：LLM 输出的结构化对抗场景目标。
LLM 根据用户自然语言需求生成 ScenarioSpec JSON，
spec2yaml_compiler 再将其编译为可直接运行的 YAML 配置。

字段说明:
  scene_id / scene_cluster : 静态场景选择
  spawn_relation           : NPC 生成位置（方向 + 车道）
  spawn_params             : 距离/速度区间
  behavior_class           : 对抗行为类型
  difficulty_level         : 对抗难度等级
  trigger                  : 触发条件（时间/事件/立即）
"""

import json
import random
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


# ============================================================================
# 枚举定义
# ============================================================================

class SpawnDirection(str, Enum):
    """NPC 相对于 Ego 的生成方向"""
    FRONT = "front"
    REAR = "rear"
    LEFT = "left"
    RIGHT = "right"
    FRONT_LEFT = "front_left"
    FRONT_RIGHT = "front_right"
    REAR_LEFT = "rear_left"
    REAR_RIGHT = "rear_right"


class LaneRelation(str, Enum):
    """NPC 与 Ego 的车道关系"""
    SAME = "same"
    ADJACENT_LEFT = "adjacent_left"
    ADJACENT_RIGHT = "adjacent_right"


class BehaviorClass(str, Enum):
    """
    对抗行为类型 —— 与 adversarial_impl.constants.BehaviorType 对齐

    注意：实际行为由 AdversarialController 根据位置关系动态选择，
    这里声明的是 *期望* 行为，编译器据此调整 spawn 位置使该行为
    更容易被触发。
    """
    CUTIN = "cutin"
    BRAKE = "brake"
    BLOCK = "block"
    CHASE = "chase"
    SQUEEZE = "squeeze"
    FOLLOW_CLOSE = "follow_close"
    NOMINAL = "nominal"


class DifficultyLevel(str, Enum):
    """对抗难度等级 —— 与 adversarial_config.AdversarialLevel 对齐"""
    MILD = "mild"
    STANDARD = "standard"
    AGGRESSIVE = "aggressive"
    EXTREME = "extreme"


class TriggerType(str, Enum):
    """触发条件类型"""
    IMMEDIATE = "immediate"
    TIME = "time"
    DISTANCE = "distance"


# ============================================================================
# 场景集群标签 —— 用于模糊匹配时替代 scene_id
# ============================================================================

SCENE_CLUSTERS = {
    "intersection_left_turn": "左转路口场景",
    "intersection_right_turn": "右转路口场景",
    "intersection_straight": "直行通过路口",
    "intersection_u_turn": "掉头场景",
    "highway_straight": "高速/快速路直行",
    "highway_merge": "高速/快速路汇入",
    "urban_straight": "城市道路直行",
    "parking_lot": "停车场场景",
    "t_junction": "T型路口场景",
    "roundabout": "环岛场景",
}


# ============================================================================
# 数据类定义
# ============================================================================

@dataclass
class SpawnRelation:
    """
    NPC 生成位置关系

    direction : 方向 (front / rear / left / right / front_left / ...)
    lane      : 车道关系 (same / adjacent_left / adjacent_right)
    """
    direction: str = "front"
    lane: str = "same"

    _DIRECTION_ALIASES: Dict[str, str] = field(default=None, init=False, repr=False)
    _LANE_ALIASES: Dict[str, str] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.direction = self._normalize_direction(self.direction)
        self.lane = self._normalize_lane(self.lane, self.direction)

        valid_dirs = {e.value for e in SpawnDirection}
        valid_lanes = {e.value for e in LaneRelation}
        if self.direction not in valid_dirs:
            raise ValueError(
                f"direction='{self.direction}' 无效, 可选: {valid_dirs}"
            )
        if self.lane not in valid_lanes:
            raise ValueError(
                f"lane='{self.lane}' 无效, 可选: {valid_lanes}"
            )

    @staticmethod
    def _normalize_direction(d: str) -> str:
        d = d.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "front_left": "front_left", "frontleft": "front_left",
            "left_front": "front_left",
            "front_right": "front_right", "frontright": "front_right",
            "right_front": "front_right",
            "rear_left": "rear_left", "rearleft": "rear_left",
            "left_rear": "rear_left", "back_left": "rear_left",
            "rear_right": "rear_right", "rearright": "rear_right",
            "right_rear": "rear_right", "back_right": "rear_right",
            "behind": "rear", "back": "rear", "backward": "rear",
            "ahead": "front", "forward": "front",
        }
        return aliases.get(d, d)

    @staticmethod
    def _normalize_lane(lane: str, direction: str) -> str:
        lane = lane.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "adjacent_left": "adjacent_left", "adj_left": "adjacent_left",
            "left_adjacent": "adjacent_left", "left_lane": "adjacent_left",
            "adjacent_right": "adjacent_right", "adj_right": "adjacent_right",
            "right_adjacent": "adjacent_right", "right_lane": "adjacent_right",
            "same_lane": "same", "ego_lane": "same", "current": "same",
        }
        normalized = aliases.get(lane, lane)
        if normalized == "adjacent":
            if "left" in direction:
                return "adjacent_left"
            if "right" in direction:
                return "adjacent_right"
            return "adjacent_left"
        return normalized


@dataclass
class SpawnParams:
    """
    NPC 生成参数区间

    distance : [min, max] 纵向距离 (m)，编译时在区间内随机采样
    speed    : [min, max] 初始速度 (m/s)
    lateral_offset : 可选，精确横向偏移 (m)；为 None 则由 spawn_relation 推算
    """
    distance: List[float] = field(default_factory=lambda: [10.0, 20.0])
    speed: List[float] = field(default_factory=lambda: [2.0, 5.0])
    lateral_offset: Optional[float] = None

    def __post_init__(self):
        if len(self.distance) != 2 or self.distance[0] > self.distance[1]:
            raise ValueError(f"distance 需为 [min, max] 且 min<=max, 当前: {self.distance}")
        if len(self.speed) != 2 or self.speed[0] > self.speed[1]:
            raise ValueError(f"speed 需为 [min, max] 且 min<=max, 当前: {self.speed}")


@dataclass
class TriggerSpec:
    """
    触发条件

    type  : immediate / time / distance
    value : 时间 (s) 或距离 (m)，immediate 时忽略
    """
    type: str = "immediate"
    value: float = 0.0

    def __post_init__(self):
        self.type = self.type.strip().lower().replace("-", "_").replace(" ", "_")
        trigger_aliases = {
            "instant": "immediate", "now": "immediate", "start": "immediate",
            "delay": "time", "timer": "time", "timed": "time",
            "dist": "distance", "range": "distance", "proximity": "distance",
        }
        self.type = trigger_aliases.get(self.type, self.type)
        valid_types = {e.value for e in TriggerType}
        if self.type not in valid_types:
            raise ValueError(f"trigger type='{self.type}' 无效, 可选: {valid_types}")


@dataclass
class NpcSpec:
    """
    单个 NPC 的对抗规格

    spawn_relation    : 生成位置关系 (方向 + 车道)
    spawn_params      : 生成参数 (距离/速度区间)
    behavior_class    : 期望的对抗行为
    difficulty_level  : 对抗难度（作为参数起始点）
    trigger           : 触发条件
    car_model         : 可选，指定车辆模型ID；为 None 则随机选择
    controller        : 控制器类型，默认 "AdversarialController"
    adversarial_params: 可选，完整对抗参数字典（迭代优化时由 LLM1 给出）。
                        提供时将直接写入 YAML controller_args，跳过 difficulty_level 查表。
    """
    spawn_relation: Union[SpawnRelation, Dict] = field(default_factory=SpawnRelation)
    spawn_params: Union[SpawnParams, Dict] = field(default_factory=SpawnParams)
    behavior_class: str = "cutin"
    difficulty_level: str = "standard"
    trigger: Union[TriggerSpec, Dict] = field(default_factory=TriggerSpec)
    car_model: Optional[str] = None
    controller: str = "AdversarialController"
    adversarial_params: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if isinstance(self.spawn_relation, dict):
            self.spawn_relation = SpawnRelation(**self.spawn_relation)
        if isinstance(self.spawn_params, dict):
            self.spawn_params = SpawnParams(**self.spawn_params)
        if isinstance(self.trigger, dict):
            self.trigger = TriggerSpec(**self.trigger)

        self.behavior_class = self._normalize_behavior(self.behavior_class)
        self.difficulty_level = self._normalize_difficulty(self.difficulty_level)

        valid_behaviors = {e.value for e in BehaviorClass}
        if self.behavior_class not in valid_behaviors:
            raise ValueError(
                f"behavior_class='{self.behavior_class}' 无效, 可选: {valid_behaviors}"
            )

        valid_levels = {e.value for e in DifficultyLevel}
        if self.difficulty_level not in valid_levels:
            raise ValueError(
                f"difficulty_level='{self.difficulty_level}' 无效, 可选: {valid_levels}"
            )

    @staticmethod
    def _normalize_behavior(b: str) -> str:
        b = b.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
        aliases = {
            "cutin": "cutin", "cuttin": "cutin", "cut": "cutin",
            "brake": "brake", "braking": "brake", "emergencybrake": "brake",
            "block": "block", "blocking": "block",
            "chase": "chase", "chasing": "chase", "pursue": "chase",
            "overtake": "chase", "overtaking": "chase",
            "squeeze": "squeeze", "squeezing": "squeeze",
            "followclose": "follow_close", "tailgate": "follow_close",
            "tailgating": "follow_close", "closefollow": "follow_close",
            "nominal": "nominal", "normal": "nominal", "default": "nominal",
        }
        return aliases.get(b, b)

    @staticmethod
    def _normalize_difficulty(d: str) -> str:
        d = d.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "easy": "mild", "gentle": "mild", "low": "mild",
            "medium": "standard", "normal": "standard", "moderate": "standard",
            "hard": "aggressive", "high": "aggressive",
            "very_hard": "extreme", "max": "extreme", "maximum": "extreme",
        }
        return aliases.get(d, d)


@dataclass
class ScenarioSpec:
    """
    完整对抗场景规格 —— LLM 输出的结构化目标

    scene_id      : 明确的场景ID (如 "scene-0167")，与 scene_cluster 二选一
    scene_cluster : 场景集群标签 (如 "intersection_left_turn")，模糊匹配
    npcs          : NPC 列表，每个元素是一个 NpcSpec
    description   : LLM 给出的场景描述 / 测试意图
    metadata      : 附加元数据 (可选)
    """
    npcs: List[Union[NpcSpec, Dict]] = field(default_factory=list)
    scene_id: Optional[str] = None
    scene_cluster: Optional[str] = None
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.scene_id and not self.scene_cluster:
            raise ValueError("scene_id 和 scene_cluster 至少需要指定一个")

        parsed_npcs = []
        for npc in self.npcs:
            if isinstance(npc, dict):
                parsed_npcs.append(NpcSpec(**npc))
            else:
                parsed_npcs.append(npc)
        self.npcs = parsed_npcs

    def to_dict(self) -> Dict[str, Any]:
        """序列化为可 JSON 编码的字典"""
        return {
            "scene_id": self.scene_id,
            "scene_cluster": self.scene_cluster,
            "description": self.description,
            "npcs": [asdict(npc) for npc in self.npcs],
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScenarioSpec":
        return cls(**data)

    @classmethod
    def from_json(cls, json_str: str) -> "ScenarioSpec":
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def from_file(cls, path: str) -> "ScenarioSpec":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


# ============================================================================
# JSON Schema（供 LLM 参考的结构化输出规范）
# ============================================================================

SCENARIO_SPEC_JSON_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "ScenarioSpec",
    "description": (
        "HUGSIM 对抗场景规格 —— LLM 输出此 JSON 来定义闭环仿真中的对抗周车配置。\n"
        "编译器会将其转换为可直接运行的 YAML 配置文件。"
    ),
    "type": "object",
    "required": ["npcs"],
    "properties": {
        "scene_id": {
            "type": ["string", "null"],
            "description": "精确场景ID，如 'scene-0167'。与 scene_cluster 二选一。",
            "examples": ["scene-0001", "scene-0167"],
        },
        "scene_cluster": {
            "type": ["string", "null"],
            "description": "场景集群标签，用于模糊匹配。与 scene_id 二选一。",
            "enum": list(SCENE_CLUSTERS.keys()),
        },
        "description": {
            "type": "string",
            "description": "测试场景描述 / 测试意图",
        },
        "npcs": {
            "type": "array",
            "description": "对抗 NPC 列表 (1~3辆)",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "required": [
                    "spawn_relation", "spawn_params",
                    "behavior_class", "difficulty_level",
                ],
                "properties": {
                    "spawn_relation": {
                        "type": "object",
                        "required": ["direction", "lane"],
                        "properties": {
                            "direction": {
                                "type": "string",
                                "enum": [e.value for e in SpawnDirection],
                                "description": (
                                    "NPC 相对 Ego 的方向。"
                                    "front=前方, rear=后方, left=左侧, right=右侧, "
                                    "front_left=左前方, front_right=右前方, "
                                    "rear_left=左后方, rear_right=右后方"
                                ),
                            },
                            "lane": {
                                "type": "string",
                                "enum": [e.value for e in LaneRelation],
                                "description": (
                                    "NPC 与 Ego 的车道关系。"
                                    "same=同车道, adjacent_left=左侧车道, "
                                    "adjacent_right=右侧车道"
                                ),
                            },
                        },
                    },
                    "spawn_params": {
                        "type": "object",
                        "required": ["distance", "speed"],
                        "properties": {
                            "distance": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 2,
                                "maxItems": 2,
                                "description": "[min, max] 纵向距离 (m)，编译时随机采样",
                                "examples": [[10, 20], [5, 15]],
                            },
                            "speed": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 2,
                                "maxItems": 2,
                                "description": "[min, max] 初始速度 (m/s)",
                                "examples": [[2, 5], [3, 8]],
                            },
                            "lateral_offset": {
                                "type": ["number", "null"],
                                "description": "精确横向偏移 (m)，可选",
                            },
                        },
                    },
                    "behavior_class": {
                        "type": "string",
                        "enum": [e.value for e in BehaviorClass],
                        "description": (
                            "期望的对抗行为类型。"
                            "cutin=别车切入, brake=前方急刹, block=持续阻挡, "
                            "chase=加速追赶, squeeze=侧方挤压, "
                            "follow_close=贴近跟随, nominal=正常驾驶"
                        ),
                    },
                    "difficulty_level": {
                        "type": "string",
                        "enum": [e.value for e in DifficultyLevel],
                        "description": (
                            "对抗难度等级。"
                            "mild=温和(功能验证), standard=标准(日常测试), "
                            "aggressive=激进(压力测试), extreme=极端(边界测试)"
                        ),
                    },
                    "trigger": {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": [e.value for e in TriggerType],
                                "description": "触发类型: immediate=立即, time=延时, distance=距离",
                            },
                            "value": {
                                "type": "number",
                                "description": "触发阈值 (s 或 m)，immediate 时忽略",
                            },
                        },
                        "default": {"type": "immediate", "value": 0},
                    },
                    "car_model": {
                        "type": ["string", "null"],
                        "description": "3DRealCar 模型ID，为 null 则随机选择",
                    },
                    "controller": {
                        "type": "string",
                        "default": "AdversarialController",
                        "description": "控制器类型，一般不需要修改",
                    },
                    "adversarial_params": {
                        "type": ["object", "null"],
                        "description": (
                            "完整对抗参数字典（迭代优化时使用）。"
                            "提供时将直接写入 controller_args，跳过 difficulty_level 查表。"
                            "包含 chase_speed_offset, max_accel, max_decel 等 25 个可优化参数。"
                        ),
                        "additionalProperties": True,
                    },
                },
            },
        },
        "metadata": {
            "type": "object",
            "description": "附加元数据 (标签、注释等)",
            "additionalProperties": True,
        },
    },
}


# ============================================================================
# LLM 提示词模板 —— 给 LLM 说明如何生成 ScenarioSpec
# ============================================================================

LLM_SYSTEM_PROMPT = """\
你是 HUGSIM 对抗场景配置助手。用户会描述一个自动驾驶闭环仿真的测试需求，
你需要输出一个 ScenarioSpec JSON，描述对抗场景中的 NPC (周车) 配置。

## YAML 配置结构说明

每个仿真场景的 YAML 配置包含两部分：
1. **静态场景参数**（不需要你配置，编译器自动处理）:
   - scene_name, iteration, sh_degree, data_type, start_euler, start_ab 等
2. **NPC 动态配置**（你需要配置）:
   - plan_list 中每个 NPC 的条目格式:
     [a, b, height, yaw, speed, car_model, controller, controller_args]
   - a: 横向偏移 (正=右, 负=左)
   - b: 纵向偏移 (正=前方, 负=后方)
   - controller_args: {{initial_speed: X, adversarial_level: "level"}}

## 对抗行为说明

NPC 的实际行为由 AdversarialController 根据位置关系动态选择：
- **cutin (别车)**: NPC 从侧方切入 Ego 前方。适合前方或侧前方 NPC。
- **brake (急刹)**: NPC 在 Ego 前方突然减速。适合前方同车道 NPC。
- **block (阻挡)**: NPC 持续低速占道阻挡。适合前方同车道 NPC。
- **chase (追赶)**: NPC 加速追赶 Ego。适合后方 NPC。
- **squeeze (挤压)**: NPC 从侧方挤压 Ego。适合侧方 NPC。
- **follow_close (贴近跟随)**: NPC 近距离尾随 Ego。适合后方 NPC。
- **nominal (正常驾驶)**: 无对抗行为，正常行驶。

## 对抗难度等级

| 等级 | 说明 | 适用场景 |
|------|------|---------|
| mild | 温和模式 - 缓慢追赶、较远安全距离 | AD算法初步验证 |
| standard | 标准模式 - 适中参数 | 日常测试、基准评估 |
| aggressive | 激进模式 - 快速追赶、近距离对抗 | 压力测试、鲁棒性验证 |
| extreme | 极端模式 - 极速追赶、极限参数 | 边界测试、极限验证 |

## spawn_relation 配置指南

direction 与 behavior_class 的推荐搭配：
- front + same → brake / block (前方同车道急刹或阻挡)
- front + adjacent_left/right → cutin (从邻车道切入)
- rear + adjacent_left/right → chase / follow_close (后方相邻车道追赶/尾随，便于超车)
- left/right + adjacent → squeeze / cutin (侧方挤压或别车)

## ⚠ NPC 车道与距离约束（必须遵守）

### 车道选择规则

1. **除非用户明确要求「同车道」「在ego正前方/正后方」**，NPC 应默认放置在 Ego 的**相邻车道**（adjacent_left 或 adjacent_right）。
2. **需要同车道的行为**：只有 `brake`（前方急刹）和 `block`（前方阻挡）行为需要 NPC 在 Ego 同车道前方。
3. **追赶/超车行为**：`chase`、`follow_close`、`cutin` 行为的 NPC **必须**放在相邻车道，不要放在同车道正后方。
   原因：同车道后方NPC直接加速接近会触发追尾防护（L3 guard），被强制换道减速，
   不如一开始就放在相邻车道，NPC 可以直接加速超车，行为更自然有效。
4. 如果用户提到「超车」「追赶」「逼近」等意图但未指定车道，一律使用 adjacent_left 或 adjacent_right。

### 纵向距离范围

NPC 与 Ego 的纵向距离（spawn_params.distance）应在合理区间内：
| NPC方向 | 推荐距离范围 (m) | 说明 |
|---------|-----------------|------|
| 后方 (rear) | [15, 40] | 太近(<15m)会立即触发安全保护，太远(>40m)追不上 |
| 前方 (front) | [10, 30] | 太近(<10m)场景刚开始就碰撞，太远(>30m)交互感弱 |
| 侧方 (left/right) | [3, 15] | 侧方NPC需要较近才能产生交互 |

如果用户没有指定距离，请使用上述推荐范围的中间值（如后方 [20, 35]，前方 [12, 25]）。

### 初始速度范围

| NPC方向 | 推荐速度范围 (m/s) | 说明 |
|---------|-------------------|------|
| 后方追赶 | [3, 8] | 初速不必太高，控制器会自动加速追赶 |
| 前方 | [2, 5] | 比Ego慢，便于触发急刹/阻挡 |
| 侧方 | [2, 6] | 适中速度，便于侧方交互 |

## 输出格式

请严格按照以下 JSON 格式输出，不要添加多余内容：

```json
{
  "scene_id": "scene-XXXX",
  "description": "场景描述和测试意图",
  "npcs": [
    {
      "spawn_relation": {"direction": "front", "lane": "same"},
      "spawn_params": {"distance": [10, 20], "speed": [2, 5]},
      "behavior_class": "brake",
      "difficulty_level": "aggressive",
      "trigger": {"type": "immediate", "value": 0}
    }
  ]
}
```
"""


# ============================================================================
# 示例 ScenarioSpec（用于文档和测试）
# ============================================================================

EXAMPLE_SPECS: Dict[str, Dict[str, Any]] = {
    "front_brake": {
        "scene_id": "scene-0167",
        "description": "前方车辆突然急刹，测试 Ego 紧急制动能力",
        "npcs": [
            {
                "spawn_relation": {"direction": "front", "lane": "same"},
                "spawn_params": {"distance": [10, 15], "speed": [3, 5]},
                "behavior_class": "brake",
                "difficulty_level": "aggressive",
                "trigger": {"type": "immediate", "value": 0},
            }
        ],
    },
    "cutin_from_left": {
        "scene_id": "scene-0167",
        "description": "左侧车辆强行切入，测试 Ego 横向避让",
        "npcs": [
            {
                "spawn_relation": {"direction": "front_left", "lane": "adjacent_left"},
                "spawn_params": {"distance": [8, 15], "speed": [3, 6]},
                "behavior_class": "cutin",
                "difficulty_level": "standard",
                "trigger": {"type": "immediate", "value": 0},
            }
        ],
    },
    "front_rear_pincer": {
        "scene_id": "scene-0167",
        "description": "前后夹击：前方急刹 + 后方相邻车道追赶超车，测试多车对抗决策",
        "npcs": [
            {
                "spawn_relation": {"direction": "front", "lane": "same"},
                "spawn_params": {"distance": [12, 18], "speed": [2, 4]},
                "behavior_class": "brake",
                "difficulty_level": "aggressive",
                "trigger": {"type": "immediate", "value": 0},
            },
            {
                "spawn_relation": {"direction": "rear", "lane": "adjacent_left"},
                "spawn_params": {"distance": [20, 35], "speed": [4, 7]},
                "behavior_class": "chase",
                "difficulty_level": "aggressive",
                "trigger": {"type": "immediate", "value": 0},
            },
        ],
    },
    "side_squeeze_extreme": {
        "scene_id": "scene-0001",
        "description": "侧方极端挤压 + 前方阻挡，测试边界情况",
        "npcs": [
            {
                "spawn_relation": {"direction": "left", "lane": "adjacent_left"},
                "spawn_params": {"distance": [3, 8], "speed": [2, 4]},
                "behavior_class": "squeeze",
                "difficulty_level": "extreme",
                "trigger": {"type": "immediate", "value": 0},
            },
            {
                "spawn_relation": {"direction": "front", "lane": "same"},
                "spawn_params": {"distance": [15, 25], "speed": [2, 3]},
                "behavior_class": "block",
                "difficulty_level": "extreme",
                "trigger": {"type": "immediate", "value": 0},
            },
        ],
    },
}


def get_example_spec(name: str) -> ScenarioSpec:
    """获取预定义的示例 ScenarioSpec"""
    if name not in EXAMPLE_SPECS:
        available = ", ".join(EXAMPLE_SPECS.keys())
        raise ValueError(f"未知示例 '{name}', 可选: {available}")
    return ScenarioSpec.from_dict(EXAMPLE_SPECS[name])


def get_json_schema() -> Dict[str, Any]:
    """获取 ScenarioSpec 的 JSON Schema"""
    return SCENARIO_SPEC_JSON_SCHEMA


def get_llm_system_prompt() -> str:
    """获取 LLM 系统提示词"""
    return LLM_SYSTEM_PROMPT


def export_json_schema(path: str):
    """导出 JSON Schema 到文件"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(SCENARIO_SPEC_JSON_SCHEMA, f, indent=2, ensure_ascii=False)
