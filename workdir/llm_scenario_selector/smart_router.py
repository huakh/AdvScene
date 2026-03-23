# -*- coding: utf-8 -*-
"""
smart_router.py - 智能场景路由器

统一 select 与 generate 两条路径：一次 LLM 调用同时完成
  1. 理解用户自然语言需求
  2. 从场景描述库选择最合适的 scene_id
  3. 评估该 scene 下已有的 YAML 配置
  4. 决策: use_existing (直接复用) / generate_new (编译新 YAML)

用法:
    from workdir.llm_scenario_selector.smart_router import SmartScenarioRouter

    router = SmartScenarioRouter()
    result = router.route("T型路口，前后两辆NPC，前方急刹，后方追赶，激进对抗")
    print(result.action, result.yaml_path)
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .hierarchical_selector import HierarchicalScenarioSelector
from .scenario_spec import (
    EXAMPLE_SPECS,
    ScenarioSpec,
    get_llm_system_prompt,
)
from .spec2yaml_compiler import CompileResult, Spec2YamlCompiler

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent


# ============================================================================
# Prompt 模板
# ============================================================================

SMART_ROUTING_INSTRUCTIONS = """\
你是 HUGSIM 对抗场景配置助手。你的任务分两步完成：

## 第一步：选择最合适的静态场景 (scene_id)

根据用户描述的场景需求（主车行为、路口类型、对抗意图等），
从后面的【可用场景列表】中**筛选出所有满足场景需求的候选场景**。

### ⚠ 主车行为匹配：使用「实际轨迹」而非旧字段

每个场景提供了 **主车实际轨迹** 信息，格式示例：
  `直行→微右转 | 前25%: 直行(34m) | 总距离141m | 高速(9.6m/s)`
- **overall_trajectory** 给出主车完整行驶过程（如"直行→微右转"表示大部分直行、末段微右转）
- **initial_25pct** 给出起始段行为（最重要：NPC通常在起始段附近）
- 当用户要求"直行场景"时，**只要前25%是直行就满足需求**，即使末段有转弯也可以
- 旧的 `ego_behavior.maneuver` 字段仅描述最终航向变化，**可能不准确**，请以实际轨迹为准

### 场景筛选后的择优规则

当有多个场景都满足用户需求时，**优先选择 log_replay_hdscore 更高的场景**。
每个场景标注了 `hdscore(max=X)` 表示该场景在三个 AD 系统中最高的 hdscore。
hdscore 越高说明 Ego 在该场景中驾驶能力越强，作为对抗测试的目标更有价值
（对抗成功的意义更大）。

优先级排序：
1. **场景类型匹配**（路口、主车行为等必须符合用户需求）
2. **hdscore 越高越好**（多个候选场景满足需求时，选 hdscore 最高的）
3. 有已有 YAML 配置的场景优先（减少生成新配置的风险）

## 第二步：评估已有 YAML 或生成新配置

查看该 scene_id 下的【已有 YAML 配置】：
- 如果某个已有 YAML **基本满足**用户需求 → 选择 "use_existing"
- 如果没有合适的 → 选择 "generate_new" 并输出 ScenarioSpec JSON

### 判断「基本满足」的标准（按优先级排序）

**核心匹配项**（必须满足）：
1. NPC 数量匹配（±1 辆可接受）
2. NPC 位置方向基本吻合（前方/后方/侧方）

**加分项**（可选）：
3. 行为类型相容（如用户要急刹，有 brake 就满足）

**不影响匹配的项**：
- ⚠ 对抗难度等级（adversarial_level）**完全不影响匹配**！
  即使 YAML 中是 aggressive 而用户要 standard，也视为「基本满足」。
  难度等级会在后处理阶段自动覆盖，选择 YAML 时请忽略它。

核心匹配项全部满足即可视为「基本满足」。

## 输出格式

⚠ **务必直接输出 JSON**，不要在 JSON 之前写长篇分析！
请严格按以下 JSON 格式输出（用 ```json 包裹），可在 JSON 之后用 1-2 句话补充理由。

### 选项 A：使用已有 YAML

```json
{
  "action": "use_existing",
  "scene_id": "scene-XXXX",
  "config_file": "完整文件名.yaml",
  "confidence": 0.9,
  "reasoning": "选择理由（中文）"
}
```

### 选项 B：生成新配置

```json
{
  "action": "generate_new",
  "scene_id": "scene-XXXX",
  "confidence": 0.85,
  "reasoning": "为什么已有配置不满足 + 新配置设计思路",
  "spec": {
    "scene_id": "scene-XXXX",
    "description": "场景描述",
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
}
```

## ⚠ NPC 位置约束（generate_new 时必须遵守）

1. **车道选择**：除非用户明确要求同车道，NPC 应默认放在 Ego 的**相邻车道**。
   - 只有 `brake`/`block` 行为需要同车道前方
   - `chase`/`follow_close`/`cutin` 行为**必须**使用相邻车道（adjacent_left 或 adjacent_right）
2. **纵向距离**（根据行为类型有不同推荐范围）：
   - 一般后方 [15, 40]m，前方 [10, 30]m，侧方 [3, 15]m
   - **chase/cutin 行为的后方 NPC 应更近：[10, 20]m**（确保 NPC 能在仿真早期接近 Ego）
   - **follow_close 行为的后方 NPC：[8, 18]m**
3. **初始速度**：后方 [3, 8] m/s，前方 [2, 5] m/s，侧方 [2, 6] m/s。
"""

YAML_FORMAT_GUIDE = """\
## YAML plan_list 格式说明

每个 NPC 在 plan_list 中的条目格式:
  [a, b, height, yaw, speed, car_model, controller, controller_args]

| 字段 | 说明 | 示例值 |
|------|------|--------|
| a | 横向偏移 (正=右, 负=左) | -1.22, 0.30 |
| b | 纵向偏移 (正=前方, 负=后方) | 10.50, -8.00 |
| height | 车辆高度偏移 | -0.30 |
| yaw | 初始朝向角 (rad) | 0.0, -0.0008 |
| speed | 初始速度 (m/s) | 2, 3, 5 |
| car_model | 3DRealCar 模型ID | "2024_07_05_16_10_02" |
| controller | 控制器类型 | AdversarialController |
| controller_args | 控制器参数 | {initial_speed: 3, adversarial_level: aggressive} |

对抗等级: mild(温和) / standard(标准) / aggressive(激进) / extreme(极端)
行为类型: cutin(别车) / brake(急刹) / block(阻挡) / chase(追赶) / squeeze(挤压) / follow_close(尾随)
"""


# ============================================================================
# YAML → ScenarioSpec 解析辅助函数
# ============================================================================

def _classify_direction_from_ab(a: float, b: float) -> str:
    """根据 plan_list 中的 (a, b) 坐标推断 NPC 方向。"""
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


def _classify_lane_from_a(a: float) -> str:
    """根据 plan_list 中的横向偏移 a 推断车道关系。"""
    if a < -3.0:
        return "adjacent_left"
    if a > 3.0:
        return "adjacent_right"
    return "same"


# ============================================================================
# 结果数据类
# ============================================================================

@dataclass
class SmartRouteResult:
    """智能路由结果"""
    success: bool
    action: str  # "use_existing" | "generate_new" | "error"
    query: str
    scene_id: str = ""
    yaml_path: Optional[str] = None
    yaml_content: str = ""
    confidence: float = 0.0
    reasoning: str = ""
    scenario_spec: Optional[ScenarioSpec] = None
    compile_result: Optional[CompileResult] = None
    llm_raw_output: str = ""
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "action": self.action,
            "query": self.query,
            "scene_id": self.scene_id,
            "yaml_path": self.yaml_path,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "warnings": self.warnings,
            "error": self.error,
            "scenario_spec": (
                self.scenario_spec.to_dict() if self.scenario_spec else None
            ),
        }


# ============================================================================
# 智能路由器
# ============================================================================

class SmartScenarioRouter:
    """
    智能场景路由器 —— 统一 select 与 generate 的决策链路

    一次 LLM 调用完成:
      1. 理解用户自然语言需求
      2. 从场景描述库选择最合适的 scene_id
      3. 评估该 scene 下已有的 YAML 配置
      4. 决策: use_existing (直接复用) / generate_new (生成新配置)
    """

    def __init__(
        self,
        llm_client=None,
        scene_descriptions_path: Optional[str] = None,
        configs_dir: Optional[str] = None,
        project_root: Optional[str] = None,
        auto_save: bool = True,
        seed: Optional[int] = None,
        model: Optional[str] = None,
    ):
        self.project_root = Path(project_root or PROJECT_ROOT)
        self.configs_dir = Path(
            configs_dir or self.project_root / "workdir" / "configs" / "raw"
        )
        self.scene_desc_path = Path(
            scene_descriptions_path
            or self.project_root / "workdir" / "scene_detailed_descriptions.json"
        )
        self.auto_save = auto_save

        if llm_client is not None:
            self.llm_client = llm_client
        else:
            self.llm_client = self._create_llm_client(model=model)

        self.selector = HierarchicalScenarioSelector(
            scene_descriptions_path=str(self.scene_desc_path),
            configs_dir=str(self.configs_dir),
        )
        self.selector.load()

        self.compiler = Spec2YamlCompiler(
            configs_dir=str(self.configs_dir),
            seed=seed,
        )

        self._scene_desc_cache: Optional[List[Dict]] = None
        self._yaml_cache: Dict[str, List[Dict[str, str]]] = {}

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def route(
        self,
        query: str,
        temperature: float = 0.3,
        max_tokens: int = 8192,
    ) -> SmartRouteResult:
        """
        智能路由：自然语言 → 评估已有 YAML → 复用或生成新配置

        Args:
            query: 用户自然语言场景描述
            temperature: LLM 生成温度
            max_tokens: 最大 token 数

        Returns:
            SmartRouteResult
        """
        logger.info(f"SmartRouter | query={query}")

        if self.llm_client is None:
            return SmartRouteResult(
                success=False, action="error", query=query,
                error="LLM 客户端未初始化。请设置 DASHSCOPE_API_KEY 环境变量。",
            )

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(query)

        try:
            logger.info("调用 LLM 进行智能路由 ...")
            response = self.llm_client.chat(
                message=user_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            llm_output = response.content
            logger.debug(f"LLM 原始输出:\n{llm_output}")
        except Exception as e:
            return SmartRouteResult(
                success=False, action="error", query=query,
                error=f"LLM 调用失败: {e}",
            )

        decision, parse_error = self._parse_decision(llm_output)
        if parse_error:
            return SmartRouteResult(
                success=False, action="error", query=query,
                llm_raw_output=llm_output,
                error=f"LLM 输出解析失败: {parse_error}",
            )

        action = decision.get("action", "")
        scene_id = decision.get("scene_id", "")
        confidence = float(decision.get("confidence", 0.5))
        reasoning = decision.get("reasoning", "")

        if action == "use_existing":
            return self._handle_use_existing(
                query, decision, scene_id, confidence, reasoning, llm_output,
            )
        elif action == "generate_new":
            return self._handle_generate_new(
                query, decision, scene_id, confidence, reasoning, llm_output,
            )
        else:
            return SmartRouteResult(
                success=False, action=action, query=query,
                llm_raw_output=llm_output,
                error=f"未知 action: '{action}'，期望 use_existing 或 generate_new",
            )

    # ------------------------------------------------------------------
    # 迭代优化接口
    # ------------------------------------------------------------------

    def generate_with_params(
        self,
        query: str,
        adversarial_params: Optional[Dict[str, Any]] = None,
        scene_id: Optional[str] = None,
        difficulty_level: str = "standard",
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> SmartRouteResult:
        """
        强制 generate_new 模式并注入完整对抗参数。

        迭代优化首轮使用：LLM0 选场景 + 生成 NPC 配置，
        同时将指定 adversarial_params 写入每个 NPC 的 controller_args。

        Args:
            query: 用户自然语言需求
            adversarial_params: 对抗参数字典（为 None 时走默认 adversarial_level 查表）
            scene_id: 强制使用的 scene_id（可选）
            difficulty_level: 初始对抗等级，覆盖 LLM0 自选的等级
            temperature: LLM 温度
            max_tokens: 最大 token 数
        """
        result = self.route(query, temperature=temperature, max_tokens=max_tokens)

        if not result.success:
            return result

        if result.action == "use_existing" and result.scenario_spec is None:
            result = self._promote_existing_to_generate(result, query)
            if not result.success:
                return result

        if scene_id and result.scenario_spec:
            result.scenario_spec.scene_id = scene_id

        if adversarial_params and result.scenario_spec:
            for npc in result.scenario_spec.npcs:
                npc.adversarial_params = adversarial_params
                npc.difficulty_level = difficulty_level
            result = self._recompile(result)

        return result

    def refine(
        self,
        previous_spec: ScenarioSpec,
        updated_params: Dict[str, Any],
        feedback_summary: str = "",
    ) -> SmartRouteResult:
        """
        接收 LLM1 反馈后重新编译 YAML（不再调用 LLM0）。

        Args:
            previous_spec: 上一轮的 ScenarioSpec
            updated_params: LLM1 建议后合并的完整对抗参数
            feedback_summary: 可选的 LLM1 反馈摘要（写入 metadata）
        """
        import copy
        spec = copy.deepcopy(previous_spec)
        for npc in spec.npcs:
            npc.adversarial_params = updated_params
        if feedback_summary:
            spec.metadata["last_feedback"] = feedback_summary

        try:
            compile_result = self.compiler.compile(spec)
        except Exception as e:
            return SmartRouteResult(
                success=False, action="generate_new", query="",
                scene_id=spec.scene_id or "",
                scenario_spec=spec,
                error=f"YAML 重编译失败: {e}",
            )

        yaml_path = None
        if self.auto_save:
            compiled_scene = compile_result.yaml_config.get("scene_name", spec.scene_id or "")
            output_dir = str(self.configs_dir / compiled_scene)
            os.makedirs(output_dir, exist_ok=True)
            yaml_path = os.path.join(output_dir, compile_result.filename)
            compile_result.save(yaml_path)

        return SmartRouteResult(
            success=True, action="generate_new", query="",
            scene_id=compile_result.yaml_config.get("scene_name", spec.scene_id or ""),
            yaml_path=yaml_path,
            yaml_content=compile_result.yaml_string,
            confidence=1.0,
            reasoning="Iterative refinement with updated adversarial params",
            scenario_spec=spec,
            compile_result=compile_result,
            warnings=compile_result.warnings,
        )

    # ------------------------------------------------------------------
    # 迭代优化内部工具
    # ------------------------------------------------------------------

    def _promote_existing_to_generate(
        self, result: SmartRouteResult, query: str,
    ) -> SmartRouteResult:
        """
        将 use_existing 结果升级为可修改的 generate_new 结果。

        解析已有 YAML 的 plan_list，构建 ScenarioSpec，
        保留原始 NPC 坐标到 metadata["raw_plan_list"] 中，
        后续重编译时可精确复用这些坐标。
        """
        if not result.yaml_path:
            return SmartRouteResult(
                success=False, action="error", query=query,
                error="无法将 use_existing 提升为 generate_new：缺少 yaml_path",
            )

        spec = self._parse_yaml_to_spec(result.yaml_path)
        if spec is None:
            return SmartRouteResult(
                success=False, action="error", query=query,
                error=f"解析已有 YAML 失败: {result.yaml_path}",
            )

        result.scenario_spec = spec
        result.action = "generate_new"
        logger.info(
            f"use_existing → generate_new: 从 YAML 解析出 {len(spec.npcs)} 个 NPC "
            f"(scene={spec.scene_id})"
        )
        return result

    @staticmethod
    def _parse_yaml_to_spec(yaml_path: str) -> Optional[ScenarioSpec]:
        """
        将已有的 YAML 配置文件反向解析为 ScenarioSpec。

        核心逻辑：
        - 从 plan_list 提取每个 NPC 的 (a,b,yaw,speed,controller_args)
        - 根据 (a,b) 反推 direction / lane
        - 将原始 plan_list 完整保存在 metadata["raw_plan_list"]，
          编译器检测到此字段时直接复用坐标，不重新计算
        """
        from .scenario_spec import NpcSpec, SpawnRelation, SpawnParams, TriggerSpec

        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"YAML 加载失败 {yaml_path}: {e}")
            return None

        if not config or "plan_list" not in config:
            return None

        scene_id = config.get("scene_name", "")
        plan_list = config.get("plan_list", [])
        npcs: List["NpcSpec"] = []

        for entry in plan_list:
            if not isinstance(entry, list) or len(entry) < 8:
                continue

            a, b, height, yaw = entry[0], entry[1], entry[2], entry[3]
            speed = entry[4] if len(entry) > 4 else 2
            car_model = str(entry[5]) if len(entry) > 5 else None
            controller = entry[6] if len(entry) > 6 else "AdversarialController"
            ctrl_args = entry[7] if len(entry) > 7 and isinstance(entry[7], dict) else {}

            direction = _classify_direction_from_ab(a, b)
            lane = _classify_lane_from_a(a)

            dist = (a ** 2 + b ** 2) ** 0.5
            dist_lo = max(1.0, dist - 3.0)
            dist_hi = dist + 3.0
            spd_lo = max(0.5, speed - 1.0)
            spd_hi = speed + 1.0

            difficulty = ctrl_args.get("adversarial_level", "standard")
            trigger_type = ctrl_args.get("trigger_type", "immediate")
            trigger_value = ctrl_args.get("trigger_value", 0)

            npc = NpcSpec(
                spawn_relation=SpawnRelation(direction=direction, lane=lane),
                spawn_params=SpawnParams(
                    distance=[round(dist_lo, 1), round(dist_hi, 1)],
                    speed=[round(spd_lo, 1), round(spd_hi, 1)],
                    lateral_offset=None,
                ),
                behavior_class="cutin",
                difficulty_level=difficulty,
                controller=controller,
                car_model=car_model,
                trigger=TriggerSpec(type=trigger_type, value=trigger_value),
                adversarial_params=None,
            )
            npcs.append(npc)

        if not npcs:
            return None

        spec = ScenarioSpec(
            scene_id=scene_id,
            description=config.get("description", ""),
            npcs=npcs,
            metadata={
                "raw_plan_list": plan_list,
                "source_yaml": yaml_path,
            },
        )
        return spec

    def _recompile(self, result: SmartRouteResult) -> SmartRouteResult:
        """用当前 scenario_spec 重新编译 YAML。"""
        spec = result.scenario_spec
        try:
            compile_result = self.compiler.compile(spec)
        except Exception as e:
            result.success = False
            result.error = f"重编译失败: {e}"
            return result

        yaml_path = None
        if self.auto_save:
            compiled_scene = compile_result.yaml_config.get("scene_name", spec.scene_id or "")
            output_dir = str(self.configs_dir / compiled_scene)
            os.makedirs(output_dir, exist_ok=True)
            yaml_path = os.path.join(output_dir, compile_result.filename)
            compile_result.save(yaml_path)

        result.yaml_path = yaml_path
        result.yaml_content = compile_result.yaml_string
        result.compile_result = compile_result
        result.warnings = compile_result.warnings
        result.action = "generate_new"
        return result

    # ------------------------------------------------------------------
    # 决策执行
    # ------------------------------------------------------------------

    def _handle_use_existing(
        self, query, decision, scene_id, confidence, reasoning, llm_output,
    ) -> SmartRouteResult:
        config_file = decision.get("config_file", "")
        yaml_path = self._find_yaml_file(scene_id, config_file)

        if not yaml_path:
            logger.warning(
                f"LLM 选择的 {config_file} 在 {scene_id} 下不存在，降级搜索"
            )
            yaml_path = self._fallback_find(scene_id)
            if yaml_path:
                reasoning += f"（原选文件不存在，降级使用 {Path(yaml_path).name}）"
            else:
                return SmartRouteResult(
                    success=False, action="use_existing", query=query,
                    scene_id=scene_id, confidence=confidence,
                    reasoning=reasoning, llm_raw_output=llm_output,
                    error=f"配置文件 '{config_file}' 在 {scene_id} 目录下不存在",
                    warnings=["LLM 选择了不存在的文件，建议重试或使用 generate 模式"],
                )

        yaml_content = ""
        try:
            yaml_content = Path(yaml_path).read_text(encoding="utf-8")
        except Exception:
            pass

        return SmartRouteResult(
            success=True, action="use_existing", query=query,
            scene_id=scene_id, yaml_path=yaml_path, yaml_content=yaml_content,
            confidence=confidence, reasoning=reasoning,
            llm_raw_output=llm_output,
        )

    def _handle_generate_new(
        self, query, decision, scene_id, confidence, reasoning, llm_output,
    ) -> SmartRouteResult:
        spec_dict = decision.get("spec")
        if not spec_dict:
            return SmartRouteResult(
                success=False, action="generate_new", query=query,
                scene_id=scene_id, confidence=confidence,
                reasoning=reasoning, llm_raw_output=llm_output,
                error="LLM 选择了 generate_new 但未提供 spec JSON",
            )

        try:
            spec = ScenarioSpec.from_dict(spec_dict)
        except Exception as e:
            return SmartRouteResult(
                success=False, action="generate_new", query=query,
                scene_id=scene_id, confidence=confidence,
                reasoning=reasoning, llm_raw_output=llm_output,
                error=f"ScenarioSpec 验证失败: {e}",
            )

        try:
            compile_result = self.compiler.compile(spec)
        except Exception as e:
            return SmartRouteResult(
                success=False, action="generate_new", query=query,
                scene_id=scene_id, scenario_spec=spec,
                confidence=confidence, reasoning=reasoning,
                llm_raw_output=llm_output,
                error=f"YAML 编译失败: {e}",
            )

        yaml_path = None
        if self.auto_save:
            compiled_scene = compile_result.yaml_config.get("scene_name", scene_id)
            output_dir = str(self.configs_dir / compiled_scene)
            os.makedirs(output_dir, exist_ok=True)
            yaml_path = os.path.join(output_dir, compile_result.filename)
            compile_result.save(yaml_path)

        return SmartRouteResult(
            success=True, action="generate_new", query=query,
            scene_id=compile_result.yaml_config.get("scene_name", scene_id),
            yaml_path=yaml_path,
            yaml_content=compile_result.yaml_string,
            confidence=confidence, reasoning=reasoning,
            scenario_spec=spec, compile_result=compile_result,
            llm_raw_output=llm_output,
            warnings=compile_result.warnings,
        )

    # ------------------------------------------------------------------
    # Prompt 构建
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        parts = [
            SMART_ROUTING_INSTRUCTIONS,
            YAML_FORMAT_GUIDE,
            get_llm_system_prompt(),
        ]
        return "\n\n".join(parts)

    def _build_user_prompt(self, query: str) -> str:
        parts = []

        scene_knowledge = self._build_scene_knowledge()
        if scene_knowledge:
            parts.append(scene_knowledge)

        yaml_section = self._build_candidate_yamls(query)
        if yaml_section:
            parts.append(yaml_section)

        parts.append(self._build_spec_examples())

        parts.append(
            f"## 用户场景需求\n\n{query}\n\n"
            f"## 请求\n\n"
            f"1. 从上面的场景列表选择最合适的 scene_id\n"
            f"2. 查看该场景下的【已有 YAML 配置】，判断是否有满足需求的\n"
            f"3. 满足 → action=use_existing，不满足 → action=generate_new 并给出 spec\n"
            f"4. 输出合法的 JSON（用 ```json 包裹）\n"
        )

        return "\n\n".join(parts)

    def _build_scene_knowledge(self) -> str:
        descs = self._load_scene_descriptions()
        if not descs:
            return ""

        available_scenes: set = set()
        if self.configs_dir.exists():
            for d in self.configs_dir.iterdir():
                if d.is_dir():
                    available_scenes.add(d.name)

        desc_map = {s["scene_id"]: s for s in descs}

        lines = [
            "## 可用场景列表\n",
            "标记 [有配置] 的场景在 configs/raw 下有已训练的静态场景文件夹。",
            "**hdscore** 是 Ego 在 log_replay（无对抗NPC）下的驾驶总分，越高代表 Ego 驾驶越好。",
            "多个场景满足需求时，**优先选 hdscore 更高的场景**（对抗测试价值更大）。\n",
        ]

        for sid in sorted(available_scenes):
            scene = desc_map.get(sid, {})
            hd = scene.get("log_replay_hdscore") or {}
            hd_max = hd.get("max")
            hd_tag = f" | hdscore(max={hd_max:.2f})" if hd_max is not None else ""
            lines.append(f"### {sid} [有配置]{hd_tag}")

            traj = scene.get("ego_trajectory", {})
            if traj:
                lines.append(
                    f"- 主车实际轨迹: {traj.get('overall_trajectory', '未知')}"
                    f" | {traj.get('initial_25pct', '')}"
                    f" | 总距离{traj.get('total_distance_m', '?')}m"
                    f" | {traj.get('speed_class', '')}({traj.get('avg_speed_ms', '?')}m/s)"
                )
            else:
                ego = scene.get("ego_behavior", {})
                lines.append(f"- 主车行为: {ego.get('maneuver', '未知')}")

            inters = scene.get("intersections", {})
            if inters:
                lines.append(
                    f"- 路口: {', '.join(f'{k}x{v}' for k, v in inters.items())}"
                )
            facs = scene.get("traffic_facilities", {})
            fac_parts = []
            if facs.get("traffic_lights", 0):
                fac_parts.append(f"红绿灯x{facs['traffic_lights']}")
            if facs.get("ped_crossings", 0):
                fac_parts.append(f"人行横道x{facs['ped_crossings']}")
            if fac_parts:
                lines.append(f"- 设施: {', '.join(fac_parts)}")
            if hd_max is not None:
                hd_detail = (
                    f"uniad={hd.get('uniad', 'N/A')}, "
                    f"vad={hd.get('vad', 'N/A')}, "
                    f"ltf={hd.get('ltf', 'N/A')}"
                )
                lines.append(f"- hdscore: {hd_detail}")
            lines.append(
                f"- 描述: {scene.get('original_description', '')}"
            )
            lines.append("")

        other_scenes_with_baseline = [
            s for s in descs
            if s["scene_id"] not in available_scenes
            and s.get("log_replay_hdscore") is not None
        ]
        other_scenes_with_baseline.sort(
            key=lambda s: (s.get("log_replay_hdscore") or {}).get("max", 0),
            reverse=True,
        )

        MAX_EXTRA = 15
        if other_scenes_with_baseline:
            lines.append("### 其他可用场景（有 log_replay 基线，按 hdscore 降序，仅展示 top-15）\n")
            lines.append("| scene_id | 实际轨迹 | 前25% | 路口 | hdscore(max) | 描述 |")
            lines.append("|----------|---------|------|------|:------------:|------|")
            for scene in other_scenes_with_baseline[:MAX_EXTRA]:
                sid = scene["scene_id"]
                traj = scene.get("ego_trajectory", {})
                traj_str = traj.get("overall_trajectory", "") if traj else ""
                if not traj_str:
                    traj_str = scene.get("ego_behavior", {}).get("maneuver", "")
                init_25 = traj.get("initial_25pct", "") if traj else ""
                inters_str = (
                    ", ".join(scene.get("intersections", {}).keys()) or "无"
                )
                hd = scene.get("log_replay_hdscore") or {}
                hd_max = hd.get("max", 0)
                desc = scene.get("original_description", "")[:35]
                lines.append(
                    f"| {sid} | {traj_str} | {init_25} | {inters_str} | {hd_max:.3f} | {desc} |"
                )
            if len(other_scenes_with_baseline) > MAX_EXTRA:
                lines.append(
                    f"\n（共 {len(other_scenes_with_baseline)} 个有基线场景，仅展示 top-{MAX_EXTRA}）"
                )
            lines.append("")

        return "\n".join(lines)

    def _build_candidate_yamls(self, query: str) -> str:
        """构建候选场景的 YAML 原文。候选排序后展示全部已有 YAML 供 LLM 评估。"""
        candidates = self.selector.select_scene(query)
        candidate_ids = [s.scene_id for s, _ in candidates[:3]]

        if self.configs_dir.exists():
            for d in sorted(self.configs_dir.iterdir()):
                if d.is_dir() and d.name not in candidate_ids:
                    candidate_ids.append(d.name)

        all_yamls: List[Dict[str, str]] = []
        seen: set = set()
        for scene_id in candidate_ids:
            for ex in self._load_yaml_examples(scene_id):
                if ex["filename"] not in seen:
                    all_yamls.append(ex)
                    seen.add(ex["filename"])

        if not all_yamls:
            return ""

        lines = [
            "## 已有 YAML 配置（完整内容）\n",
            "以下是 configs/raw 各场景目录下的全部 YAML 文件。",
            "请仔细阅读每个文件的 plan_list 和参数，判断是否有满足用户需求的配置。\n",
        ]

        MAX_YAMLS = 12
        for i, ex in enumerate(all_yamls[:MAX_YAMLS], 1):
            lines.append(f"### [{ex['scene_id']}] {ex['filename']}")
            lines.append(f"```yaml\n{ex['content'].strip()}\n```\n")

        if len(all_yamls) > MAX_YAMLS:
            lines.append(
                f"（共 {len(all_yamls)} 个 YAML，仅展示前 {MAX_YAMLS} 个）\n"
            )

        return "\n".join(lines)

    def _build_spec_examples(self) -> str:
        lines = [
            "## ScenarioSpec JSON 示例（generate_new 时参考）\n",
        ]
        for name in ("front_brake", "front_rear_pincer"):
            spec_dict = EXAMPLE_SPECS.get(name)
            if spec_dict:
                lines.append(f"### {name}")
                lines.append(
                    f"```json\n"
                    f"{json.dumps(spec_dict, indent=2, ensure_ascii=False)}\n"
                    f"```\n"
                )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 解析
    # ------------------------------------------------------------------

    def _parse_decision(self, llm_output: str) -> tuple:
        """从 LLM 输出中提取决策 JSON"""
        json_str = None

        json_match = re.search(
            r"```json\s*\n?(.*?)\n?\s*```", llm_output, re.DOTALL
        )
        if json_match:
            json_str = json_match.group(1).strip()
        else:
            brace_start = llm_output.find("{")
            brace_end = llm_output.rfind("}")
            if brace_start >= 0 and brace_end > brace_start:
                json_str = llm_output[brace_start : brace_end + 1]

        if not json_str:
            return None, "LLM 输出中未找到 JSON"

        try:
            decision = json.loads(json_str)
        except json.JSONDecodeError as e:
            return None, f"JSON 解析错误: {e}\n原始内容:\n{json_str[:500]}"

        if "action" not in decision:
            return None, "JSON 中缺少 'action' 字段"

        return decision, None

    # ------------------------------------------------------------------
    # 文件操作
    # ------------------------------------------------------------------

    def _find_yaml_file(
        self, scene_id: str, config_file: str
    ) -> Optional[str]:
        scene_dir = self.configs_dir / scene_id
        if not scene_dir.exists():
            return None

        exact = scene_dir / config_file
        if exact.exists():
            return str(exact)

        if not config_file.endswith(".yaml"):
            with_ext = scene_dir / (config_file + ".yaml")
            if with_ext.exists():
                return str(with_ext)

        for f in scene_dir.glob("*.yaml"):
            if config_file.replace(".yaml", "") in f.stem:
                return str(f)

        return None

    def _fallback_find(self, scene_id: str) -> Optional[str]:
        """降级：返回该场景目录下的第一个 YAML"""
        scene_dir = self.configs_dir / scene_id
        if not scene_dir.exists():
            return None
        yamls = sorted(scene_dir.glob("*.yaml"))
        return str(yamls[0]) if yamls else None

    def _load_yaml_examples(
        self, scene_id: str
    ) -> List[Dict[str, str]]:
        if scene_id in self._yaml_cache:
            return self._yaml_cache[scene_id]

        scene_dir = self.configs_dir / scene_id
        if not scene_dir.exists():
            self._yaml_cache[scene_id] = []
            return []

        examples: List[Dict[str, str]] = []
        for yaml_file in sorted(scene_dir.glob("*.yaml")):
            try:
                content = yaml_file.read_text(encoding="utf-8")
                examples.append(
                    {
                        "filename": yaml_file.name,
                        "scene_id": scene_id,
                        "content": content,
                    }
                )
            except Exception as e:
                logger.warning(f"读取 {yaml_file} 失败: {e}")

        self._yaml_cache[scene_id] = examples
        return examples

    def _load_scene_descriptions(self) -> List[Dict]:
        if self._scene_desc_cache is not None:
            return self._scene_desc_cache

        if not self.scene_desc_path.exists():
            logger.warning(f"场景描述文件不存在: {self.scene_desc_path}")
            self._scene_desc_cache = []
            return []

        with open(self.scene_desc_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._scene_desc_cache = data
        return data

    @staticmethod
    def _create_llm_client(model: Optional[str] = None):
        try:
            from .llm_client import QwenClient
            return QwenClient.create_from_env(model=model)
        except Exception as e:
            logger.warning(f"LLM 客户端创建失败: {e}")
            return None


# ============================================================================
# 便捷函数
# ============================================================================

def smart_route(
    query: str,
    auto_save: bool = True,
    temperature: float = 0.3,
    seed: Optional[int] = None,
) -> SmartRouteResult:
    """
    一键智能路由：评估已有 YAML → 复用或生成新配置

    Args:
        query: 自然语言场景描述
        auto_save: 生成新配置时是否自动保存
        temperature: LLM 温度
        seed: 随机种子

    Returns:
        SmartRouteResult
    """
    router = SmartScenarioRouter(auto_save=auto_save, seed=seed)
    return router.route(query, temperature=temperature)


# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="SmartScenarioRouter - 智能场景路由",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  python -m workdir.llm_scenario_selector.smart_router \\
      "T型路口，前方NPC急刹，后方NPC高速追赶"

  python -m workdir.llm_scenario_selector.smart_router \\
      --preview "左转路口，侧方车辆别车"
        """,
    )
    parser.add_argument("query", nargs="?", help="自然语言场景描述")
    parser.add_argument(
        "--preview", action="store_true", help="预览模式（不保存）"
    )
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(name)s - %(levelname)s - %(message)s",
        )
    else:
        logging.basicConfig(level=logging.WARNING)

    if not args.query:
        parser.print_help()
        print("\n请提供场景描述。")
        return

    print(f"\n场景描述: {args.query}")
    print("=" * 60)

    router = SmartScenarioRouter(
        auto_save=not args.preview, seed=args.seed
    )
    result = router.route(args.query, temperature=args.temperature)

    if not result.success:
        print(f"\n路由失败: {result.error}")
        if result.llm_raw_output:
            print(f"\nLLM 原始输出:\n{result.llm_raw_output[:800]}")
        return

    print(f"\n决策: {result.action}")
    print(f"场景: {result.scene_id}")
    print(f"置信度: {result.confidence:.2f}")
    print(f"理由: {result.reasoning}")

    if result.action == "use_existing":
        print(f"\n复用已有配置: {result.yaml_path}")
    elif result.action == "generate_new":
        if result.scenario_spec:
            spec = result.scenario_spec
            print(f"\nNPC 配置 ({len(spec.npcs)} 辆):")
            for i, npc in enumerate(spec.npcs):
                sr = npc.spawn_relation
                print(
                    f"  NPC[{i}]: {sr.direction}/{sr.lane} | "
                    f"行为={npc.behavior_class} | 难度={npc.difficulty_level}"
                )
        print(f"\n--- 生成的 YAML ---\n{result.yaml_content}")
        if result.yaml_path:
            print(f"已保存: {result.yaml_path}")

    if result.warnings:
        print(f"\n警告:")
        for w in result.warnings:
            print(f"  - {w}")


if __name__ == "__main__":
    main()
