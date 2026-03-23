# -*- coding: utf-8 -*-
"""
scenario_generator.py - LLM 驱动的对抗场景配置生成器

完整链路:
  自然语言描述
    → LLM 理解需求
    → 选择静态场景
    → 参考该场景已有 YAML 示例
    → 生成 ScenarioSpec JSON
    → 编译为可运行 YAML
    → 保存到 configs/raw/{scene_id}/ 目录

用法:
    # Python API
    from workdir.llm_scenario_selector import ScenarioGenerator
    gen = ScenarioGenerator()   # 自动加载 LLM 客户端
    result = gen.generate("T型路口，前方车辆急刹，后方车辆追赶")
    print(result.yaml_path)     # 生成的 YAML 路径

    # CLI
    python -m workdir.llm_scenario_selector.scenario_generator \
        "前后两辆NPC，前方急刹，后方激进追赶"
"""

import json
import logging
import os
import re
import sys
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
# 生成结果
# ============================================================================

@dataclass
class GenerationResult:
    """场景生成的完整结果"""
    success: bool
    query: str                                  # 原始自然语言描述
    scene_id: str = ""                          # 选中的静态场景
    scenario_spec: Optional[ScenarioSpec] = None  # LLM 生成的 ScenarioSpec
    compile_result: Optional[CompileResult] = None  # 编译结果
    yaml_path: Optional[str] = None             # 生成的 YAML 文件路径
    yaml_content: str = ""                      # YAML 文件内容
    reasoning: str = ""                         # LLM 推理说明
    llm_raw_output: str = ""                    # LLM 原始输出（调试用）
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "query": self.query,
            "scene_id": self.scene_id,
            "yaml_path": self.yaml_path,
            "reasoning": self.reasoning,
            "warnings": self.warnings,
            "error": self.error,
            "scenario_spec": self.scenario_spec.to_dict() if self.scenario_spec else None,
        }


# ============================================================================
# 场景生成器
# ============================================================================

class ScenarioGenerator:
    """
    LLM 驱动的对抗场景配置生成器

    核心能力:
      1. 读取场景库中的静态场景描述 + 已有 YAML 示例
      2. 把上述知识注入 LLM System Prompt
      3. LLM 根据用户自然语言描述生成 ScenarioSpec JSON
      4. 编译器把 ScenarioSpec 转为可直接运行的 YAML
    """

    def __init__(
        self,
        llm_client=None,
        scene_descriptions_path: Optional[str] = None,
        configs_dir: Optional[str] = None,
        project_root: Optional[str] = None,
        auto_save: bool = True,
        seed: Optional[int] = None,
    ):
        """
        Args:
            llm_client: QwenClient 实例。传 None 时自动从环境变量创建。
            scene_descriptions_path: 场景描述 JSON 路径
            configs_dir: YAML 配置文件根目录
            project_root: 项目根目录
            auto_save: 编译后是否自动保存 YAML
            seed: 随机种子
        """
        self.project_root = Path(project_root or PROJECT_ROOT)
        self.configs_dir = Path(
            configs_dir or self.project_root / "workdir" / "configs" / "raw"
        )
        self.scene_desc_path = Path(
            scene_descriptions_path
            or self.project_root / "workdir" / "scene_detailed_descriptions.json"
        )
        self.auto_save = auto_save

        # LLM 客户端
        if llm_client is not None:
            self.llm_client = llm_client
        else:
            self.llm_client = self._create_llm_client()

        # 场景选择器（关键词预筛选）
        self.selector = HierarchicalScenarioSelector(
            scene_descriptions_path=str(self.scene_desc_path),
            configs_dir=str(self.configs_dir),
        )
        self.selector.load()

        # 编译器
        self.compiler = Spec2YamlCompiler(
            configs_dir=str(self.configs_dir),
            seed=seed,
        )

        # 缓存
        self._scene_descriptions_cache: Optional[List[Dict]] = None
        self._yaml_examples_cache: Dict[str, List[Dict[str, str]]] = {}

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def generate(
        self,
        query: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> GenerationResult:
        """
        端到端生成：自然语言 → YAML 配置

        Args:
            query: 用户自然语言场景描述
            temperature: LLM 生成温度
            max_tokens: 最大 token 数

        Returns:
            GenerationResult
        """
        logger.info(f"开始生成场景配置 | query={query}")

        if self.llm_client is None:
            return GenerationResult(
                success=False, query=query,
                error="LLM 客户端未初始化。请设置 DASHSCOPE_API_KEY 环境变量。"
            )

        # Step 1: 构建 LLM 提示词（含场景知识库 + YAML 示例）
        system_prompt = self._build_system_prompt(query)
        user_prompt = self._build_user_prompt(query)

        # Step 2: 调用 LLM
        try:
            logger.info("调用 LLM 生成 ScenarioSpec ...")
            response = self.llm_client.chat(
                message=user_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            llm_output = response.content
            logger.debug(f"LLM 原始输出:\n{llm_output}")
        except Exception as e:
            return GenerationResult(
                success=False, query=query,
                error=f"LLM 调用失败: {e}"
            )

        # Step 3: 解析 ScenarioSpec JSON
        spec, reasoning, parse_error = self._parse_llm_output(llm_output)
        if parse_error:
            return GenerationResult(
                success=False, query=query,
                llm_raw_output=llm_output,
                error=f"ScenarioSpec 解析失败: {parse_error}"
            )

        # Step 4: 编译 → YAML
        try:
            compile_result = self.compiler.compile(spec)
        except Exception as e:
            return GenerationResult(
                success=False, query=query,
                scenario_spec=spec,
                reasoning=reasoning,
                llm_raw_output=llm_output,
                error=f"YAML 编译失败: {e}"
            )

        # Step 5: 保存
        yaml_path = None
        if self.auto_save:
            scene_id = compile_result.yaml_config["scene_name"]
            output_dir = str(self.configs_dir / scene_id)
            os.makedirs(output_dir, exist_ok=True)
            yaml_path = os.path.join(output_dir, compile_result.filename)
            compile_result.save(yaml_path)

        return GenerationResult(
            success=True,
            query=query,
            scene_id=compile_result.yaml_config["scene_name"],
            scenario_spec=spec,
            compile_result=compile_result,
            yaml_path=yaml_path,
            yaml_content=compile_result.yaml_string,
            reasoning=reasoning,
            llm_raw_output=llm_output,
            warnings=compile_result.warnings,
        )

    def generate_spec_only(
        self,
        query: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> GenerationResult:
        """只生成 ScenarioSpec（不编译），用于预览和调试"""
        if self.llm_client is None:
            return GenerationResult(
                success=False, query=query,
                error="LLM 客户端未初始化。"
            )

        system_prompt = self._build_system_prompt(query)
        user_prompt = self._build_user_prompt(query)

        try:
            response = self.llm_client.chat(
                message=user_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            llm_output = response.content
        except Exception as e:
            return GenerationResult(
                success=False, query=query,
                error=f"LLM 调用失败: {e}"
            )

        spec, reasoning, parse_error = self._parse_llm_output(llm_output)
        if parse_error:
            return GenerationResult(
                success=False, query=query,
                llm_raw_output=llm_output,
                error=f"解析失败: {parse_error}"
            )

        return GenerationResult(
            success=True,
            query=query,
            scene_id=spec.scene_id or "",
            scenario_spec=spec,
            reasoning=reasoning,
            llm_raw_output=llm_output,
        )

    # ------------------------------------------------------------------
    # 提示词构建
    # ------------------------------------------------------------------

    def _build_system_prompt(self, query: str) -> str:
        """
        构建完整的系统提示词:
          1. ScenarioSpec 格式规范（来自 scenario_spec.py）
          2. 场景库描述
          3. 现有 YAML 示例
        """
        parts = [get_llm_system_prompt()]

        # 场景知识库
        scene_knowledge = self._build_scene_knowledge()
        if scene_knowledge:
            parts.append(scene_knowledge)

        # YAML 示例（让 LLM 学习参数范围和格式）
        yaml_examples = self._build_yaml_examples(query)
        if yaml_examples:
            parts.append(yaml_examples)

        # ScenarioSpec 示例
        parts.append(self._build_spec_examples())

        return "\n\n".join(parts)

    def _build_user_prompt(self, query: str) -> str:
        """构建用户提示词"""
        return (
            f"请根据以下场景需求，生成一个 ScenarioSpec JSON。\n\n"
            f"## 场景需求\n\n{query}\n\n"
            f"## 要求\n\n"
            f"1. 从上面的【可用场景列表】中选择最合适的 scene_id\n"
            f"2. 参考上面的【YAML 配置示例】理解参数范围\n"
            f"3. 根据需求配置 NPC 的位置、行为、难度\n"
            f"4. 输出合法的 ScenarioSpec JSON（用 ```json 包裹）\n"
            f"5. 在 JSON 外简要说明你的配置理由（reasoning）\n"
        )

    def _build_scene_knowledge(self) -> str:
        """
        构建场景知识库（精简版）。

        策略：
          1. 优先展示有配置文件的场景（详细信息）
          2. 附加一批候选场景（摘要）用于拓展选择范围
          3. 控制总量，避免 prompt 过长
        """
        descs = self._load_scene_descriptions()
        if not descs:
            return ""

        available_scenes = set()
        for d in self.configs_dir.iterdir():
            if d.is_dir():
                available_scenes.add(d.name)

        desc_map = {s["scene_id"]: s for s in descs}

        lines = [
            "## 可用场景列表\n",
            "请优先选择 [有配置] 的场景。也可选择其他场景（编译器会自动使用默认参数）。\n",
        ]

        # 第一部分：有配置的场景（详细）
        for sid in sorted(available_scenes):
            scene = desc_map.get(sid, {})
            lines.append(f"### {sid} [有配置]")
            lines.append(f"- 主车行为: {scene.get('ego_behavior', {}).get('maneuver', '未知')}")
            inters = scene.get("intersections", {})
            if inters:
                lines.append(f"- 路口: {', '.join(f'{k}×{v}' for k, v in inters.items())}")
            facs = scene.get("traffic_facilities", {})
            fac_parts = []
            if facs.get("traffic_lights", 0):
                fac_parts.append(f"红绿灯×{facs['traffic_lights']}")
            if facs.get("ped_crossings", 0):
                fac_parts.append(f"人行横道×{facs['ped_crossings']}")
            if fac_parts:
                lines.append(f"- 设施: {', '.join(fac_parts)}")
            lines.append(f"- 描述: {scene.get('original_description', '')}")
            lines.append("")

        # 第二部分：其他场景（摘要表格，最多展示 30 条）
        MAX_EXTRA = 30
        other_scenes = [s for s in descs if s["scene_id"] not in available_scenes]
        if other_scenes:
            lines.append("### 其他可用场景（摘要）\n")
            lines.append("| scene_id | 主车行为 | 路口 | 描述 |")
            lines.append("|----------|---------|------|------|")
            for scene in other_scenes[:MAX_EXTRA]:
                sid = scene["scene_id"]
                maneuver = scene.get("ego_behavior", {}).get("maneuver", "")
                inters = ", ".join(scene.get("intersections", {}).keys()) or "无"
                desc = scene.get("original_description", "")[:40]
                lines.append(f"| {sid} | {maneuver} | {inters} | {desc} |")
            if len(other_scenes) > MAX_EXTRA:
                lines.append(f"\n（共 {len(other_scenes)} 个场景，仅展示前 {MAX_EXTRA} 个）")
            lines.append("")

        return "\n".join(lines)

    def _build_yaml_examples(self, query: str) -> str:
        """
        构建 YAML 示例文本。

        策略:
          1. 用关键词预筛选出候选场景
          2. 从候选场景目录中读取 YAML 示例
          3. 附加所有可用场景目录的 YAML 示例
        """
        # 收集 YAML 示例
        all_examples: List[Dict[str, str]] = []
        seen_files = set()

        # 先从候选场景收集
        candidates = self.selector.select_scene(query)
        candidate_ids = [s.scene_id for s, _ in candidates[:3]]

        for scene_id in candidate_ids:
            for ex in self._load_yaml_examples(scene_id):
                if ex["filename"] not in seen_files:
                    all_examples.append(ex)
                    seen_files.add(ex["filename"])

        # 补充其他场景
        for d in sorted(self.configs_dir.iterdir()):
            if d.is_dir() and d.name not in candidate_ids:
                for ex in self._load_yaml_examples(d.name):
                    if ex["filename"] not in seen_files:
                        all_examples.append(ex)
                        seen_files.add(ex["filename"])

        if not all_examples:
            return ""

        # 限制数量避免 prompt 过长
        max_examples = 5
        examples_to_show = all_examples[:max_examples]

        lines = [
            "## YAML 配置示例\n",
            "以下是真实的 YAML 配置文件。请学习理解其格式和参数含义。\n",
            "### plan_list 中每个 NPC 的格式:\n",
            "```",
            "[a, b, height, yaw, speed, car_model, controller, controller_args]",
            "```\n",
            "| 字段 | 说明 | 示例值 |",
            "|------|------|--------|",
            "| a | 横向偏移 (正=右, 负=左) | -1.22, 0.30, -6.36 |",
            "| b | 纵向偏移 (正=前方, 负=后方) | 10.50, -8.00, 15.00 |",
            "| height | 车辆高度偏移 | -0.30 |",
            "| yaw | 初始朝向角 (rad) | 0.0, -0.0008 |",
            "| speed | 初始速度 (m/s) | 2, 3, 5 |",
            "| car_model | 3DRealCar 模型ID | \"2024_07_05_16_10_02\" |",
            "| controller | 控制器类型 | AdversarialController / IDM |",
            "| controller_args | 控制器参数 | {initial_speed: 3, adversarial_level: aggressive} |",
            "",
        ]

        for i, ex in enumerate(examples_to_show, 1):
            lines.append(f"### 示例 {i}: {ex['filename']}")
            lines.append(f"```yaml\n{ex['content']}\n```\n")

        return "\n".join(lines)

    def _build_spec_examples(self) -> str:
        """构建 ScenarioSpec JSON 示例"""
        lines = [
            "## ScenarioSpec JSON 示例\n",
            "以下是合法的 ScenarioSpec JSON 输出格式。你的输出必须与此格式一致。\n",
        ]

        examples_to_show = ["front_brake", "front_rear_pincer"]
        for name in examples_to_show:
            spec_dict = EXAMPLE_SPECS.get(name, {})
            if spec_dict:
                lines.append(f"### {name}")
                lines.append(f"```json\n{json.dumps(spec_dict, indent=2, ensure_ascii=False)}\n```\n")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # LLM 输出解析
    # ------------------------------------------------------------------

    def _parse_llm_output(
        self, llm_output: str
    ) -> tuple:
        """
        解析 LLM 输出，提取 ScenarioSpec JSON + reasoning

        Returns:
            (ScenarioSpec | None, reasoning: str, error: str | None)
        """
        reasoning = ""
        json_str = None

        # 提取 ```json ... ``` 块
        json_match = re.search(
            r"```json\s*\n?(.*?)\n?\s*```", llm_output, re.DOTALL
        )
        if json_match:
            json_str = json_match.group(1).strip()
            # reasoning = JSON 块之外的文本
            reasoning = (
                llm_output[: json_match.start()].strip()
                + " "
                + llm_output[json_match.end() :].strip()
            ).strip()
        else:
            # 尝试找裸 JSON
            brace_start = llm_output.find("{")
            brace_end = llm_output.rfind("}")
            if brace_start >= 0 and brace_end > brace_start:
                json_str = llm_output[brace_start : brace_end + 1]
                reasoning = (
                    llm_output[:brace_start].strip()
                    + " "
                    + llm_output[brace_end + 1 :].strip()
                ).strip()

        if not json_str:
            return None, reasoning, "LLM 输出中未找到 JSON"

        # 解析 JSON
        try:
            spec_dict = json.loads(json_str)
        except json.JSONDecodeError as e:
            return None, reasoning, f"JSON 解析错误: {e}\n原始内容:\n{json_str[:500]}"

        # 构建 ScenarioSpec
        try:
            spec = ScenarioSpec.from_dict(spec_dict)
        except Exception as e:
            return None, reasoning, f"ScenarioSpec 验证失败: {e}"

        return spec, reasoning, None

    # ------------------------------------------------------------------
    # 数据加载
    # ------------------------------------------------------------------

    def _load_scene_descriptions(self) -> List[Dict]:
        """加载场景描述 JSON（带缓存）"""
        if self._scene_descriptions_cache is not None:
            return self._scene_descriptions_cache

        if not self.scene_desc_path.exists():
            logger.warning(f"场景描述文件不存在: {self.scene_desc_path}")
            self._scene_descriptions_cache = []
            return []

        with open(self.scene_desc_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._scene_descriptions_cache = data
        return data

    def _load_yaml_examples(self, scene_id: str) -> List[Dict[str, str]]:
        """加载指定场景下的 YAML 示例文件（带缓存）"""
        if scene_id in self._yaml_examples_cache:
            return self._yaml_examples_cache[scene_id]

        scene_dir = self.configs_dir / scene_id
        if not scene_dir.exists():
            self._yaml_examples_cache[scene_id] = []
            return []

        examples: List[Dict[str, str]] = []
        for yaml_file in sorted(scene_dir.glob("*.yaml")):
            try:
                content = yaml_file.read_text(encoding="utf-8")
                examples.append({
                    "filename": yaml_file.name,
                    "scene_id": scene_id,
                    "content": content,
                })
            except Exception as e:
                logger.warning(f"读取 {yaml_file} 失败: {e}")

        self._yaml_examples_cache[scene_id] = examples
        return examples

    # ------------------------------------------------------------------
    # LLM 客户端
    # ------------------------------------------------------------------

    @staticmethod
    def _create_llm_client():
        """从环境变量自动创建 LLM 客户端"""
        try:
            from .llm_client import QwenClient
            return QwenClient.create_from_env()
        except Exception as e:
            logger.warning(f"LLM 客户端创建失败: {e}")
            return None


# ============================================================================
# 便捷函数
# ============================================================================

def generate_scenario(
    query: str,
    auto_save: bool = True,
    temperature: float = 0.3,
    seed: Optional[int] = None,
) -> GenerationResult:
    """
    一键生成对抗场景配置

    Args:
        query: 自然语言场景描述
        auto_save: 是否自动保存 YAML
        temperature: LLM 温度
        seed: 随机种子

    Returns:
        GenerationResult

    示例:
        result = generate_scenario("T型路口，前方NPC急刹，后方NPC追赶")
        if result.success:
            print(f"YAML 已生成: {result.yaml_path}")
    """
    gen = ScenarioGenerator(auto_save=auto_save, seed=seed)
    return gen.generate(query, temperature=temperature)


# ============================================================================
# CLI
# ============================================================================

def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description="LLM 对抗场景配置生成器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  # 基本用法
  python -m workdir.llm_scenario_selector.scenario_generator \\
      "T型路口，前方NPC急刹，后方NPC高速追赶"

  # 预览模式（不保存）
  python -m workdir.llm_scenario_selector.scenario_generator \\
      --preview "左转路口，侧方车辆别车"

  # 指定输出
  python -m workdir.llm_scenario_selector.scenario_generator \\
      -o workdir/configs/raw/scene-0167/my_config.yaml \\
      "直行场景，3辆NPC前后夹击"
        """,
    )
    parser.add_argument("query", nargs="?", help="自然语言场景描述")
    parser.add_argument("-o", "--output", help="指定 YAML 输出路径")
    parser.add_argument("--preview", action="store_true", help="预览模式（不保存）")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(name)s - %(levelname)s - %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING)

    if not args.query:
        parser.print_help()
        print("\n请提供场景描述。")
        return

    print(f"\n场景描述: {args.query}")
    print("=" * 60)

    gen = ScenarioGenerator(auto_save=not args.preview, seed=args.seed)
    result = gen.generate(args.query, temperature=args.temperature)

    if not result.success:
        print(f"\n生成失败: {result.error}")
        if result.llm_raw_output:
            print(f"\nLLM 原始输出:\n{result.llm_raw_output[:1000]}")
        sys.exit(1)

    # 显示结果
    print(f"\n场景: {result.scene_id}")
    print(f"推理: {result.reasoning[:200] if result.reasoning else '无'}")

    if result.scenario_spec:
        spec = result.scenario_spec
        print(f"\nNPC 配置 ({len(spec.npcs)} 辆):")
        for i, npc in enumerate(spec.npcs):
            sr = npc.spawn_relation
            print(f"  NPC[{i}]: {sr.direction}/{sr.lane} | "
                  f"行为={npc.behavior_class} | 难度={npc.difficulty_level}")

    if result.warnings:
        print(f"\n警告:")
        for w in result.warnings:
            print(f"  - {w}")

    print(f"\n--- 生成的 YAML ---\n{result.yaml_content}")

    if result.yaml_path:
        print(f"已保存: {result.yaml_path}")

    # 覆盖保存到指定路径
    if args.output and result.compile_result:
        result.compile_result.save(args.output)
        print(f"已保存到: {args.output}")


if __name__ == "__main__":
    main()
