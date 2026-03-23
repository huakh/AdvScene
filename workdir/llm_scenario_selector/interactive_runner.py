#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交互式场景选择与仿真运行器 (集成 Qwen LLM)

功能:
1. 接收用户自然语言描述
2. 使用 Qwen LLM 智能选择合适的 YAML 配置文件
3. 选择 AD Agent (ltf/uniad/vad)
4. 执行闭环仿真

用法:
    python -m workdir.llm_scenario_selector.interactive_runner
    
    # 或者直接运行
    python workdir/llm_scenario_selector/interactive_runner.py
    
    # 禁用 LLM (使用关键词匹配)
    python workdir/llm_scenario_selector/interactive_runner.py --no-llm
"""

import os
import sys
import json
import subprocess
import logging
from pathlib import Path
from typing import Optional, Dict, Any

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from workdir.llm_scenario_selector.hierarchical_selector import HierarchicalScenarioSelector, SelectionResult
from workdir.llm_scenario_selector.scenario_generator import ScenarioGenerator, GenerationResult
from workdir.llm_scenario_selector.smart_router import SmartScenarioRouter, SmartRouteResult
from workdir.llm_scenario_selector.fidelity_evaluator import FidelityEvaluator

logger = logging.getLogger(__name__)


class InteractiveRunner:
    """交互式场景选择与仿真运行器 (集成 Qwen LLM)"""
    
    # 可用的 AD Agent
    AD_AGENTS = {
        '1': ('ltf', 'NAVSIM LTF - 轻量级端到端模型'),
        '2': ('uniad', 'UniAD - 统一自动驾驶模型'),
        '3': ('vad', 'VAD - 向量化自动驾驶模型'),
    }
    
    # LLM 系统提示词
    SYSTEM_PROMPT = """你是一个自动驾驶仿真场景选择专家。你的任务是根据用户的自然语言描述，从可用的场景和配置列表中选择最合适的配置文件。

## 你的职责

1. 理解用户的场景需求（主车行为、路口类型、NPC配置、对抗强度等）
2. 从提供的场景列表中匹配最合适的场景
3. 从该场景的配置文件中选择最合适的配置

## 输出格式

请以 JSON 格式返回你的选择，不要添加任何其他文字：

```json
{
    "scene_id": "选中的场景ID",
    "config_file": "选中的配置文件名（不含路径）",
    "confidence": 0.95,
    "reasoning": "选择理由（中文）"
}
```

## 注意事项

- confidence 是 0-1 之间的浮点数
- 如果没有完全匹配的场景，选择最接近的并在 reasoning 中说明
- 如果用户需求完全无法满足，将 confidence 设为 0.3 以下并说明原因
"""
    
    def __init__(self, use_llm: bool = True):
        self.project_root = project_root
        self.use_llm = use_llm
        self.llm_client = None
        self.generator = None
        self.smart_router = None
        
        self.selector = HierarchicalScenarioSelector(
            scene_descriptions_path=str(project_root / 'workdir' / 'scene_detailed_descriptions.json'),
            configs_dir=str(project_root / 'workdir' / 'configs' / 'raw')
        )
        self.selector.load()
        
        if use_llm:
            self._init_llm_client()
    
    def _init_llm_client(self):
        """初始化 LLM 客户端 + 场景生成器 + 智能路由器"""
        try:
            from workdir.llm_scenario_selector.llm_client import QwenClient
            self.llm_client = QwenClient.create_from_env()
            logger.info(f"LLM 客户端初始化成功: model={self.llm_client.model}")
            self.generator = ScenarioGenerator(
                llm_client=self.llm_client,
                project_root=str(self.project_root),
            )
            self.smart_router = SmartScenarioRouter(
                llm_client=self.llm_client,
                project_root=str(self.project_root),
            )
        except Exception as e:
            logger.warning(f"LLM 客户端初始化失败: {e}")
            logger.warning("将使用关键词匹配模式")
            self.llm_client = None
            self.generator = None
            self.smart_router = None
            self.use_llm = False
    
    def print_banner(self):
        """打印欢迎横幅"""
        print("\n" + "=" * 70)
        print("   HUGSIM 交互式场景选择与闭环仿真系统")
        print("   Interactive Scenario Selection & Closed-Loop Simulation")
        print("=" * 70)
        
        if self.llm_client:
            print(f"\n  LLM 模式: {self.llm_client.model}")
            print(f"  - smart   : 智能路由 - 先评估已有YAML，不满足再生成（推荐）")
            print(f"  - select  : 从已有 YAML 中选择（LLM 辅助匹配）")
            print(f"  - generate: LLM 自行理解需求并生成 YAML")
        else:
            print("\n  关键词匹配模式 (--no-llm)")
        
        print(f"\n可用场景数: {len(self.selector.get_available_scenes())}")
        print(f"可用配置数: {sum(len(self.selector.configs.get(s, [])) for s in self.selector.get_available_scenes())}")
        print("\n命令:")
        print("  quit / q        退出")
        print("  list            查看可用场景")
        print("  help            查看帮助")
        print("  mode smart      切换到智能路由模式（评估已有 + 按需生成）")
        print("  mode select     切换到选择模式")
        print("  mode generate   切换到生成模式")
        print("-" * 70)
    
    def print_help(self):
        """打印帮助信息"""
        print("\n" + "=" * 50)
        print("使用帮助")
        print("=" * 50)
        print("""
命令:
  quit, q           退出程序
  list              列出所有可用场景和配置
  help              显示此帮助
  mode smart        切换到智能路由模式（推荐）
  mode select       切换到选择模式（从已有 YAML 中选）
  mode generate     切换到生成模式（LLM 自行配置 YAML）

运行模式说明:
  [smart 模式]    LLM 理解需求 → 选择场景 → 阅读已有 YAML
                  → 合适则直接使用，否则自行生成新 YAML（推荐）
  [select 模式]   LLM 从 configs/raw 已有 YAML 中匹配最合适的
  [generate 模式] LLM 理解需求 → 自行生成 ScenarioSpec → 编译新 YAML

自然语言查询示例:
  - "T型路口，前方NPC急刹，后方NPC高速追赶"
  - "左转场景，侧方车辆恶意别车，激进对抗"
  - "直行场景，前后两辆NPC夹击，极端测试"
  - "十字路口，3辆NPC围堵，前方阻挡+侧方挤压+后方追赶"

支持的配置维度:
  位置关系:   前方/后方/左侧/右侧/左前/右前 + 同车道/邻车道
  行为类型:   cutin(别车) / brake(急刹) / block(阻挡) /
              chase(追赶) / squeeze(挤压) / follow_close(尾随)
  难度等级:   温和(mild) / 标准(standard) /
              激进(aggressive) / 极端(extreme)
""")
    
    def _build_scenarios_prompt(self) -> str:
        """构建场景列表提示词（给 LLM 使用）"""
        lines = ["## 可用场景和配置列表\n"]
        
        for scene_id in self.selector.get_available_scenes():
            scene = self.selector.scenes.get(scene_id)
            configs = self.selector.get_scene_configs(scene_id)
            
            lines.append(f"### {scene_id}")
            if scene:
                lines.append(f"- 描述: {scene.detailed_description}")
                lines.append(f"- 主车行为: {scene.ego_behavior.get('maneuver', '未知')}")
                lines.append(f"- 路口: {', '.join(scene.intersections.keys()) if scene.intersections else '无'}")
                lines.append(f"- 交通设施: 红绿灯×{scene.traffic_facilities.get('traffic_lights', 0)}, 人行横道×{scene.traffic_facilities.get('ped_crossings', 0)}")
            
            lines.append(f"- 配置文件:")
            for cfg in configs:
                lines.append(f"  - **{cfg.file_name}**: {cfg.npc_count}辆NPC, 位置={cfg.position_layout}, 强度={cfg.intensity}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _select_with_llm(self, query: str) -> Optional[SelectionResult]:
        """使用 LLM 进行智能选择"""
        if not self.llm_client:
            return None
        
        # 构建提示词
        scenarios_prompt = self._build_scenarios_prompt()
        user_message = f"""{scenarios_prompt}

## 用户需求

{query}

请选择最合适的场景和配置文件，以 JSON 格式返回。"""
        
        try:
            print("\n🤖 正在调用 Qwen LLM 进行智能选择...")
            response = self.llm_client.chat(
                message=user_message,
                system_prompt=self.SYSTEM_PROMPT,
                temperature=0.3,
                max_tokens=1024
            )
            
            # 解析 LLM 响应
            content = response.content
            
            # 提取 JSON
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                json_str = content[json_start:json_end].strip()
            elif "{" in content:
                json_start = content.find("{")
                json_end = content.rfind("}") + 1
                json_str = content[json_start:json_end]
            else:
                logger.warning("LLM 响应中未找到 JSON")
                return None
            
            result_data = json.loads(json_str)
            
            scene_id = result_data.get("scene_id", "")
            config_file = result_data.get("config_file", "")
            confidence = float(result_data.get("confidence", 0.5))
            reasoning = result_data.get("reasoning", "")
            
            # 验证并构建结果
            if scene_id not in self.selector.scenes:
                logger.warning(f"LLM 选择的场景不存在: {scene_id}")
                return None
            
            scene_info = self.selector.scenes[scene_id]
            
            # 查找配置
            config_info = None
            for cfg in self.selector.get_scene_configs(scene_id):
                if cfg.file_name == config_file or cfg.file_name == config_file.replace('.yaml', ''):
                    config_info = cfg
                    break
            
            if not config_info:
                # 使用第一个配置
                configs = self.selector.get_scene_configs(scene_id)
                if configs:
                    config_info = configs[0]
                    reasoning += f" (配置 {config_file} 未找到，使用 {config_info.file_name})"
                else:
                    return None
            
            return SelectionResult(
                scene_info=scene_info,
                config_info=config_info,
                confidence=confidence,
                reasoning=f"[LLM] {reasoning}",
                alternatives=[]
            )
            
        except Exception as e:
            logger.error(f"LLM 选择失败: {e}")
            return None
    
    def list_scenarios(self):
        """列出所有场景"""
        print("\n" + "=" * 50)
        print("可用场景列表")
        print("=" * 50)
        
        for scene_id in self.selector.get_available_scenes():
            scene = self.selector.scenes.get(scene_id)
            configs = self.selector.get_scene_configs(scene_id)
            
            print(f"\n【{scene_id}】")
            if scene:
                print(f"  {scene.detailed_description}")
            print(f"  配置文件 ({len(configs)} 个):")
            for cfg in configs:
                print(f"    - {cfg.file_name}")
                print(f"      {cfg.npc_count}npc, {cfg.position_layout}, {cfg.intensity}")
    
    def select_scenario(self, query: str) -> Optional[SelectionResult]:
        """根据查询选择场景（优先使用 LLM）"""
        result = None
        
        # 优先使用 LLM 选择
        if self.llm_client:
            result = self._select_with_llm(query)
        
        # 如果 LLM 失败，回退到关键词匹配
        if not result:
            if self.llm_client:
                print("\n⚠️ LLM 选择失败，使用关键词匹配...")
            result = self.selector.select(query)
        
        if not result:
            print("\n❌ 未找到匹配的场景配置")
            print("提示: 输入 'list' 查看可用场景")
            return None
        
        # 显示结果
        print("\n" + "=" * 50)
        print("📋 场景选择结果")
        print("=" * 50)
        print(f"\n选中场景: {result.scene_info.scene_id}")
        print(f"场景描述: {result.scene_info.detailed_description}")
        print(f"\n选中配置: {result.config_info.file_name}")
        print(f"配置路径: {result.config_info.file_path}")
        print(f"NPC数量: {result.config_info.npc_count}")
        print(f"位置布局: {result.config_info.position_layout}")
        print(f"对抗强度: {result.config_info.intensity}")
        print(f"\n置信度: {result.confidence:.2f}")
        print(f"推理: {result.reasoning}")
        
        if result.alternatives:
            print(f"\n备选配置:")
            for alt in result.alternatives:
                print(f"  - {alt.file_name}")
        
        return result
    
    def select_ad_agent(self):
        """选择 AD Agent"""
        print("\n" + "-" * 50)
        print("🤖 选择 AD Agent")
        print("-" * 50)
        
        for key, (name, desc) in self.AD_AGENTS.items():
            print(f"  [{key}] {name}: {desc}")
        
        while True:
            choice = input("\n请选择 (1/2/3) [默认: 1]: ").strip()
            if not choice:
                choice = '1'
            
            if choice in self.AD_AGENTS:
                agent_name, agent_desc = self.AD_AGENTS[choice]
                print(f"\n✅ 选择: {agent_name} - {agent_desc}")
                return agent_name
            else:
                print("❌ 无效选择，请输入 1, 2, 或 3")
    
    def confirm_run(self, config_path: str, ad_agent: str) -> bool:
        """确认运行"""
        print("\n" + "=" * 50)
        print("🚀 准备运行闭环仿真")
        print("=" * 50)
        print(f"\n配置文件: {config_path}")
        print(f"AD Agent: {ad_agent}")
        
        confirm = input("\n确认运行? (y/n) [默认: y]: ").strip().lower()
        return confirm in ['', 'y', 'yes']
    
    def _get_output_dir(self, config_path: str, ad_agent: str) -> str:
        """根据 YAML 配置路径和 AD agent 推断仿真输出目录"""
        yaml_stem = os.path.splitext(os.path.basename(config_path))[0]
        return os.path.join(self.project_root, 'outputs', 'simulation', ad_agent, yaml_stem)

    def _evaluate_fidelity(self, query: str, config_path: str, output_dir: str):
        """仿真完成后评估四维 fidelity 并写入 eval.json"""
        eval_path = os.path.join(output_dir, 'eval.json')
        if not os.path.exists(eval_path):
            print("\n⚠️ eval.json 不存在，跳过 fidelity 评估")
            return

        try:
            evaluator = FidelityEvaluator(project_root=str(self.project_root))
            fidelity = evaluator.evaluate(query, config_path, output_dir)
            evaluator.update_eval_json(output_dir, fidelity)

            print("\n" + "-" * 50)
            print("📊 Fidelity 评估结果")
            print("-" * 50)
            print(f"  scene_fidelity    : {fidelity['scene_fidelity']:.4f}")
            print(f"  spawn_fidelity    : {fidelity['spawn_fidelity']:.4f}")
            print(f"  behavior_fidelity : {fidelity['behavior_fidelity']:.4f}")
            print(f"  level_fidelity    : {fidelity['level_fidelity']:.4f}")
            print(f"  overall_fidelity  : {fidelity['overall_fidelity']:.4f}")

            for dim in ("scene", "spawn", "behavior", "level"):
                detail = fidelity["details"][dim]
                reasoning = detail.get("reasoning", "")
                if reasoning:
                    print(f"  [{dim}] {reasoning}")
        except Exception as e:
            print(f"\n⚠️ Fidelity 评估出错: {e}")
            logger.exception("Fidelity 评估异常")

    def run_simulation(self, config_path: str, ad_agent: str, cuda_device: str = "0") -> bool:
        """
        运行闭环仿真
        
        Returns:
            bool: True 成功, False 失败
        """
        print("\n" + "=" * 50)
        print("🔄 开始闭环仿真...")
        print("=" * 50)
        
        # 构建命令 - 使用正确的参数
        cmd = [
            sys.executable,  # 使用当前 Python
            str(self.project_root / 'workdir' / 'adversarial_impl' / 'run_adversarial.py'),
            '--scenario_path', config_path,
            '--base_path', str(self.project_root / 'configs' / 'sim' / 'nuscenes_base_local.yaml'),
            '--camera_path', str(self.project_root / 'configs' / 'sim' / 'nuscenes_camera.yaml'),
            '--kinematic_path', str(self.project_root / 'configs' / 'sim' / 'kinematic.yaml'),
            '--ad', ad_agent,
            '--ad_cuda', cuda_device,
            '--max_steps', '400',
        ]
        
        print(f"\n执行命令:")
        print(f"  {' '.join(cmd)}")
        print("\n" + "-" * 50)
        
        try:
            # 运行仿真
            result = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                env={**os.environ, 'PYTHONPATH': str(self.project_root)}
            )
            
            if result.returncode == 0:
                print("\n✅ 仿真完成!")
                return True
            else:
                print(f"\n❌ 仿真失败 (返回码: {result.returncode})")
                return False
                
        except KeyboardInterrupt:
            print("\n\n⚠️ 仿真被用户中断")
            return False
        except Exception as e:
            print(f"\n❌ 运行错误: {e}")
            return False
    
    def _generate_scenario(self, query: str) -> Optional[str]:
        """
        使用 LLM 生成模式：自然语言 → ScenarioSpec → YAML

        Returns:
            生成的 YAML 文件路径，失败返回 None
        """
        if not self.generator:
            print("\nLLM 未初始化，无法使用 generate 模式。")
            print("请设置 DASHSCOPE_API_KEY 环境变量后重试。")
            return None

        print("\n正在调用 LLM 理解需求并生成配置 ...")
        gen_result = self.generator.generate(query)

        if not gen_result.success:
            print(f"\n生成失败: {gen_result.error}")
            if gen_result.llm_raw_output:
                print(f"\nLLM 原始输出（前500字符）:\n{gen_result.llm_raw_output[:500]}")
            return None

        # 显示结果
        print("\n" + "=" * 60)
        print("LLM 场景配置生成结果")
        print("=" * 60)

        print(f"\n选中场景: {gen_result.scene_id}")
        if gen_result.reasoning:
            reason_preview = gen_result.reasoning[:300]
            print(f"LLM 推理: {reason_preview}")

        if gen_result.scenario_spec:
            spec = gen_result.scenario_spec
            if spec.description:
                print(f"场景描述: {spec.description}")
            print(f"\nNPC 配置 ({len(spec.npcs)} 辆):")
            for i, npc in enumerate(spec.npcs):
                sr = npc.spawn_relation
                sp = npc.spawn_params
                print(f"  NPC[{i}]: 方向={sr.direction}, 车道={sr.lane}")
                print(f"           行为={npc.behavior_class}, 难度={npc.difficulty_level}")
                print(f"           距离={sp.distance}, 速度={sp.speed}")

        if gen_result.warnings:
            print(f"\n编译警告:")
            for w in gen_result.warnings:
                print(f"  - {w}")

        print(f"\n--- 生成的 YAML ---")
        print(gen_result.yaml_content)

        if gen_result.yaml_path:
            print(f"已保存到: {gen_result.yaml_path}")

        return gen_result.yaml_path

    def _smart_route(self, query: str) -> Optional[str]:
        """
        使用智能路由模式：LLM 评估已有 YAML → 复用或生成新配置

        Returns:
            YAML 文件路径，失败返回 None
        """
        if not self.smart_router:
            print("\nLLM 未初始化，无法使用 smart 模式。")
            print("请设置 DASHSCOPE_API_KEY 环境变量后重试。")
            return None

        print("\n正在调用 LLM 进行智能路由（评估已有配置 + 按需生成）...")
        result = self.smart_router.route(query)

        if not result.success:
            print(f"\n路由失败: {result.error}")
            if result.llm_raw_output:
                print(f"\nLLM 原始输出（前500字符）:\n{result.llm_raw_output[:500]}")
            return None

        print("\n" + "=" * 60)
        print("智能路由结果")
        print("=" * 60)

        if result.action == "use_existing":
            print(f"\n决策: 复用已有配置")
            print(f"场景: {result.scene_id}")
            print(f"配置: {Path(result.yaml_path).name if result.yaml_path else '未知'}")
            print(f"路径: {result.yaml_path}")
            print(f"置信度: {result.confidence:.2f}")
            print(f"理由: {result.reasoning}")

        elif result.action == "generate_new":
            print(f"\n决策: 生成新配置")
            print(f"场景: {result.scene_id}")
            if result.reasoning:
                print(f"理由: {result.reasoning[:300]}")

            if result.scenario_spec:
                spec = result.scenario_spec
                if spec.description:
                    print(f"场景描述: {spec.description}")
                print(f"\nNPC 配置 ({len(spec.npcs)} 辆):")
                for i, npc in enumerate(spec.npcs):
                    sr = npc.spawn_relation
                    sp = npc.spawn_params
                    print(f"  NPC[{i}]: 方向={sr.direction}, 车道={sr.lane}")
                    print(f"           行为={npc.behavior_class}, 难度={npc.difficulty_level}")
                    print(f"           距离={sp.distance}, 速度={sp.speed}")

            if result.warnings:
                print(f"\n编译警告:")
                for w in result.warnings:
                    print(f"  - {w}")

            print(f"\n--- 生成的 YAML ---")
            print(result.yaml_content)

            if result.yaml_path:
                print(f"已保存到: {result.yaml_path}")

        return result.yaml_path

    def run(self):
        """主运行循环"""
        self.print_banner()

        if self.smart_router:
            current_mode = "smart"
        elif self.generator:
            current_mode = "generate"
        else:
            current_mode = "select"
        print(f"\n当前模式: {current_mode}")

        while True:
            try:
                print()
                query = input(f"[{current_mode}] 请描述场景需求: ").strip()

                if not query:
                    continue

                query_lower = query.lower().strip()

                if query_lower in ['quit', 'q', 'exit']:
                    print("\n再见!")
                    break
                elif query_lower == 'list':
                    self.list_scenarios()
                    continue
                elif query_lower == 'help':
                    self.print_help()
                    continue
                elif query_lower == 'mode smart':
                    if self.smart_router:
                        current_mode = "smart"
                        print("已切换到 smart 模式（智能路由：评估已有 + 按需生成）")
                    else:
                        print("LLM 未初始化，无法切换到 smart 模式。")
                    continue
                elif query_lower == 'mode select':
                    current_mode = "select"
                    print("已切换到 select 模式（从已有 YAML 中选择）")
                    continue
                elif query_lower == 'mode generate':
                    if self.generator:
                        current_mode = "generate"
                        print("已切换到 generate 模式（LLM 自行配置 YAML）")
                    else:
                        print("LLM 未初始化，无法切换到 generate 模式。")
                    continue

                config_path = None

                if current_mode == "smart":
                    config_path = self._smart_route(query)
                elif current_mode == "generate":
                    config_path = self._generate_scenario(query)
                else:
                    result = self.select_scenario(query)
                    if result:
                        config_path = result.config_info.file_path

                if not config_path:
                    continue

                confirm = input("\n使用此配置进行仿真? (y/n) [默认: y]: ").strip().lower()
                if confirm not in ['', 'y', 'yes']:
                    print("已取消。")
                    continue

                ad_agent = self.select_ad_agent()

                if self.confirm_run(config_path, ad_agent):
                    success = self.run_simulation(config_path, ad_agent)
                    if success:
                        print("\n仿真成功完成。")
                        output_dir = self._get_output_dir(config_path, ad_agent)
                        self._evaluate_fidelity(query, config_path, output_dir)
                    else:
                        print("\n仿真失败。")
                    break
                else:
                    print("\n取消运行。")

            except KeyboardInterrupt:
                print("\n\n再见!")
                break
            except Exception as e:
                print(f"\n错误: {e}")
                logger.exception("运行循环异常")
                break


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='HUGSIM 交互式场景选择与闭环仿真')
    parser.add_argument('--no-llm', action='store_true',
                        help='禁用 LLM，使用关键词匹配模式')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='详细输出')
    args = parser.parse_args()
    
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)
    
    runner = InteractiveRunner(use_llm=not args.no_llm)
    runner.run()


if __name__ == '__main__':
    main()
