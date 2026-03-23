#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM 场景选择器 - 主入口

支持两种模式:
1. 简单模式: 直接从配置目录选择
2. 分层模式: 先选场景，再选配置（推荐）

用法:
    # 分层模式（推荐）
    python -m workdir.llm_scenario_selector.main "左转场景，前后两辆NPC，激进对抗"
    
    # 指定场景描述文件和配置目录
    python -m workdir.llm_scenario_selector.main \\
        --scene_descriptions workdir/scene_detailed_descriptions.json \\
        --configs_dir workdir/configs/raw \\
        "用户需求描述"
    
    # 列出可用场景
    python -m workdir.llm_scenario_selector.main --list
    
    # 运行仿真
    python -m workdir.llm_scenario_selector.main --run "左转场景，2辆NPC"
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

# 添加项目根目录到 path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from workdir.llm_scenario_selector.hierarchical_selector import (
    HierarchicalScenarioSelector,
    SelectionResult,
    batch_rename_configs
)
from workdir.llm_scenario_selector.smart_router import (
    SmartScenarioRouter,
    SmartRouteResult,
)
from workdir.llm_scenario_selector.config import Config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LLMScenarioSelector:
    """
    LLM 驱动的场景选择器
    
    完整流程:
    1. 解析用户自然语言需求
    2. 从 scene_detailed_descriptions.json 选择最合适的场景
    3. 从 configs/raw/{scene_id}/ 选择具体的配置文件
    4. 返回配置路径供仿真使用
    """
    
    def __init__(self, 
                 scene_descriptions_path: str = None,
                 configs_dir: str = None,
                 project_root: str = None):
        """
        初始化选择器
        
        Args:
            scene_descriptions_path: 场景描述文件路径
            configs_dir: 配置文件目录
            project_root: 项目根目录
        """
        if project_root is None:
            project_root = str(Path(__file__).parent.parent.parent)
        self.project_root = Path(project_root)
        
        if scene_descriptions_path is None:
            scene_descriptions_path = self.project_root / 'workdir' / 'scene_detailed_descriptions.json'
        
        if configs_dir is None:
            configs_dir = self.project_root / 'workdir' / 'configs' / 'raw'
        
        self.selector = HierarchicalScenarioSelector(
            scene_descriptions_path=str(scene_descriptions_path),
            configs_dir=str(configs_dir)
        )
    
    def select(self, query: str) -> Optional[SelectionResult]:
        """
        根据自然语言选择场景配置
        
        Args:
            query: 用户的自然语言描述
            
        Returns:
            SelectionResult 或 None
        """
        return self.selector.select(query)
    
    def list_available_scenes(self) -> dict:
        """列出所有可用场景及其配置"""
        self.selector.load()
        
        result = {}
        for scene_id in self.selector.get_available_scenes():
            configs = self.selector.get_scene_configs(scene_id)
            scene_info = self.selector.scenes.get(scene_id)
            
            result[scene_id] = {
                'description': scene_info.detailed_description if scene_info else '',
                'configs': [
                    {
                        'file': c.file_name,
                        'npc_count': c.npc_count,
                        'position': c.position_layout,
                        'intensity': c.intensity
                    }
                    for c in configs
                ]
            }
        
        return result
    
    def get_config_path(self, query: str) -> Optional[str]:
        """
        获取选中配置的完整路径
        
        Args:
            query: 用户查询
            
        Returns:
            配置文件的完整路径，或 None
        """
        result = self.select(query)
        if result:
            return result.config_info.file_path
        return None


def print_selection_result(result: SelectionResult):
    """打印选择结果"""
    print("\n" + "=" * 80)
    print("场景选择结果")
    print("=" * 80)
    
    print(f"\n【选中场景】{result.scene_info.scene_id}")
    print(f"  描述: {result.scene_info.detailed_description}")
    
    print(f"\n【选中配置】{result.config_info.file_name}")
    print(f"  路径: {result.config_info.file_path}")
    print(f"  NPC数量: {result.config_info.npc_count}")
    print(f"  位置布局: {result.config_info.position_layout}")
    print(f"  对抗强度: {result.config_info.intensity}")
    
    print(f"\n【匹配置信度】{result.confidence:.2f}")
    print(f"【推理说明】{result.reasoning}")
    
    if result.alternatives:
        print(f"\n【备选配置】")
        for alt in result.alternatives:
            print(f"  - {alt.file_name} ({alt.npc_count}npc, {alt.position_layout}, {alt.intensity})")
    
    print("=" * 80)


def print_smart_result(result: SmartRouteResult):
    """打印智能路由结果"""
    print("\n" + "=" * 80)
    print("智能路由结果")
    print("=" * 80)

    print(f"\n【决策】{result.action}")
    print(f"【场景】{result.scene_id}")
    print(f"【置信度】{result.confidence:.2f}")
    print(f"【推理说明】{result.reasoning}")

    if result.action == "use_existing":
        print(f"\n【复用配置】{result.yaml_path}")
    elif result.action == "generate_new":
        print(f"\n【生成配置】{result.yaml_path}")
        if result.scenario_spec:
            spec = result.scenario_spec
            print(f"  NPC 数量: {len(spec.npcs)}")
            for i, npc in enumerate(spec.npcs):
                sr = npc.spawn_relation
                print(
                    f"  NPC[{i}]: {sr.direction}/{sr.lane} | "
                    f"行为={npc.behavior_class} | 难度={npc.difficulty_level}"
                )

    if result.warnings:
        print(f"\n【警告】")
        for w in result.warnings:
            print(f"  - {w}")

    print("=" * 80)


def print_available_scenes(scenes: dict):
    """打印可用场景列表"""
    print("\n" + "=" * 80)
    print("可用场景列表")
    print("=" * 80)
    
    for scene_id, info in scenes.items():
        print(f"\n【{scene_id}】")
        print(f"  {info['description']}")
        print(f"  配置文件:")
        for cfg in info['configs']:
            print(f"    - {cfg['file']} ({cfg['npc_count']}npc, {cfg['position']}, {cfg['intensity']})")
    
    print("\n" + "=" * 80)
    print(f"共 {len(scenes)} 个场景")
    print("=" * 80)


def run_simulation(config_path: str, config: Config = None):
    """
    运行仿真
    
    Args:
        config_path: 配置文件路径
        config: 仿真配置
    """
    try:
        from workdir.llm_scenario_selector.simulation_runner import SimulationRunner
        
        if config is None:
            config = Config.from_env()
        
        runner = SimulationRunner(config)
        result = runner.run(config_path)
        
        print("\n仿真结果:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        
    except ImportError as e:
        logger.warning(f"仿真模块不可用: {e}")
        print(f"\n配置文件已选择: {config_path}")
        print("请手动运行仿真或安装仿真依赖")
    except Exception as e:
        logger.error(f"仿真失败: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description='LLM 场景选择器',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 智能路由（推荐）：评估已有 YAML，不满足再生成
  python -m workdir.llm_scenario_selector.main --smart "左转场景，前后两辆NPC，激进对抗"
  
  # 传统选择模式（仅从已有 YAML 中匹配）
  python -m workdir.llm_scenario_selector.main "直行场景，1辆前方NPC"
  
  # 列出可用场景
  python -m workdir.llm_scenario_selector.main --list
  
  # 选择并运行仿真
  python -m workdir.llm_scenario_selector.main --smart --run "T型路口，2辆NPC夹击"
  
  # 交互模式
  python -m workdir.llm_scenario_selector.interactive_runner
  
  # 批量重命名配置文件
  python -m workdir.llm_scenario_selector.main --rename
        """
    )
    
    parser.add_argument('query', nargs='?', type=str, default=None,
                        help='用户自然语言描述的场景需求')
    parser.add_argument('--smart', action='store_true',
                        help='智能路由模式：先评估已有YAML，不满足再生成（推荐）')
    parser.add_argument('--scene_descriptions', type=str, default=None,
                        help='场景描述文件路径')
    parser.add_argument('--configs_dir', type=str, default=None,
                        help='配置文件目录')
    parser.add_argument('--list', action='store_true',
                        help='列出所有可用场景')
    parser.add_argument('--run', action='store_true',
                        help='选择后直接运行仿真')
    parser.add_argument('--rename', action='store_true',
                        help='批量重命名配置文件为标准格式')
    parser.add_argument('--output', type=str, default=None,
                        help='输出结果到 JSON 文件')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='详细输出')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if args.rename:
        configs_dir = args.configs_dir or 'workdir/configs/raw'
        print(f"批量重命名配置文件: {configs_dir}")
        batch_rename_configs(configs_dir)
        return
    
    # 列出场景
    if args.list:
        selector = LLMScenarioSelector(
            scene_descriptions_path=args.scene_descriptions,
            configs_dir=args.configs_dir
        )
        scenes = selector.list_available_scenes()
        print_available_scenes(scenes)
        return
    
    if not args.query:
        parser.print_help()
        print("\n错误: 请提供场景需求描述")
        return
    
    print(f"\n查询: {args.query}")
    
    # 智能路由模式
    if args.smart:
        router = SmartScenarioRouter(
            scene_descriptions_path=(
                args.scene_descriptions
            ) if args.scene_descriptions else None,
            configs_dir=args.configs_dir,
        )
        smart_result = router.route(args.query)

        if smart_result.success:
            print_smart_result(smart_result)

            if args.output:
                with open(args.output, 'w', encoding='utf-8') as f:
                    json.dump(smart_result.to_dict(), f, indent=2, ensure_ascii=False)
                print(f"\n结果已保存到: {args.output}")

            if args.run and smart_result.yaml_path:
                print("\n开始运行仿真...")
                run_simulation(smart_result.yaml_path)
        else:
            print(f"\n智能路由失败: {smart_result.error}")
            print("提示: 使用 --list 查看可用场景，或去掉 --smart 使用关键词匹配")
        return
    
    # 传统选择模式
    selector = LLMScenarioSelector(
        scene_descriptions_path=args.scene_descriptions,
        configs_dir=args.configs_dir
    )
    
    result = selector.select(args.query)
    
    if result:
        print_selection_result(result)
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
            print(f"\n结果已保存到: {args.output}")
        
        if args.run:
            print("\n开始运行仿真...")
            run_simulation(result.config_info.file_path)
    else:
        print("\n未找到匹配的场景配置")
        print("提示: 使用 --list 查看可用场景，或添加 --smart 使用智能路由")


if __name__ == '__main__':
    main()
