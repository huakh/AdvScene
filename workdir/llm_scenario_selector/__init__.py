# -*- coding: utf-8 -*-
"""
LLM Scenario Selector - 基于大语言模型的分层场景选择器

两阶段场景选择流程:
1. 根据场景静态信息选择最合适的 scene (主车行为、路口类型、交通设施)
2. 根据 NPC 配置需求选择具体的 yaml 配置文件 (NPC数量、位置、对抗强度)

使用示例：
    from workdir.llm_scenario_selector import LLMScenarioSelector
    
    # 创建选择器
    selector = LLMScenarioSelector()
    
    # 选择场景
    result = selector.select("左转场景，前后两辆NPC，激进对抗")
    
    print(f"选择场景: {result.scene_info.scene_id}")
    print(f"配置文件: {result.config_info.file_path}")
    print(f"推理说明: {result.reasoning}")

命令行用法:
    python -m workdir.llm_scenario_selector.main "左转场景，2辆NPC，激进对抗"
    python -m workdir.llm_scenario_selector.main --list
"""

# 核心选择器
from .hierarchical_selector import (
    HierarchicalScenarioSelector,
    SceneInfo,
    ConfigInfo,
    SelectionResult
)

# 主入口
from .main import LLMScenarioSelector

# ScenarioSpec 定义 + 编译器
from .scenario_spec import (
    ScenarioSpec,
    NpcSpec,
    SpawnRelation,
    SpawnParams,
    TriggerSpec,
    BehaviorClass,
    DifficultyLevel,
    SpawnDirection,
    LaneRelation,
    TriggerType,
    SCENE_CLUSTERS,
    EXAMPLE_SPECS,
    get_example_spec,
    get_json_schema,
    get_llm_system_prompt,
    export_json_schema,
)
from .spec2yaml_compiler import (
    Spec2YamlCompiler,
    CompileResult,
    compile_spec,
    compile_spec_json,
)
from .scenario_generator import (
    ScenarioGenerator,
    GenerationResult,
    generate_scenario,
)
from .smart_router import (
    SmartScenarioRouter,
    SmartRouteResult,
    smart_route,
)

# 仿真分析 + 迭代优化
from .simulation_analyzer import SimulationAnalyzer, AnalysisResult
from .iterative_optimizer import IterativeAdversarialOptimizer, OptimizationResult, IterationRecord

# 兼容旧版导入
try:
    from .llm_client import QwenClient, LLMClient, LLMResponse, create_qwen_client
    from .scenario_selector import ScenarioSelector, ScenarioInfo
    from .simulation_runner import SimulationRunner, SimulationConfig, SimulationResult
except ImportError:
    pass

__all__ = [
    # 核心选择器
    'HierarchicalScenarioSelector',
    'SceneInfo',
    'ConfigInfo',
    'SelectionResult',

    # 主入口
    'LLMScenarioSelector',

    # ScenarioSpec 体系
    'ScenarioSpec',
    'NpcSpec',
    'SpawnRelation',
    'SpawnParams',
    'TriggerSpec',
    'BehaviorClass',
    'DifficultyLevel',
    'SpawnDirection',
    'LaneRelation',
    'TriggerType',
    'SCENE_CLUSTERS',
    'EXAMPLE_SPECS',
    'get_example_spec',
    'get_json_schema',
    'get_llm_system_prompt',
    'export_json_schema',

    # 编译器
    'Spec2YamlCompiler',
    'CompileResult',
    'compile_spec',
    'compile_spec_json',

    # LLM 场景生成器
    'ScenarioGenerator',
    'GenerationResult',
    'generate_scenario',

    # 智能路由器
    'SmartScenarioRouter',
    'SmartRouteResult',
    'smart_route',

    # 仿真分析 + 迭代优化
    'SimulationAnalyzer',
    'AnalysisResult',
    'IterativeAdversarialOptimizer',
    'OptimizationResult',
    'IterationRecord',

    # 兼容旧版
    'QwenClient',
    'LLMClient',
    'LLMResponse',
    'ScenarioSelector',
    'ScenarioInfo',
    'SimulationRunner',
]

__version__ = "5.0.0"
