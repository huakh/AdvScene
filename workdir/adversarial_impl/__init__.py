# -*- coding: utf-8 -*-
"""
对抗驾驶行为控制器模块 (v3.0 - 优化重构版)

基于刘震博士论文《面向自动驾驶测试的对抗驾驶行为生成方法研究》的思想实现

核心设计原则（参考 优化对抗行为方案设计.md）：
1. 采用采样+优化范式 - 借鉴 AttackPlanner 的 SplinePlanner
2. 严格运动学约束 - 所有位置更新必须通过运动学公式
3. 硬边界约束 - 道路边界是不可违反的硬约束
4. 分层安全机制 - 规划层软约束 + 执行层硬约束

模块架构:
- position_analyzer: 位置分析模块
- behavior_selector: 行为选择模块
- trajectory_sampler: 轨迹采样模块 (基于 SplinePlanner)
- trajectory_evaluator: 轨迹评估模块
- kinematic_executor: 运动学执行模块
- hard_constraint_guard: 硬约束保护模块
- optimized_adversarial_controller: 优化后的主控制器
- multi_agent_coordinator: 多车协调模块

工具模块:
- lane_graph: 车道图导航（Dijkstra路径规划）
- nominal_policy: 正常驾驶策略（IDM + MOBIL）
- safety_shield: 全局安全护盾
- frenet: Frenet坐标系工具
- road_boundary_estimator: 道路边界估计器
"""

# ============================================================
# 核心模块 (v3.0 - 基于 SplinePlanner)
# ============================================================

# 位置分析模块
from .position_analyzer import (
    PositionAnalyzer,
    RelativePosition,
    PositionInfo
)

# 行为选择模块
from .behavior_selector import (
    BehaviorSelector,
    AdversarialBehavior,
    BehaviorPhase,
    BehaviorPlan
)

# 轨迹采样模块 (基于 SplinePlanner)
from .trajectory_sampler import (
    TrajectorySampler,
    SampledTrajectory,
    Trajectory,
    StrategyInfo,
    BehaviorType
)

# 运动学执行模块
from .kinematic_executor import (
    KinematicExecutor,
    KinematicLimits,
    create_kinematic_executor
)

# 硬约束保护模块
from .hard_constraint_guard import (
    HardConstraintGuard,
    GlobalHardConstraintGuard,
    GuardConfig,
    GuardAction
)

# 优化后的主控制器 (推荐使用)
from .optimized_adversarial_controller import (
    OptimizedAdversarialController,
    ControllerConfig
)

# 多车协调模块
from .multi_agent_coordinator import (
    MultiAgentCoordinator,
    NPCRole,
    CoordinationPlan,
    NPCInfo
)

# v31.0: 对抗等级配置模块
from .adversarial_config import (
    AdversarialParams,
    AdversarialLevel,
    get_adversarial_config,
    set_adversarial_config,
    reset_adversarial_config,
    list_available_levels,
    LEVEL_MILD,
    LEVEL_STANDARD,
    LEVEL_AGGRESSIVE,
    LEVEL_EXTREME,
    ADVERSARIAL_LEVELS
)

# ============================================================
# 工具模块
# ============================================================

try:
    from .lane_graph import LaneGraph, LaneNode, RoutePlan
    from .nominal_policy import NominalPolicy, NominalController, IDMParams, MOBILParams
    from .safety_shield import GlobalSafetyShield, CollisionMode
    from .frenet import FrenetConverter, FrenetState, compute_relative_position
    from .road_boundary_estimator import RoadBoundaryEstimator
    
    _UTILITY_MODULES_AVAILABLE = True
except ImportError as e:
    _UTILITY_MODULES_AVAILABLE = False
    print(f"[adversarial_impl] Warning: Some utility modules not available: {e}")

# ============================================================
# 向后兼容
# ============================================================

# AdversarialController 现在映射到 OptimizedAdversarialController
# 在 plan_adversarial.py 中自动处理这个映射
AdversarialController = OptimizedAdversarialController
AdversarialCoach = OptimizedAdversarialController  # 旧版别名

# ============================================================
# 导出列表
# ============================================================

__all__ = [
    # 核心模块 (v3.0 - 基于 SplinePlanner)
    'PositionAnalyzer', 'RelativePosition', 'PositionInfo',
    'BehaviorSelector', 'AdversarialBehavior', 'BehaviorPhase', 'BehaviorPlan',
    'TrajectorySampler', 'SampledTrajectory', 'Trajectory', 'StrategyInfo', 'BehaviorType',
    'KinematicExecutor', 'KinematicLimits', 'create_kinematic_executor',
    'HardConstraintGuard', 'GlobalHardConstraintGuard', 'GuardConfig', 'GuardAction',
    'OptimizedAdversarialController', 'ControllerConfig',
    'MultiAgentCoordinator', 'NPCRole', 'CoordinationPlan', 'NPCInfo',
    
    # v31.0: 对抗等级配置模块
    'AdversarialParams', 'AdversarialLevel',
    'get_adversarial_config', 'set_adversarial_config', 'reset_adversarial_config',
    'list_available_levels',
    'LEVEL_MILD', 'LEVEL_STANDARD', 'LEVEL_AGGRESSIVE', 'LEVEL_EXTREME',
    'ADVERSARIAL_LEVELS',
    
    # 工具模块
    'LaneGraph', 'LaneNode', 'RoutePlan',
    'NominalPolicy', 'NominalController', 'IDMParams', 'MOBILParams',
    'GlobalSafetyShield', 'CollisionMode',
    'FrenetConverter', 'FrenetState', 'compute_relative_position',
    'RoadBoundaryEstimator',
    
    # 向后兼容
    'AdversarialController',
    'AdversarialCoach',
]

# 版本信息
__version__ = '3.0.0'
__author__ = 'HUGSIM Team'
