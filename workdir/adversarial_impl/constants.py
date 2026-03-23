# -*- coding: utf-8 -*-
"""
constants.py - 对抗行为系统常量定义

v8.9: 统一定义所有模块共用的常量，避免不一致
v23.0: 添加统一的行为类型枚举，消除重复定义
v31.0: 支持从 adversarial_config 动态获取参数，实现四级对抗配置
"""

from enum import Enum
from typing import Optional, Any


# ===== v31.0: 配置系统集成 =====
# 尝试导入配置模块，如果失败则使用硬编码默认值
_config_available = False
_cached_config = None

def _get_config():
    """获取当前对抗配置（带缓存）"""
    global _config_available, _cached_config
    
    if _cached_config is not None:
        return _cached_config
    
    try:
        from .adversarial_config import get_adversarial_config
        _config_available = True
        _cached_config = get_adversarial_config()
        return _cached_config
    except ImportError:
        _config_available = False
        return None


def _get_param(param_name: str, default: Any) -> Any:
    """
    从配置中获取参数，如果配置不可用则返回默认值
    
    v31.0: 这个函数是向后兼容的关键，让现有代码无需修改即可使用配置系统
    """
    config = _get_config()
    if config is not None and hasattr(config, param_name):
        return getattr(config, param_name)
    return default


def refresh_config():
    """
    刷新配置缓存
    
    当对抗等级改变时调用此函数以更新所有参数
    """
    global _cached_config
    _cached_config = None
    _get_config()


# ===== v23.0: 统一行为类型枚举 =====
# 所有模块应从此处导入，避免重复定义
class BehaviorType(Enum):
    """
    统一行为类型枚举
    
    v23.0: 从constants.py统一导出，消除trajectory_sampler和trajectory_evaluator中的重复定义
    """
    CHASE = "chase"              # 加速追赶
    FOLLOW_CLOSE = "follow_close"  # 贴近跟随
    CUTIN = "cutin"              # 别车
    BRAKE = "brake"              # 前方减速
    SQUEEZE = "squeeze"          # 侧方挤压
    BLOCK = "block"              # 持续阻挡
    NOMINAL = "nominal"          # 正常驾驶
    APPROACH = "approach"        # 接近交互走廊


# ===== v31.0: 动态参数访问函数 =====
# 这些函数允许在运行时根据对抗等级获取不同的参数值

def get_min_adversarial_speed() -> float:
    """获取对抗最小速度"""
    return _get_param('min_adversarial_speed', 2.0)

def get_chase_speed_offset() -> float:
    """获取追赶速度偏移"""
    return _get_param('chase_speed_offset', 18.0)

def get_max_accel() -> float:
    """获取最大加速度"""
    return _get_param('max_accel', 8.0)

def get_max_decel() -> float:
    """获取最大减速度"""
    return _get_param('max_decel', 7.0)

def get_max_yaw_rate() -> float:
    """获取最大转向角速度"""
    return _get_param('max_yaw_rate', 0.8)

def get_force_overtake_threshold() -> float:
    """获取强制超车时间阈值"""
    return _get_param('force_overtake_threshold', 5.0)

def get_far_distance_threshold() -> float:
    """获取远距离阈值"""
    return _get_param('far_distance_threshold', 150.0)

def get_ego_safety_distance() -> float:
    """获取Ego安全距离"""
    return _get_param('ego_safety_distance', 2.0)

def get_block_target_offset() -> float:
    """获取阻挡速度偏移"""
    return _get_param('block_target_offset', -3.0)

def get_planning_horizon() -> float:
    """获取规划时域"""
    return _get_param('planning_horizon', 3.0)


def get_npc_collision_threshold() -> float:
    """获取NPC碰撞检测阈值"""
    return _get_param('npc_collision_threshold', 4.0)


def get_max_lane_deviation() -> float:
    """获取最大车道偏离距离"""
    return _get_param('max_lane_deviation', 6.0)


def get_ego_approach_speed() -> float:
    """获取允许的Ego接近速度"""
    return _get_param('ego_approach_speed', 10.0)


# ===== 通用工具函数 =====

def normalize_angle(angle: float) -> float:
    """将角度归一化到 [-π, π]（全局统一实现，消除各模块重复定义）"""
    import math
    return math.atan2(math.sin(angle), math.cos(angle))


# ===== 速度约束 =====
# v8.13: 统一最小速度为2.0m/s，符合需求11（禁止停车阻挡）
# v31.0: 这些常量保留用于向后兼容，但运行时会从配置读取

# 对抗行为最小速度（正常对抗时）
MIN_ADVERSARIAL_SPEED = 2.0  # m/s (默认值，实际使用 get_min_adversarial_speed())

# 碰撞避让最小速度 - 统一为2.0
MIN_COLLISION_AVOID_SPEED = 2.0  # m/s

# 紧急避让最小速度 - 仅在极端紧急情况下允许更低
MIN_EMERGENCY_SPEED = 0.5  # m/s (紧急避让临时允许)

# 全局保护最小速度（统一为2.0）
MIN_GLOBAL_SPEED = 2.0  # m/s

# ===== 加速度约束 =====
# v20.0: 扩大加速度范围以支持更激进的追赶和减速
# v29.0: 进一步提高加速度，允许更激进的追赶
# v31.0: 保留默认值，实际使用 get_max_accel() 等函数
MAX_ACCEL = 8.0  # m/s² - v29.0: 从6.0提高到8.0
MAX_DECEL = 7.0  # m/s² - v20.0: 从6.0提高
MAX_EMERGENCY_DECEL = 9.0  # m/s²

# ===== v20.0: 转向率约束 =====
# 进一步提高转向率以支持侧方场景大角度转向（如十字路口侧方NPC追赶ego）
MAX_YAW_RATE = 0.8  # rad/s (约46度/s) - v20.0: 从0.7提高
MAX_YAW_RATE_LATERAL = 1.0  # rad/s (约57度/s) - v20.0: 从0.8提高

# ===== 碰撞检测阈值 =====
# 实际碰撞检测阈值
COLLISION_DETECTION_THRESHOLD = 3.0  # m

# 轨迹碰撞预测阈值
TRAJECTORY_COLLISION_THRESHOLD = 3.5  # m

# ===== 安全距离 =====
# v9.0: 降低安全距离阈值，允许更近距离的对抗
# SafetyShield触发减速距离
SAFETY_MIN_GAP = 5.0   # v9.0: 从 12.0 降低到 5.0 m

# SafetyShield触发紧急避让距离
SAFETY_CRITICAL_GAP = 3.0  # v9.0: 从 6.0 降低到 3.0 m

# ===== 车道参数 =====
LANE_WIDTH = 3.5  # m

# ===== 时间参数 =====
DEFAULT_DT = 0.2  # s
PREDICTION_HORIZON = 3.0  # s (轨迹预测时域)

# ===== 行为参数 =====
# v20.0: 提高追赶速度偏移，解决无法达到超车条件的问题
# v29.0: 进一步提高追赶速度，确保后方NPC能追上高速Ego
# v31.0: 保留默认值，实际使用 get_chase_speed_offset() 等函数
CHASE_SPEED_OFFSET = 18.0  # m/s (追赶时比ego快多少) - v29.0: 从15.0提高到18.0
BLOCK_TARGET_OFFSET = -3.0  # m/s (阻挡时比ego慢多少) - v20.0: 从-2.0提高
BRAKE_TARGET_SPEED = 4.0  # m/s - v20.0: 从5.0降低

# v25.0更新: 强制超车时机参数（放宽条件）
FORCE_CUTIN_AFTER_CHASE = 4.0  # v25.0: 从3.0增加到4.0秒（给更多追赶时间）
FORCE_CUTIN_AFTER_FOLLOW = 3.0  # v25.0: 从2.0增加到3.0秒（给更多贴近时间）

# v25.0新增: 累计对抗时间阈值（不因行为切换而重置）
FORCE_OVERTAKE_THRESHOLD = 5.0  # s (累计对抗超过此时间后强制超车)

# ===== 位置分类阈值 =====
LONGITUDINAL_THRESHOLD = 8.0   # v9.0: 从 5.0 增加到 8.0 m
LATERAL_THRESHOLD = 2.5        # v9.0: 从 1.5 增加到 2.5 m
FAR_DISTANCE_THRESHOLD = 150.0 # v9.0: 从 80.0 增加到 150.0 m (更远距离仍追赶)

# ===== 避让参数 =====
MAX_LATERAL_OFFSET = 3.0  # m (紧急避让最大横向偏移)
