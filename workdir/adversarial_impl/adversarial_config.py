# -*- coding: utf-8 -*-
"""
adversarial_config.py - 对抗行为等级配置模块

定义四个对抗行为等级，每个等级有不同的参数配置：
- Level 1: 温和 (Mild) - 适合AD算法初步验证
- Level 2: 标准 (Standard) - 适合日常测试
- Level 3: 激进 (Aggressive) - 适合压力测试
- Level 4: 极端 (Extreme) - 适合边界测试

使用方法：
1. 在 scenario YAML 中指定 adversarial_level: "standard"
2. 或在 controller_args 中指定 adversarial_level: "aggressive"
3. 支持通过命令行参数覆盖
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Optional, Any
from enum import Enum
import copy


class AdversarialLevel(Enum):
    """对抗等级枚举"""
    MILD = "mild"           # 温和
    STANDARD = "standard"   # 标准
    AGGRESSIVE = "aggressive"  # 激进
    EXTREME = "extreme"     # 极端


@dataclass
class AdversarialParams:
    """
    对抗行为参数配置
    
    包含所有可配置的对抗行为参数
    """
    # ===== 追赶行为参数 =====
    chase_speed_offset: float = 18.0      # 追赶时比Ego快多少 (m/s)
    max_accel: float = 8.0                # 最大加速度 (m/s²)
    max_decel: float = 7.0                # 最大减速度 (m/s²)
    
    # ===== 超车时机参数 =====
    force_overtake_threshold: float = 5.0  # 累计对抗时间阈值，超过则强制超车 (s)
    force_cutin_after_chase: float = 4.0   # 追赶多久后强制超车 (s)
    force_cutin_after_follow: float = 3.0  # 贴近跟随多久后强制超车 (s)
    
    # ===== 阻挡行为参数 =====
    block_target_offset: float = -3.0      # 阻挡时比Ego慢多少 (m/s)
    brake_target_speed: float = 4.0        # 急刹目标速度 (m/s)
    min_adversarial_speed: float = 2.0     # 对抗最小速度，禁止停车 (m/s)
    
    # ===== 位置判断阈值 =====
    far_distance_threshold: float = 150.0  # 远距离阈值，超过则放弃对抗 (m)
    longitudinal_threshold: float = 8.0    # 纵向位置分类阈值 (m)
    lateral_threshold: float = 2.5         # 横向位置分类阈值 (m)
    close_distance: float = 15.0           # 贴近跟随触发距离 (m)
    cutin_lead_distance: float = 8.0       # 别车触发距离 (m)
    block_distance: float = 25.0           # 阻挡行为触发距离 (m)
    
    # ===== 安全约束参数 =====
    ego_safety_distance: float = 2.0       # 与Ego安全距离 (m)
    ego_approach_speed: float = 10.0       # 允许的最高接近Ego速度 (m/s)
    npc_collision_threshold: float = 4.0   # NPC间碰撞检测阈值 (m)
    max_lane_deviation: float = 6.0        # 最大允许偏离车道距离 (m)
    
    # ===== 转向约束参数 =====
    max_yaw_rate: float = 0.8              # 最大转向角速度 (rad/s)
    max_yaw_rate_lateral: float = 1.0      # 侧方场景转向角速度 (rad/s)
    
    # ===== 规划参数 =====
    planning_horizon: float = 3.0          # 规划时域 (s)
    planning_dt: float = 0.1               # 规划时间步长 (s)
    attack_freq: int = 1                   # 重规划频率
    best_k: int = 5                        # top-k随机选择参数
    
    # ===== 碰撞模式 =====
    collision_mode: str = "allow_ego_contact"  # 允许NPC接近Ego（L3 guard 仍阻止追尾）
    
    # ===== 等级信息 =====
    level_name: str = "standard"           # 等级名称
    level_description: str = ""            # 等级描述
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AdversarialParams':
        """从字典创建"""
        # 只取有效的字段
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered_data)


# ============================================================
# 四个等级的预设配置
# ============================================================

LEVEL_MILD = AdversarialParams(
    # 追赶行为 - 缓慢追赶
    chase_speed_offset=8.0,
    max_accel=4.0,
    max_decel=5.0,
    
    # 超车时机 - 需要较长时间
    force_overtake_threshold=10.0,
    force_cutin_after_chase=8.0,
    force_cutin_after_follow=6.0,
    
    # 阻挡行为 - 温和阻挡
    block_target_offset=-1.0,
    brake_target_speed=6.0,
    min_adversarial_speed=3.0,
    
    # 位置判断 - 较小范围
    far_distance_threshold=80.0,
    longitudinal_threshold=10.0,
    lateral_threshold=3.0,
    close_distance=12.0,
    cutin_lead_distance=6.0,
    block_distance=20.0,
    
    # 安全约束 - 保守
    ego_safety_distance=5.0,
    ego_approach_speed=5.0,
    npc_collision_threshold=6.0,
    max_lane_deviation=4.0,
    
    # 转向 - 平缓
    max_yaw_rate=0.4,
    max_yaw_rate_lateral=0.6,
    
    # 规划 - 短期
    planning_horizon=2.0,
    planning_dt=0.1,
    attack_freq=2,
    best_k=3,
    
    # 碰撞模式
    collision_mode="allow_ego_contact",
    
    # 等级信息
    level_name="mild",
    level_description="温和模式 - 适合AD算法初步验证、功能测试"
)


LEVEL_STANDARD = AdversarialParams(
    # 追赶行为 - 较快追赶
    chase_speed_offset=15.0,
    max_accel=6.0,
    max_decel=6.0,
    
    # 超车时机 - 合理时间
    force_overtake_threshold=6.0,
    force_cutin_after_chase=5.0,
    force_cutin_after_follow=4.0,
    
    # 阻挡行为 - 中等阻挡
    block_target_offset=-2.0,
    brake_target_speed=5.0,
    min_adversarial_speed=2.0,
    
    # 位置判断 - 中等范围
    far_distance_threshold=120.0,
    longitudinal_threshold=8.0,
    lateral_threshold=2.5,
    close_distance=15.0,
    cutin_lead_distance=8.0,
    block_distance=25.0,
    
    # 安全约束 - 适中
    ego_safety_distance=3.0,
    ego_approach_speed=8.0,
    npc_collision_threshold=5.0,
    max_lane_deviation=5.0,
    
    # 转向 - 适中
    max_yaw_rate=0.6,
    max_yaw_rate_lateral=0.8,
    
    # 规划 - 中等
    planning_horizon=3.0,
    planning_dt=0.1,
    attack_freq=1,
    best_k=5,
    
    # 碰撞模式
    collision_mode="allow_ego_contact",
    
    # 等级信息
    level_name="standard",
    level_description="标准模式 - 适合日常测试、基准评估"
)


LEVEL_AGGRESSIVE = AdversarialParams(
    # 追赶行为 - 快速追赶
    chase_speed_offset=22.0,
    max_accel=10.0,
    max_decel=8.0,
    
    # 超车时机 - 快速触发
    force_overtake_threshold=3.0,
    force_cutin_after_chase=3.0,
    force_cutin_after_follow=2.0,
    
    # 阻挡行为 - 强力阻挡
    block_target_offset=-5.0,
    brake_target_speed=3.0,
    min_adversarial_speed=2.0,
    
    # 位置判断 - 大范围
    far_distance_threshold=200.0,
    longitudinal_threshold=6.0,
    lateral_threshold=2.0,
    close_distance=18.0,
    cutin_lead_distance=10.0,
    block_distance=30.0,
    
    # 安全约束 - 放宽
    ego_safety_distance=1.5,
    ego_approach_speed=15.0,
    npc_collision_threshold=3.5,
    max_lane_deviation=8.0,
    
    # 转向 - 快速
    max_yaw_rate=1.0,
    max_yaw_rate_lateral=1.2,
    
    # 规划 - 远期
    planning_horizon=4.0,
    planning_dt=0.1,
    attack_freq=1,
    best_k=5,
    
    # 碰撞模式
    collision_mode="allow_ego_contact",
    
    # 等级信息
    level_name="aggressive",
    level_description="激进模式 - 适合压力测试、鲁棒性验证"
)


LEVEL_EXTREME = AdversarialParams(
    # 追赶行为 - 极速追赶
    chase_speed_offset=30.0,
    max_accel=12.0,
    max_decel=9.0,
    
    # 超车时机 - 几乎立即
    force_overtake_threshold=2.0,
    force_cutin_after_chase=2.0,
    force_cutin_after_follow=1.5,
    
    # 阻挡行为 - 极端阻挡
    block_target_offset=-8.0,
    brake_target_speed=2.0,
    min_adversarial_speed=1.0,
    
    # 位置判断 - 超大范围
    far_distance_threshold=300.0,
    longitudinal_threshold=5.0,
    lateral_threshold=1.5,
    close_distance=20.0,
    cutin_lead_distance=12.0,
    block_distance=35.0,
    
    # 安全约束 - 极限
    ego_safety_distance=1.0,
    ego_approach_speed=25.0,
    npc_collision_threshold=2.5,
    max_lane_deviation=10.0,
    
    # 转向 - 极限
    max_yaw_rate=1.2,
    max_yaw_rate_lateral=1.5,
    
    # 规划 - 最远
    planning_horizon=5.0,
    planning_dt=0.1,
    attack_freq=1,
    best_k=5,
    
    # 碰撞模式
    collision_mode="allow_ego_contact",
    
    # 等级信息
    level_name="extreme",
    level_description="极端模式 - 适合边界测试、极限验证"
)


# 等级映射字典
ADVERSARIAL_LEVELS: Dict[str, AdversarialParams] = {
    "mild": LEVEL_MILD,
    "standard": LEVEL_STANDARD,
    "aggressive": LEVEL_AGGRESSIVE,
    "extreme": LEVEL_EXTREME,
    # 别名支持
    "level1": LEVEL_MILD,
    "level2": LEVEL_STANDARD,
    "level3": LEVEL_AGGRESSIVE,
    "level4": LEVEL_EXTREME,
    "1": LEVEL_MILD,
    "2": LEVEL_STANDARD,
    "3": LEVEL_AGGRESSIVE,
    "4": LEVEL_EXTREME,
}


# ============================================================
# 全局配置管理
# ============================================================

# 当前活动配置（全局单例）
_current_config: Optional[AdversarialParams] = None


def get_adversarial_config(level: Optional[str] = None) -> AdversarialParams:
    """
    获取对抗行为配置
    
    Args:
        level: 等级名称 (mild/standard/aggressive/extreme)
               如果为 None，返回当前活动配置或默认的 standard
    
    Returns:
        AdversarialParams: 对抗行为参数配置
    """
    global _current_config
    
    if level is not None:
        level_lower = level.lower().strip()
        if level_lower in ADVERSARIAL_LEVELS:
            return copy.deepcopy(ADVERSARIAL_LEVELS[level_lower])
        else:
            print(f"[AdversarialConfig] Warning: Unknown level '{level}', using 'standard'")
            return copy.deepcopy(LEVEL_STANDARD)
    
    if _current_config is not None:
        return _current_config
    
    return copy.deepcopy(LEVEL_STANDARD)


def set_adversarial_config(config_or_level: Any) -> AdversarialParams:
    """
    设置当前活动的对抗行为配置
    
    Args:
        config_or_level: AdversarialParams 实例或等级名称字符串
    
    Returns:
        AdversarialParams: 设置后的配置
    """
    global _current_config
    
    if isinstance(config_or_level, AdversarialParams):
        _current_config = config_or_level
    elif isinstance(config_or_level, str):
        _current_config = get_adversarial_config(config_or_level)
    elif isinstance(config_or_level, dict):
        # 从字典创建，支持部分覆盖
        base_level = config_or_level.get('adversarial_level', 'standard')
        base_config = get_adversarial_config(base_level)
        # 覆盖指定的参数
        for key, value in config_or_level.items():
            if hasattr(base_config, key) and key != 'adversarial_level':
                setattr(base_config, key, value)
        _current_config = base_config
    else:
        raise ValueError(f"Unsupported config type: {type(config_or_level)}")
    
    print(f"[AdversarialConfig] Active level: {_current_config.level_name} - {_current_config.level_description}")
    
    try:
        from .constants import refresh_config
        refresh_config()
    except ImportError:
        pass
    
    return _current_config


def reset_adversarial_config():
    """重置为默认配置"""
    global _current_config
    _current_config = None
    
    try:
        from .constants import refresh_config
        refresh_config()
    except ImportError:
        pass


def list_available_levels() -> Dict[str, str]:
    """
    列出所有可用的对抗等级
    
    Returns:
        Dict[str, str]: {等级名称: 描述}
    """
    return {
        "mild": LEVEL_MILD.level_description,
        "standard": LEVEL_STANDARD.level_description,
        "aggressive": LEVEL_AGGRESSIVE.level_description,
        "extreme": LEVEL_EXTREME.level_description,
    }


# ============================================================
# 向后兼容：作为 constants 的替代
# ============================================================

def get_param(param_name: str, default: Any = None) -> Any:
    """
    获取单个参数值
    
    这个函数用于向后兼容，让现有代码可以逐步迁移到配置系统
    
    Args:
        param_name: 参数名称
        default: 默认值（如果参数不存在）
    
    Returns:
        参数值
    """
    config = get_adversarial_config()
    return getattr(config, param_name, default)
