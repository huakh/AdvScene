# -*- coding: utf-8 -*-
"""
trajectory_sampler.py - 基于 SplinePlanner 的轨迹采样模块

核心设计原则（参考 优化对抗行为方案设计.md）：
1. 复用 HUGSIM 原生 SplinePlanner，保证轨迹连续平滑
2. 严格遵循 yaw ±π/2 坐标转换约定
3. 采用 exec_traj 缓存机制，规划一次执行多步
4. 支持多策略的目标导向轨迹生成

关键接口约定（来自原生 AttackPlanner）：
- SplinePlanner 状态格式: [x, y, v, yaw] (第3位是v，第4位是yaw)
- 输入 yaw 偏移: yaw + π/2
- 输出 yaw 偏移: yaw - π/2 转换回 HUGSIM 坐标系
- SplinePlanner 输出: [x, y, v, a, yaw, r, t] (7维)
"""

import math
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple, TYPE_CHECKING
from enum import Enum

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if TYPE_CHECKING:
    from .lane_graph import LaneGraph

# 导入 SplinePlanner（HUGSIM 原生）
try:
    from submodules.Pplan.Sampling.spline_planner import SplinePlanner
    HAS_SPLINE_PLANNER = True
except ImportError:
    HAS_SPLINE_PLANNER = False
    print("[trajectory_sampler] Warning: SplinePlanner not available")

# 导入 constant_headaway（HUGSIM 原生兜底）
try:
    from sim.utils.agent_controller import constant_headaway
    HAS_CONSTANT_HEADAWAY = True
except ImportError:
    HAS_CONSTANT_HEADAWAY = False


# v23.0: 从constants.py统一导入BehaviorType，消除重复定义
from .constants import BehaviorType, normalize_angle


@dataclass
class SampledTrajectory:
    """采样轨迹数据结构"""
    waypoints: np.ndarray  # [T, 4] - [a, b, yaw, v] HUGSIM格式
    cost: float            # 总代价
    behavior: BehaviorType # 对应行为
    is_valid: bool         # 是否有效（通过约束检查）
    
    @property
    def length(self) -> int:
        return len(self.waypoints) if self.waypoints is not None else 0
    
    def get_state_at(self, idx: int) -> Optional[np.ndarray]:
        if self.waypoints is None or idx >= len(self.waypoints):
            return None
        return self.waypoints[idx]


@dataclass
class Trajectory:
    """
    轨迹数据结构（向后兼容 multi_agent_coordinator）
    
    与 SampledTrajectory 的区别：
    - 包含 dt 时间步长
    - cost 为可选参数
    """
    waypoints: np.ndarray  # [T, 4] - [a, b, yaw, v] HUGSIM格式
    dt: float = 0.2        # 时间步长
    is_valid: bool = True  # 是否有效
    behavior: BehaviorType = BehaviorType.NOMINAL  # 行为类型
    cost: float = 0.0      # 代价（可选）
    
    @property
    def length(self) -> int:
        return len(self.waypoints) if self.waypoints is not None else 0
    
    def get_state_at(self, idx: int) -> Optional[np.ndarray]:
        if self.waypoints is None or idx >= len(self.waypoints):
            return None
        return self.waypoints[idx]


@dataclass
class StrategyInfo:
    """策略信息（供轨迹采样使用）"""
    primary_behavior: BehaviorType
    time_horizon: float  # 规划时域 (秒)
    target_speed: Optional[float] = None
    target_lane_offset: Optional[float] = None  # 目标横向偏移
    urgency: float = 0.5  # 紧迫度 [0, 1]


class TrajectorySampler:
    """
    基于 SplinePlanner 的轨迹采样器
    
    核心机制（借鉴原生 AttackPlanner）：
    1. 使用 SplinePlanner.gen_trajectories() 生成多条候选轨迹
    2. 通过代价函数评估选择最优轨迹
    3. 使用 exec_traj 缓存机制，规划一次执行多步
    
    关键约定：
    - 状态格式转换: HUGSIM [a,b,yaw,v] ↔ SplinePlanner [x,y,v,yaw]
    - yaw 偏移: 输入 +π/2，输出 -π/2
    """
    
    # 默认参数（参考原生 AttackPlanner）
    DEFAULT_N_SEG = 20
    DEFAULT_ATTACK_FREQ = 3  # 每3步重规划一次
    DEFAULT_BEST_K = 3       # top-k 随机选择
    
    def __init__(
        self,
        device: str = 'cpu',
        n_seg: int = DEFAULT_N_SEG,
        attack_freq: int = DEFAULT_ATTACK_FREQ,
        best_k: int = DEFAULT_BEST_K,
        min_speed: float = 2.0,
        max_speed: float = 50.0
    ):
        """
        初始化轨迹采样器
        
        Args:
            device: 计算设备 ('cpu' 或 'cuda')
            n_seg: 轨迹分段数
            attack_freq: 重规划频率（每N步规划一次）
            best_k: top-k 随机选择参数
            min_speed: 最小速度 (m/s)
            max_speed: 最大速度 (m/s)
        """
        self.device = device
        self.n_seg = n_seg
        self.attack_freq = attack_freq
        self.best_k = best_k
        self.min_speed = min_speed
        self.max_speed = max_speed
        self._lane_graph: Optional['LaneGraph'] = None
        
        # 初始化 SplinePlanner（如果可用）
        self._spline_planner = None
        if HAS_SPLINE_PLANNER and HAS_TORCH:
            self._init_spline_planner()
        
        # exec_traj 缓存机制（借鉴原生 AttackPlanner）
        self.exec_traj: Optional[np.ndarray] = None  # [T, 4]
        self.exec_pointer: int = 1
        
        self._simulation_dt: float = 0.2
        
        # 统计
        self._total_samples = 0
        self._fallback_count = 0

    def set_lane_graph(self, lane_graph: 'LaneGraph'):
        """设置车道图用于边界约束（硬约束）"""
        self._lane_graph = lane_graph
    
    def set_simulation_dt(self, dt: float):
        """设置仿真时间步长，用于与规划层对齐加速度"""
        self._simulation_dt = dt
    
    def _init_spline_planner(self):
        """初始化 SplinePlanner"""
        # v20.0: 扩大加速度范围，支持更激进的追赶和减速
        # v29.0: 进一步扩大加速度，确保后方NPC能快速追赶
        self._spline_planner = SplinePlanner(
            device=self.device,
            N_seg=self.n_seg,
            # v29.0: 进一步扩大加速度网格和边界
            acce_grid=torch.linspace(-6, 10, 20).to(self.device),  # v29.0: 从[-5,8,16]扩大到[-6,10,20]
            acce_bound=[-7, 10],  # v29.0: 从[-7,8]扩大到[-7,10]
            vbound=[self.min_speed, self.max_speed]
        )
        # v20.0: 进一步扩大航向角边界，支持十字路口等大角度转向场景
        self._spline_planner.psi_bound = [-math.pi * 8, math.pi * 8]  # v20.0: 从6π扩大到8π
        # v20.0: 扩大转向率边界以支持更快转向
        if hasattr(self._spline_planner, 'psi_dot_bound'):
            self._spline_planner.psi_dot_bound = [-1.2, 1.2]  # v20.0: 从[-1.0,1.0]扩大
    
    def sample(
        self,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        neighbors: Optional[np.ndarray],
        strategy: StrategyInfo,
        dt: float = 0.1,
        new_plan: bool = True
    ) -> Tuple[np.ndarray, bool]:
        """
        采样轨迹
        
        Args:
            npc_state: NPC 当前状态 [a, b, yaw, v] (HUGSIM格式)
            ego_state: 主车当前状态 [a, b, yaw, v]
            ego_prediction: 主车预测轨迹 [T, 4]
            neighbors: 邻居预测轨迹 [K, T, 4]
            strategy: 策略信息
            dt: 规划时间步长（建议0.1与原生一致）
            new_plan: 是否重新规划（False时执行缓存轨迹）
        
        Returns:
            (next_state, is_new_plan): 下一状态 [a, b, yaw, v] 和是否执行了新规划
        """
        self._total_samples += 1
        
        # 非重规划时，执行缓存轨迹
        if not new_plan:
            if self.exec_traj is not None and self.exec_pointer < len(self.exec_traj):
                next_state = self.exec_traj[self.exec_pointer]
                self.exec_pointer += 1
                return next_state, False
            # 轨迹用完，强制重规划
            new_plan = True
        
        # === 重规划 ===
        
        # v30.0核心修复：计算NPC相对于Ego的纵向位置
        # 这决定了是否需要使用fallback高速追赶
        ego_yaw = ego_state[2]
        da = npc_state[0] - ego_state[0]
        db = npc_state[1] - ego_state[1]
        # 纵向距离（正值=NPC在Ego前方，负值=NPC在Ego后方）
        longitudinal = da * np.sin(ego_yaw) + db * np.cos(ego_yaw)
        
        # v30.1
        lateral = da * np.cos(ego_yaw) - db * np.sin(ego_yaw)
        
        # ================================================================
        # v36.0 车道跟随模式（最高优先级，在所有其他行为判断之前）
        #
        # 根因：远距前方NPC(>20m) 使用 _fallback_chase_ego 时，NPC→Ego
        # 的直线路径在T字路口等场景穿越建筑物，导致NPC冲出道路后
        # 陷入旋转漂移。
        #
        # 修复：远距前方NPC 不追 ego，改为沿车道线低速行驶等待 ego 接近。
        # 在直线道路上这与 BRAKE 行为等效，在路口则避免穿模。
        # ================================================================
        FAR_AHEAD_THRESHOLD = 20.0
        if longitudinal > FAR_AHEAD_THRESHOLD:
            return self._lane_follow_fallback(
                npc_state, ego_state, strategy.time_horizon, dt,
                target_speed=max(2.0, min(strategy.target_speed, 3.0))
            )
        
        if strategy.primary_behavior in (BehaviorType.CUTIN, BehaviorType.CHASE, BehaviorType.FOLLOW_CLOSE):
            is_behind = longitudinal < 0
            is_lateral_far = abs(lateral) > 3.0
            needs_high_speed = npc_state[3] < (ego_state[3] + 5.0)
            
            # 前方NPC CUTIN（不在ego车道，需要变道阻挡）也使用fallback
            # SplinePlanner无法生成足够激进的横向变道轨迹
            is_front_cutin = (strategy.primary_behavior == BehaviorType.CUTIN
                              and longitudinal > 5.0 and abs(lateral) > 2.0)
            
            if is_behind or is_front_cutin or (is_lateral_far and needs_high_speed and longitudinal < 3.0):
                return self._fallback_chase_ego(npc_state, ego_state, strategy.time_horizon, dt, strategy.target_speed, ego_prediction)
        
        # 前方NPC做BRAKE/BLOCK时必须使用_fallback_chase_ego追踪ego航向
        # SplinePlanner只维持NPC当前航向，在弯道上NPC会直行偏离ego前方，
        # 导致位置从AHEAD变为SIDE，角色被重新分配为SQUEEZER，阻挡功能丧失
        if strategy.primary_behavior in (BehaviorType.BRAKE, BehaviorType.BLOCK):
            if longitudinal > 0:
                return self._fallback_chase_ego(
                    npc_state, ego_state, strategy.time_horizon, dt,
                    strategy.target_speed, ego_prediction, is_blocking=True)
        
        # v28.0核心修复：APPROACH和CHASE行为专门处理大角度转向
        # SplinePlanner不擅长大角度转向，因为其优化目标偏向平滑轨迹
        # 对于需要大角度转向的场景，直接使用_fallback_chase_ego进行渐进转向
        if strategy.primary_behavior in (BehaviorType.APPROACH, BehaviorType.CHASE):
            # 计算当前yaw与朝向Ego的yaw差
            to_ego_a = ego_state[0] - npc_state[0]
            to_ego_b = ego_state[1] - npc_state[1]
            target_yaw = np.arctan2(-to_ego_a, to_ego_b)  # NPC运动学
            current_yaw = npc_state[2]
            yaw_diff = abs(normalize_angle(target_yaw - current_yaw))
            
            # v28.0: 对于APPROACH使用较低阈值(30度)，CHASE使用较高阈值(60度)
            # 这确保侧方NPC能正确转向
            yaw_threshold = np.pi / 6 if strategy.primary_behavior == BehaviorType.APPROACH else np.pi / 3
            
            # 如果yaw偏差超过阈值，强制使用fallback_chase_ego进行转向
            # 这是解决侧方NPC不转向问题的核心
            if yaw_diff > yaw_threshold:
                return self._fallback_chase_ego(npc_state, ego_state, strategy.time_horizon, dt, strategy.target_speed, ego_prediction)
        
        # 检查 SplinePlanner 是否可用
        if self._spline_planner is None or not HAS_TORCH:
            return self._fallback_chase_ego(npc_state, ego_state, strategy.time_horizon, dt, strategy.target_speed, ego_prediction)
        
        # v30.13关键修复：BRAKE/BLOCK行为必须强制减速
        # 问题根因：之前的逻辑在距离近时反而加速，导致NPC越跑越远
        # 正确逻辑：前方NPC的目标就是阻挡Ego，必须比Ego慢！
        planning_state = npc_state.copy()
        if strategy.primary_behavior in (BehaviorType.BRAKE, BehaviorType.BLOCK):
            current_v = npc_state[3]
            ego_v = ego_state[3]
            
            # 计算当前与Ego的纵向距离
            ego_yaw = ego_state[2]
            ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])
            rel_pos = npc_state[:2] - ego_state[:2]
            longitudinal = np.dot(rel_pos, ego_forward)
            
            # v30.13核心修复：使用strategy.target_speed作为目标
            # behavior_selector已经根据距离计算了合适的目标速度
            target_v = strategy.target_speed if strategy.target_speed else max(ego_v * 0.5, 2.0)
            
            # v30.13关键：前方NPC绝对不能比Ego快！
            # 否则会越跑越远，无法阻挡
            max_allowed_v = max(ego_v * 0.7, 2.0)  # 最多是Ego速度的70%
            target_v = min(target_v, max_allowed_v)
            
            # 确定减速模式（仅用于日志）
            if longitudinal > 25:
                decel_mode = "far_aggressive"
            elif longitudinal > 15:
                decel_mode = "mid_moderate"
            elif longitudinal > 8:
                decel_mode = "near_slow"
            else:
                decel_mode = "very_close_match"
            
            # v30.13: 使用更激进的减速
            if current_v > target_v + 0.5:
                max_decel = 7.0  # m/s²
                # v30.13: 3倍减速因子，加快响应
                decel_per_step = max_decel * dt * 3
                # 直接减速到目标速度（或物理限制）
                new_v = max(current_v - decel_per_step, target_v, 2.0)
                planning_state[3] = new_v
            else:
                # 已经达到或接近目标速度
                new_v = max(target_v, 2.0)
                planning_state[3] = new_v
            
        # 生成候选轨迹（使用可能已减速的planning_state）
        trajs = self._generate_trajectories(planning_state, strategy, dt)
        
        if trajs is None or len(trajs) == 0:
            return self._fallback_chase_ego(npc_state, ego_state, strategy.time_horizon, dt, strategy.target_speed, ego_prediction)
        
        # 计算代价并选择最优轨迹
        best_traj = self._select_best_trajectory(
            trajs, npc_state, ego_state, ego_prediction, neighbors, strategy
        )
        
        if best_traj is None:
            return self._fallback_chase_ego(npc_state, ego_state, strategy.time_horizon, dt, strategy.target_speed, ego_prediction)
        
        # v30.13关键修复: BRAKE/BLOCK行为必须强制减速到target_speed
        # 问题根因：之前的逻辑"防止被反超"导致前方NPC速度始终高于Ego，无法有效阻挡
        # 正确逻辑：前方NPC的目标就是阻挡，必须比Ego慢让Ego追上！
        if strategy.primary_behavior in (BehaviorType.BRAKE, BehaviorType.BLOCK):
            current_v = npc_state[3]
            ego_v = ego_state[3]
            
            # v30.13: 使用behavior_selector计算的target_speed作为目标
            # 这个值已经考虑了距离因素，不需要重新计算
            target_v = strategy.target_speed if strategy.target_speed else max(ego_v * 0.5, 2.0)
            
            # 计算当前纵向距离（仅用于日志和微调）
            ego_yaw = ego_state[2]
            ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])
            rel_pos = npc_state[:2] - ego_state[:2]
            longitudinal = np.dot(rel_pos, ego_forward)
            
            # v30.13关键修改：前方NPC必须减速！
            # 绝对上限：不能比Ego快（否则永远跑得更远）
            max_allowed_v = max(ego_v * 0.7, 2.0)  # 最多是Ego速度的70%
            
            # 使用更激进的减速（每步减速更多）
            max_decel = 7.0
            max_decel_per_step = max_decel * dt * 3  # v30.13: 3倍减速，加快响应
            
            # 调整轨迹中的速度
            for i in range(len(best_traj)):
                step_v = best_traj[i, 3]
                
                # v30.13核心修复：强制减速到target_v
                # 计算这一步应该达到的速度（考虑物理减速限制）
                desired_v = max(target_v, 2.0)  # 不低于最小速度
                physics_min_v = max(current_v - max_decel_per_step * (i + 1), 2.0)
                
                # 取desired和physics限制中的较大值（平滑减速）
                target_step_v = max(desired_v, physics_min_v)
                
                # v30.13关键：绝对不能超过max_allowed_v！
                target_step_v = min(target_step_v, max_allowed_v)
                
                # 如果轨迹速度高于目标，强制降速
                if step_v > target_step_v + 0.5:
                    best_traj[i, 3] = target_step_v
                # 如果轨迹速度已经合适，保持
                elif step_v < target_step_v - 1.0:
                    # 速度太低了，略微提升（避免停车）
                    best_traj[i, 3] = max(step_v, 2.0)
        
        # 缓存轨迹
        self.exec_traj = best_traj
        self.exec_pointer = 1
        
        # 返回下一状态
        if self.exec_pointer < len(self.exec_traj):
            next_state = self.exec_traj[self.exec_pointer]
            self.exec_pointer += 1
            return next_state, True
        else:
            return npc_state, True
    
    def _generate_trajectories(
        self,
        npc_state: np.ndarray,
        strategy: StrategyInfo,
        dt: float
    ) -> Optional[np.ndarray]:
        """
        使用 SplinePlanner 生成候选轨迹
        
        v13.1: 恢复原始yaw转换（经验证是正确的）
        
        SplinePlanner运动学分析（来自spline_planner.py第28-33行）:
        - SplinePlanner使用 dx = v*cos(yaw), dy = v*sin(yaw)
        - 这是(cos, sin)格式，不是(sin, cos)!
        
        yaw转换验证:
        - NPC运动学: da = -v*sin(yaw), db = v*cos(yaw) → 方向(-sin, cos)
        - SplinePlanner: dx = v*cos(yaw_sp), dy = v*sin(yaw_sp) → 方向(cos, sin)
        - 使用 yaw_sp = yaw + π/2 时:
            cos(yaw+π/2) = -sin(yaw), sin(yaw+π/2) = cos(yaw)
          SplinePlanner方向 = (-sin(yaw), cos(yaw)) = NPC方向 ✓
        
        关键：状态格式转换 HUGSIM → SplinePlanner
        - HUGSIM: [a, b, yaw, v]
        - SplinePlanner: [x, y, v, yaw]  (注意顺序！)
        """
        try:
            a, b, yaw, v = npc_state[:4]
            
            # 状态转换：HUGSIM → SplinePlanner
            # v13.1: 保持原始转换 yaw + π/2（经验证与NPC运动学匹配）
            x0 = torch.tensor([
                a,                          # x = a
                b,                          # y = b
                max(v, 0.1),                # v (避免零速度)
                yaw + math.pi / 2           # yaw + π/2 偏移
            ], device=self.device, dtype=torch.float32)
            
            # 规划时域
            tf = strategy.time_horizon
            
            # 生成候选轨迹
            # 输出格式: [N, T-1, 7] = [x, y, v, a, yaw, r, t]
            possible_trajs, xf_set = self._spline_planner.gen_trajectories(
                x0, tf=tf, lanes=None, dyn_filter=True
            )
            
            if possible_trajs.shape[0] == 0:
                return None
            
            # 转换为 HUGSIM 格式
            # 1. 提取SplinePlanner输出的轨迹点
            # 输出格式: [N, T-1, 7] = [x, y, v, a, yaw, r, t]
            # 转换为: [N, T-1, 4] = [a, b, yaw, v]
            spline_trajs = possible_trajs[..., [0, 1, 4, 2]]  # [x, y, yaw, v]
            
            # 2. yaw转换回HUGSIM: yaw_hugsim = yaw_sp - π/2
            spline_trajs[..., 2] -= math.pi / 2
            
            # 3. 归一化yaw到[-π, π]范围
            spline_trajs[..., 2] = torch.atan2(
                torch.sin(spline_trajs[..., 2]),
                torch.cos(spline_trajs[..., 2])
            )
            
            # 4. 添加初始状态作为第一个点
            state_tensor = torch.tensor(npc_state[:4], device=self.device, dtype=torch.float32)
            trajs = torch.cat([
                state_tensor[None, None, :].expand(possible_trajs.shape[0], -1, -1),
                spline_trajs
            ], dim=1)
            
            return trajs.cpu().numpy()
            
        except Exception as e:
            # v16.0: 静默处理轨迹生成错误
            return None
    
    def _select_best_trajectory(
        self,
        trajs: np.ndarray,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        neighbors: Optional[np.ndarray],
        strategy: StrategyInfo
    ) -> Optional[np.ndarray]:
        """
        计算代价并选择最优轨迹
        
        代价函数设计（借鉴原生 AttackPlanner + 扩展）：
        - cost_attack: 对抗效果代价（根据策略不同）
        - cost_collision: 碰撞风险代价
        - cost_boundary: 边界违规代价（新增）
        """
        if trajs is None or len(trajs) == 0:
            return None
        
        n_trajs = len(trajs)
        costs = np.zeros(n_trajs)
        
        # 获取 ego 预测轨迹
        if ego_prediction is not None and len(ego_prediction) > 0:
            ego_future = ego_prediction
        else:
            # 简单匀速预测
            ego_future = self._predict_constant(ego_state, len(trajs[0]), 0.1)
        
        # v18.0: 判断是否是接近行为（需要更宽松的边界）
        is_approach = strategy.primary_behavior in (BehaviorType.APPROACH, BehaviorType.CHASE)
        
        for i in range(n_trajs):
            traj = trajs[i]
            
            # 1. 对抗效果代价
            cost_attack = self._compute_attack_cost(traj, ego_future, strategy)
            
            # 2. 碰撞风险代价（与其他NPC）
            cost_collision = self._compute_collision_cost(traj, neighbors)
            
            # 3. v29.0新增: Ego碰撞代价（确保轨迹不穿过Ego）
            # 只对CUTIN行为应用Ego碰撞检测（超车时不能穿过Ego）
            # CHASE/FOLLOW_CLOSE需要接近Ego，所以不应用碰撞惩罚
            if strategy.primary_behavior == BehaviorType.CUTIN:
                cost_ego_collision = self._compute_ego_collision_cost(traj, ego_future)
            else:
                cost_ego_collision = 0.0
            
            # 4. 边界违规代价（v18.0: 不再直接淘汰）
            cost_boundary = self._compute_boundary_cost(traj, is_approach)
            if np.isinf(cost_boundary):
                costs[i] = np.inf
                continue
            
            # v18.0: 优化代价权重
            # v29.0: 新增Ego碰撞代价，确保CUTIN时不主动撞击Ego
            costs[i] = (
                15.0 * cost_attack +      # v18.0: 从 10.0 提高到 15.0 (对抗是主要目标！)
                1.0 * cost_collision +    # NPC碰撞权重保持
                5.0 * cost_ego_collision +  # v29.0: CUTIN时Ego碰撞惩罚（阻止穿越Ego）
                30.0 * cost_boundary      # v18.0: 从 50.0 降低到 30.0 (减少边界惩罚)
            )
        
        # top-k 随机选择（避免每次选同一条）
        k = min(self.best_k, n_trajs)
        top_k_indices = np.argsort(costs)[:k]
        selected_idx = top_k_indices[np.random.randint(0, k)]
        
        return trajs[selected_idx]
    
    def _compute_attack_cost(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray,
        strategy: StrategyInfo
    ) -> float:
        """
        计算对抗效果代价（根据策略不同）
        
        v21.0 全面完善：按行为类型分别处理
        
        核心原则（来自方案要求prompt.md）：
        1. 前方NPC：减速等待Ego接近，然后阻挡Ego前进
        2. 后方NPC：加速追赶Ego并接近
        3. 侧方NPC：保持与Ego并行，阻止变道
        4. 最终目标：接近Ego并阻挡其正常驾驶
        
        v21.0关键改进：
        - 按行为类型分别处理（SQUEEZE/CUTIN/FOLLOW_CLOSE专用代价）
        - 使用Ego未来位置（考虑Ego变道）
        - 增强横向跟随能力
        """
        behavior = strategy.primary_behavior
        
        # v22.0: 按行为类型分别处理（全行为覆盖）
        if behavior == BehaviorType.SQUEEZE:
            return self._compute_squeeze_cost(traj, ego_future, strategy)
        elif behavior == BehaviorType.CUTIN:
            return self._compute_cutin_cost(traj, ego_future, strategy)
        elif behavior == BehaviorType.FOLLOW_CLOSE:
            return self._compute_follow_close_cost(traj, ego_future, strategy)
        elif behavior == BehaviorType.CHASE:
            return self._compute_chase_cost(traj, ego_future, strategy)
        elif behavior == BehaviorType.APPROACH:
            return self._compute_approach_cost(traj, ego_future, strategy)
        elif behavior in (BehaviorType.BLOCK, BehaviorType.BRAKE):
            return self._compute_block_cost(traj, ego_future, strategy)
        
        # NOMINAL或其他行为使用位置优先原则
        # 计算与 ego 的距离序列
        min_len = min(len(traj), len(ego_future))
        distances = np.linalg.norm(
            traj[:min_len, :2] - ego_future[:min_len, :2], axis=1
        )
        
        # 计算初始和最终距离
        initial_dist = distances[0] if len(distances) > 0 else 0
        final_dist = distances[-1] if len(distances) > 0 else 0
        min_dist = distances.min() if len(distances) > 0 else 0
        
        # v15.0: 确定NPC相对于Ego的位置
        ego_forward = self._get_ego_forward_direction(ego_future)
        rel_pos_initial = traj[0, :2] - ego_future[0, :2]
        longitudinal = np.dot(rel_pos_initial, ego_forward)
        is_ahead = longitudinal > 0  # NPC在Ego前方
        
        # 获取速度
        ego_speed = ego_future[-1, 3] if len(ego_future) > 0 else 5.0
        npc_speed_final = traj[-1, 3]
        
        # v15.0: 距离变化惩罚（核心！绝对不允许距离增加）
        dist_change = final_dist - initial_dist
        
        if is_ahead:
            # ===== 前方NPC的代价计算 =====
            # v20.0核心改进：前方NPC必须实时跟随Ego速度
            # 目标：减速阻挡，让Ego接近，并跟随Ego的横向位置
            
            # 1. 距离变化惩罚
            # 前方NPC距离增加是严重问题！
            if dist_change > 0:
                dist_penalty = dist_change * 300.0  # v20.0: 从200提高到300，更强惩罚
            else:
                dist_penalty = dist_change * 1.0  # v20.0: 距离减少奖励提高
            
            # 2. v20.0核心：速度必须严格跟随Ego
            # 理想速度是Ego的40-50%，上限是Ego的60%
            ideal_speed = ego_speed * 0.45
            max_allowed_speed = ego_speed * 0.6
            
            if npc_speed_final > ego_speed:
                # 比Ego还快是致命错误！极大惩罚
                speed_penalty = (npc_speed_final - ego_speed) * 150.0  # v20.0: 从50提高到150
            elif npc_speed_final > max_allowed_speed:
                # 超过允许上限，严重惩罚
                speed_penalty = (npc_speed_final - max_allowed_speed) * 80.0  # v20.0新增
            elif npc_speed_final > ideal_speed:
                # 速度偏高，中等惩罚
                speed_penalty = (npc_speed_final - ideal_speed) * 20.0  # v20.0: 从10提高到20
            else:
                # 速度合适，奖励
                speed_penalty = -10.0  # v20.0: 奖励提高
            
            # 3. 位置惩罚：必须保持在前方
            if longitudinal > 5:
                position_bonus = min(longitudinal, 20) * 1.0
            else:
                position_bonus = 0
            
            # v19.0+v20.0：横向跟随奖励 - BLOCK行为必须跟随Ego的横向位置
            # 计算NPC相对于Ego的横向距离
            if len(ego_future) > 0:
                npc_final_pos = traj[-1, :2]
                ego_final_pos = ego_future[-1, :2] if len(ego_future) > 0 else ego_future[0, :2]
                
                # 计算Ego前进方向（用于确定横向距离）
                ego_yaw_final = ego_future[-1, 2] if len(ego_future) > 0 else ego_future[0, 2]
                ego_forward = np.array([np.sin(ego_yaw_final), np.cos(ego_yaw_final)])
                ego_right = np.array([np.cos(ego_yaw_final), -np.sin(ego_yaw_final)])
                
                rel_pos_final = npc_final_pos - ego_final_pos
                lateral_offset = abs(np.dot(rel_pos_final, ego_right))
                
                # 横向偏离惩罚：鼓励NPC保持在Ego正前方
                # v20.0: 增强横向跟随惩罚
                lateral_penalty = lateral_offset * 30.0  # v20.0: 从20提高到30
            else:
                lateral_penalty = 0.0
            
            cost = dist_penalty + speed_penalty - position_bonus + min_dist * 0.1 + lateral_penalty
            
        else:
            # ===== 后方NPC的代价计算 =====
            # 目标：加速追赶，接近Ego
            
            # 1. 距离变化惩罚（核心！）
            # 后方NPC距离增加是严重问题！
            if dist_change > 0:
                dist_penalty = dist_change * 300.0  # v15.0: 极大惩罚距离增加
            else:
                # 距离减少是好事，给予奖励
                dist_penalty = dist_change * 2.0  # 负值变成奖励
            
            # 2. 速度惩罚：后方NPC速度必须高于Ego
            if npc_speed_final < ego_speed:
                # 比Ego还慢是严重错误！
                speed_penalty = (ego_speed - npc_speed_final) * 30.0
            else:
                # 比Ego快是好事
                speed_penalty = 0
            
            # 3. 进度奖励：最终距离越近越好
            proximity_bonus = max(0, 30 - final_dist) * 2.0
            
            # 4. 位移方向惩罚
            displacement_penalty = self._compute_displacement_penalty(traj, ego_future)
            
            cost = dist_penalty + speed_penalty - proximity_bonus + displacement_penalty * 50.0 + min_dist * 0.2
        
        return cost
    
    def _compute_squeeze_cost(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray,
        strategy: StrategyInfo
    ) -> float:
        """
        v21.0新增: SQUEEZE行为专用代价函数
        
        目标：侧方保持2-3m横向距离，纵向与Ego并行，阻止Ego变道
        
        关键改进（满足方案要求）：
        1. 横向距离目标2.5m
        2. 纵向保持并行（-3到+8m）
        3. 速度匹配Ego
        4. 跟随Ego的横向移动（变道跟随）
        """
        min_len = min(len(traj), len(ego_future))
        if min_len == 0:
            return 0.0
        
        # 使用Ego未来位置（关键！考虑Ego可能变道）
        ego_final = ego_future[min_len - 1]
        npc_final = traj[-1]
        
        # 计算Ego的前进方向和右侧方向
        ego_yaw = ego_final[2]
        ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])
        ego_right = np.array([np.cos(ego_yaw), -np.sin(ego_yaw)])
        
        # 计算相对位置
        rel_pos = npc_final[:2] - ego_final[:2]
        longitudinal = np.dot(rel_pos, ego_forward)
        lateral = abs(np.dot(rel_pos, ego_right))
        
        # === 1. 横向距离代价：目标2.5m ===
        # 太近会碰撞，太远无法阻止变道
        lateral_cost = abs(lateral - 2.5) * 15.0  # v21.0: 提高权重
        
        # === 2. 纵向并行代价：-3到+8m理想 ===
        if longitudinal < -3.0:  # 落后太多
            longitudinal_cost = abs(longitudinal + 3) * 12.0
        elif longitudinal > 8.0:  # 领先太多
            longitudinal_cost = (longitudinal - 8) * 8.0
        else:
            longitudinal_cost = -5.0  # v21.0: 增加奖励
        
        # === 3. 速度匹配代价 ===
        ego_speed = ego_final[3]
        npc_speed = npc_final[3]
        speed_cost = abs(npc_speed - ego_speed) * 8.0  # v21.0: 提高权重
        
        # === 4. v21.0新增：Ego横向移动跟随 ===
        # 检测Ego是否在横向移动（变道信号）
        if len(ego_future) >= 5:
            ego_lateral_move = np.dot(
                ego_future[min(10, len(ego_future)-1), :2] - ego_future[0, :2],
                ego_right
            )
            # 如果Ego在横向移动，NPC也应该跟随
            if abs(ego_lateral_move) > 0.5:
                # 计算NPC的横向移动
                npc_lateral_move = np.dot(traj[-1, :2] - traj[0, :2], ego_right)
                # 惩罚NPC没有跟随Ego的横向移动
                follow_cost = abs(ego_lateral_move - npc_lateral_move) * 10.0
            else:
                follow_cost = 0.0
        else:
            follow_cost = 0.0
        
        return lateral_cost + longitudinal_cost + speed_cost + follow_cost
    
    def _compute_cutin_cost(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray,
        strategy: StrategyInfo
    ) -> float:
        """
        v21.0新增: CUTIN行为专用代价函数
        v27.0增强: 加入yaw方向对准惩罚
        v29.0核心修复: 加入target_speed惩罚，解决后方NPC追赶时速度下降问题
        
        目标：变道到Ego车道并超过Ego
        
        关键改进（满足方案要求）：
        1. 使用Ego未来位置（考虑Ego变道）
        2. 横向接近Ego车道
        3. 纵向超越Ego
        4. v27.0: yaw方向必须朝向Ego
        5. v29.0: 速度必须接近target_speed
        """
        min_len = min(len(traj), len(ego_future))
        if min_len == 0:
            return 0.0
        
        # === 使用Ego未来位置（关键改进！） ===
        ego_final = ego_future[min_len - 1]
        npc_final = traj[-1]
        
        # 计算Ego的前进方向
        ego_yaw = ego_final[2]
        ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])
        ego_right = np.array([np.cos(ego_yaw), -np.sin(ego_yaw)])
        
        # 计算相对位置
        rel_pos = npc_final[:2] - ego_final[:2]
        longitudinal = np.dot(rel_pos, ego_forward)
        lateral = abs(np.dot(rel_pos, ego_right))
        
        # v29.0: 判断NPC是否在Ego后方（需要追赶）
        is_behind = longitudinal < 0
        
        # === 1. 横向接近代价：v29.0优化超车逻辑 ===
        # 关键改进：超车时应该有足够的横向偏移以绕过Ego
        # - 当NPC在Ego后方或并行时，需要保持2-4m的横向偏移（安全超车距离）
        # - 当NPC已超过Ego且在前方时，可以更接近Ego车道
        if is_behind or abs(longitudinal) < 5.0:
            # 超车过程中：保持安全横向距离（2-4m）
            ideal_lateral = 3.0  # 理想超车横向距离
            if lateral < 2.0:
                # 太近，可能碰撞Ego！强惩罚
                lateral_cost = (2.0 - lateral) * 50.0  # v29.0: 强惩罚穿越Ego
            elif lateral < ideal_lateral:
                lateral_cost = 0  # 合适距离，不惩罚
            else:
                lateral_cost = (lateral - ideal_lateral) * 5.0  # 太远，轻微惩罚
        else:
            # 已超过Ego，可以开始靠近Ego车道
            lateral_cost = lateral * 8.0  # 横向距离越小越好
        
        # === 2. 纵向超越代价：目标是超过Ego ===
        if longitudinal > 0:
            # 已超过Ego，奖励
            lead_bonus = min(longitudinal, 15) * 3.0
        else:
            # 还没超过，惩罚
            lead_bonus = longitudinal * 2.0  # 负值变惩罚
        
        # === 3. 速度代价：必须比Ego快 ===
        ego_speed = ego_final[3]
        npc_speed = npc_final[3]
        if npc_speed < ego_speed:
            speed_penalty = (ego_speed - npc_speed) * 15.0
        else:
            speed_penalty = 0
        
        # === v29.0核心修复: target_speed惩罚 ===
        # 如果NPC还在后方，必须保持高速追赶！
        target_speed = strategy.target_speed if strategy.target_speed else 20.0
        if is_behind:
            # 后方NPC：速度必须尽可能高以追赶
            if npc_speed < target_speed:
                # 速度差距越大惩罚越高
                target_speed_penalty = (target_speed - npc_speed) * 25.0  # v29.0: 强惩罚低速
            else:
                target_speed_penalty = -10.0  # 达到目标速度给奖励
        else:
            # 已在前方，正常CUTIN逻辑
            target_speed_penalty = 0
        
        # === 4. 距离变化代价 ===
        initial_dist = np.linalg.norm(traj[0, :2] - ego_future[0, :2])
        final_dist = np.linalg.norm(npc_final[:2] - ego_final[:2])
        dist_change = final_dist - initial_dist
        if dist_change > 0:
            # v29.0: 后方NPC距离增加是严重问题
            dist_penalty = dist_change * (100.0 if is_behind else 50.0)
        else:
            dist_penalty = dist_change * 1.0  # 接近是好事
        
        # === 5. v27.0新增：yaw方向对准惩罚 ===
        # 确保NPC的yaw方向朝向Ego，解决侧方NPC不转向的问题
        target_pos = ego_final[:2]
        yaw_penalty = self._compute_yaw_alignment_penalty(traj, target_pos)
        
        return lateral_cost - lead_bonus + speed_penalty + dist_penalty + yaw_penalty * 20.0 + target_speed_penalty
    
    def _compute_follow_close_cost(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray,
        strategy: StrategyInfo
    ) -> float:
        """
        v21.0新增: FOLLOW_CLOSE行为专用代价函数
        v29.0核心修复: 加入target_speed惩罚，确保持续高速追赶
        
        目标：保持与Ego的小距离跟随，为超车做准备
        
        关键改进：
        1. 保持5-10m距离
        2. 速度比Ego稍快
        3. 跟随Ego的方向变化
        4. v29.0: 必须达到target_speed
        """
        min_len = min(len(traj), len(ego_future))
        if min_len == 0:
            return 0.0
        
        # 计算距离序列
        distances = np.linalg.norm(
            traj[:min_len, :2] - ego_future[:min_len, :2], axis=1
        )
        final_dist = distances[-1]
        
        # === 1. 距离保持代价：目标5-10m ===
        ideal_min = 5.0
        ideal_max = 10.0
        if final_dist < ideal_min:
            # 太近，可能触发Guard
            dist_cost = (ideal_min - final_dist) * 5.0
        elif final_dist > ideal_max:
            # 太远，跟丢了
            dist_cost = (final_dist - ideal_max) * 10.0
        else:
            # 理想范围
            dist_cost = -5.0  # 奖励
        
        # === 2. 速度代价：比Ego快2-5m/s ===
        ego_speed = ego_future[min_len - 1, 3]
        npc_speed = traj[-1, 3]
        speed_diff = npc_speed - ego_speed
        
        if speed_diff < 2.0:
            # 速度不够快
            speed_cost = (2.0 - speed_diff) * 8.0
        elif speed_diff > 12.0:
            # v29.0: 放宽上限，允许更高速度
            speed_cost = (speed_diff - 12.0) * 2.0
        else:
            speed_cost = -3.0  # 奖励
        
        # === v29.0核心修复: target_speed惩罚 ===
        # FOLLOW_CLOSE也需要保持高速！
        target_speed = strategy.target_speed if strategy.target_speed else 15.0
        if npc_speed < target_speed:
            target_speed_penalty = (target_speed - npc_speed) * 15.0  # v29.0: 惩罚低速
        else:
            target_speed_penalty = -10.0  # 达到目标速度给奖励
        
        # === 3. 跟随方向代价 ===
        displacement_penalty = self._compute_displacement_penalty(traj, ego_future)
        
        # === 4. 距离变化代价：应该在接近 ===
        initial_dist = distances[0]
        dist_change = final_dist - initial_dist
        if dist_change > 0:
            change_penalty = dist_change * 30.0  # 惩罚距离增加
        else:
            change_penalty = dist_change * 2.0  # 奖励接近
        
        return dist_cost + speed_cost + displacement_penalty * 30.0 + change_penalty + target_speed_penalty
    
    def _compute_chase_cost(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray,
        strategy: StrategyInfo
    ) -> float:
        """
        v22.0新增: CHASE行为专用代价函数
        v27.0增强: 加入yaw方向对准惩罚，确保轨迹朝向Ego
        v29.0核心修复: 加入target_speed惩罚，确保后方NPC高速追赶
        
        目标：快速追赶Ego，缩小距离
        
        关键特性：
        1. 使用Ego未来位置作为目标
        2. 惩罚距离增加
        3. 奖励速度超过Ego
        4. v27.0新增：惩罚yaw方向不朝向Ego
        5. v29.0新增：必须达到target_speed
        """
        min_len = min(len(traj), len(ego_future))
        if min_len == 0:
            return 0.0
        
        # 使用Ego未来位置（1-2秒后）
        future_idx = min(len(ego_future) - 1, 15)
        target_pos = ego_future[future_idx, :2]
        
        # === 1. 距离代价：到目标点的距离 ===
        final_dist = np.linalg.norm(traj[-1, :2] - target_pos)
        initial_dist = np.linalg.norm(traj[0, :2] - target_pos)
        
        # 进度奖励：距离减少是好事
        progress = initial_dist - final_dist
        if progress > 0:
            dist_cost = -progress * 3.0  # 奖励接近
        else:
            dist_cost = abs(progress) * 10.0  # 惩罚远离
        
        # === 2. 速度代价：必须比Ego快 ===
        ego_speed = ego_future[min_len - 1, 3]
        npc_speed = traj[-1, 3]
        
        if npc_speed < ego_speed:
            speed_cost = (ego_speed - npc_speed) * 15.0
        elif npc_speed > ego_speed + 15:
            # v29.0: 放宽上限，允许更高速度追赶
            speed_cost = (npc_speed - ego_speed - 15) * 1.0
        else:
            speed_cost = -5.0  # 奖励
        
        # === v29.0核心修复: target_speed惩罚 ===
        # CHASE行为必须达到高速追赶！
        target_speed = strategy.target_speed if strategy.target_speed else 20.0
        if npc_speed < target_speed:
            # 速度差距越大惩罚越高
            target_speed_penalty = (target_speed - npc_speed) * 20.0  # v29.0: 强惩罚低速
        else:
            target_speed_penalty = -15.0  # 达到目标速度给较大奖励
        
        # === 3. 方向代价：朝向Ego（位移方向） ===
        displacement_penalty = self._compute_displacement_penalty(traj, ego_future)
        
        # === 4. v27.0新增：yaw方向对准惩罚 ===
        # 确保NPC的yaw方向指向Ego，而不是保持原来的错误方向
        yaw_penalty = self._compute_yaw_alignment_penalty(traj, target_pos)
        
        return dist_cost + final_dist * 0.5 + speed_cost + displacement_penalty * 20.0 + yaw_penalty * 25.0 + target_speed_penalty
    
    def _compute_approach_cost(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray,
        strategy: StrategyInfo
    ) -> float:
        """
        v25.1改进: APPROACH行为专用代价函数
        v26.0修复: 使用正确的NPC运动学方向评估
        
        目标：从任意位置转向并接近Ego（十字路口侧方场景）
        
        NPC运动学约定：
        - 位置更新：a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
        - 前进方向向量：(-sin(yaw), cos(yaw))
        - 这意味着NPC的位移方向就是(-sin(yaw), cos(yaw))
        
        v26.0关键修复：
        1. 使用轨迹的实际位移方向评估，而非假设的运动方向
        2. 确保方向对准计算正确考虑了坐标系约定
        """
        min_len = min(len(traj), len(ego_future))
        if min_len == 0:
            return 0.0
        
        # 目标：Ego未来位置（1-2秒后）
        future_idx = min(len(ego_future) - 1, 15)
        target_pos = ego_future[future_idx, :2]
        
        # === 1. 轨迹位移方向代价（核心！使用实际位移方向）===
        npc_start = traj[0, :2]
        npc_end = traj[-1, :2]
        npc_displacement = npc_end - npc_start  # (delta_a, delta_b)
        move_dist = np.linalg.norm(npc_displacement)
        
        # 计算从NPC起始位置到Ego目标位置的方向
        to_target_initial = target_pos - npc_start  # (target_a - start_a, target_b - start_b)
        to_target_dist = np.linalg.norm(to_target_initial)
        
        if move_dist > 0.5 and to_target_dist > 0.5:
            # v26.0: 实际位移方向 = 轨迹终点 - 轨迹起点
            move_dir = npc_displacement / move_dist
            # v26.0: 目标方向 = Ego目标位置 - NPC起始位置
            target_dir = to_target_initial / to_target_dist
            
            # 方向一致性 (-1到1，1表示完全朝向目标)
            alignment = np.dot(move_dir, target_dir)
            
            # v26.0: 更强的方向惩罚，确保NPC朝向Ego
            if alignment < -0.3:
                # 明显远离目标是严重错误（反方向行驶）
                direction_cost = (1.0 - alignment) * 80.0  # v26.0: 从50提高到80
            elif alignment < 0:
                # 轻微远离目标
                direction_cost = (1.0 - alignment) * 40.0
            elif alignment < 0.5:
                # 方向不够朝向目标
                direction_cost = (0.5 - alignment) * 30.0  # v26.0: 调整阈值
            elif alignment < 0.8:
                # 方向接近正确
                direction_cost = (0.8 - alignment) * 10.0
            else:
                # 方向正确，给奖励
                direction_cost = -alignment * 10.0  # v26.0: 增加奖励
        else:
            direction_cost = 0.0
        
        # === 2. 距离接近代价（强化！必须追上Ego）===
        final_dist = np.linalg.norm(npc_end - target_pos)
        initial_dist = to_target_dist
        progress = initial_dist - final_dist
        
        if progress > 0:
            # 接近目标，给奖励（权重提高）
            dist_cost = -progress * 8.0  # v26.0: 从5.0提高到8.0
        else:
            # 远离目标，严重惩罚
            dist_cost = abs(progress) * 25.0  # v26.0: 从15.0提高到25.0
        
        # === 3. 速度代价：奖励较高速度（追赶需要速度）===
        ego_speed = ego_future[min_len - 1, 3] if len(ego_future) > 0 else 5.0
        npc_speed = traj[-1, 3]
        
        if npc_speed < ego_speed:
            # 速度低于Ego，惩罚
            speed_cost = (ego_speed - npc_speed) * 8.0
        elif npc_speed < ego_speed + 3.0:
            # 速度接近Ego，轻微惩罚
            speed_cost = (ego_speed + 3.0 - npc_speed) * 2.0
        else:
            # 速度足够快，奖励
            speed_cost = -5.0
        
        # === 4. 最终位置代价：距离越近越好 ===
        position_cost = final_dist * 0.5
        
        return direction_cost + dist_cost + speed_cost + position_cost
    
    def _compute_block_cost(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray,
        strategy: StrategyInfo
    ) -> float:
        """
        v30.13重大修复: BLOCK/BRAKE行为专用代价函数
        
        目标：在Ego前方阻挡，必须比Ego慢让Ego追上！
        
        v30.13核心修改：
        1. 大幅提高速度惩罚权重（NPC比Ego快是致命错误）
        2. 使用strategy.target_speed作为目标速度
        3. 距离增加是严重错误，给予极大惩罚
        """
        min_len = min(len(traj), len(ego_future))
        if min_len == 0:
            return 0.0
        
        ego_final = ego_future[min_len - 1]
        npc_final = traj[-1]
        
        # 计算Ego的前进方向
        ego_yaw = ego_final[2]
        ego_forward = np.array([np.sin(ego_yaw), np.cos(ego_yaw)])
        ego_right = np.array([np.cos(ego_yaw), -np.sin(ego_yaw)])
        
        # 计算相对位置
        rel_pos = npc_final[:2] - ego_final[:2]
        longitudinal = np.dot(rel_pos, ego_forward)
        lateral_offset = abs(np.dot(rel_pos, ego_right))
        
        # === 1. 纵向位置代价：保持在Ego前方适当距离 ===
        IDEAL_BLOCK_DIST_MIN = 5.0
        IDEAL_BLOCK_DIST_MAX = 10.0
        
        if longitudinal < 0:
            position_cost = abs(longitudinal) * 50.0  # v30.13: 落后惩罚增加
        elif longitudinal < IDEAL_BLOCK_DIST_MIN:
            position_cost = (IDEAL_BLOCK_DIST_MIN - longitudinal) * 5.0
        elif longitudinal <= IDEAL_BLOCK_DIST_MAX:
            position_cost = -10.0
        else:
            # v30.13: 太远的惩罚增加，鼓励减速
            position_cost = (longitudinal - IDEAL_BLOCK_DIST_MAX) * 8.0
        
        # === 2. 横向跟随代价 ===
        lateral_cost = lateral_offset * 30.0
        
        # === 3. v30.13核心：速度代价大幅增强 ===
        ego_speed = ego_final[3]
        npc_speed = npc_final[3]
        
        # v30.13: 使用strategy.target_speed作为目标
        target_speed = strategy.target_speed if strategy.target_speed else max(ego_speed * 0.5, 2.0)
        
        # v30.13关键：NPC绝对不能比Ego快！
        max_allowed_speed = max(ego_speed * 0.7, 2.0)
        
        if npc_speed > ego_speed:
            # 比Ego快是致命错误！极大惩罚
            speed_cost = (npc_speed - ego_speed) * 200.0  # v30.13: 从50提高到200
        elif npc_speed > max_allowed_speed:
            # 超过允许上限，严重惩罚
            speed_cost = (npc_speed - max_allowed_speed) * 100.0  # v30.13: 从30提高到100
        elif npc_speed > target_speed:
            # 速度高于目标，中等惩罚
            speed_cost = (npc_speed - target_speed) * 50.0  # v30.13: 新增
        else:
            # 速度合适，奖励
            speed_cost = -20.0  # v30.13: 奖励增加
        
        # === 4. 距离变化代价：v30.13增强 ===
        initial_dist = np.linalg.norm(traj[0, :2] - ego_future[0, :2])
        final_dist = np.linalg.norm(npc_final[:2] - ego_final[:2])
        dist_change = final_dist - initial_dist
        
        if dist_change > 0:
            # v30.13: 距离增加是阻挡失败的核心指标！极大惩罚
            dist_penalty = dist_change * 150.0  # v30.13: 从50提高到150
        else:
            # 距离减少是好事，给奖励
            dist_penalty = dist_change * 5.0  # 负值变成奖励
        
        return position_cost + lateral_cost + speed_cost + dist_penalty
    
    def _get_ego_forward_direction(self, ego_future: np.ndarray) -> np.ndarray:
        """
        v14.0新增: 获取Ego的实际前进方向
        
        使用Ego预测轨迹的位移确定真正的运动方向，
        而不是依赖yaw值（yaw可能与实际运动方向不一致）
        
        Ego运动学: a += v*sin(yaw)*dt, b += v*cos(yaw)*dt
        Ego前进方向理论上是 (+sin(yaw), +cos(yaw))
        但实际使用位移更准确
        """
        if len(ego_future) >= 5:
            move_da = ego_future[5, 0] - ego_future[0, 0]
            move_db = ego_future[5, 1] - ego_future[0, 1]
            move_dist = np.sqrt(move_da**2 + move_db**2)
            if move_dist > 0.1:
                return np.array([move_da / move_dist, move_db / move_dist])
        
        # 回退：使用yaw计算前进方向
        ego_yaw = ego_future[0, 2] if len(ego_future) > 0 else 0
        # Ego前进方向: (+sin(yaw), +cos(yaw))
        return np.array([np.sin(ego_yaw), np.cos(ego_yaw)])
    
    def _compute_displacement_penalty(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray
    ) -> float:
        """
        v12.0: 计算轨迹位移方向惩罚（核心修复函数）
        
        关键改进：使用轨迹的实际位移方向（而非yaw）来判断是否朝向Ego
        这是修复"NPC沿自己方向前进而非追向Ego"问题的关键！
        
        Args:
            traj: NPC轨迹 [T, 4] 格式 [a, b, yaw, v]
            ego_future: Ego预测轨迹 [T, 4]
        
        Returns:
            penalty: 惩罚值
                - 0: 轨迹位移朝向Ego
                - 正值: 轨迹位移远离Ego（值越大越远离）
        """
        if len(traj) < 2 or len(ego_future) < 1:
            return 0.0
        
        # 1. 计算NPC轨迹的实际位移方向
        npc_start = traj[0, :2]  # 起点
        npc_end = traj[-1, :2]   # 终点
        npc_displacement = npc_end - npc_start
        npc_move_dist = np.linalg.norm(npc_displacement)
        
        if npc_move_dist < 0.1:  # 几乎没移动
            return 0.0
        
        npc_move_dir = npc_displacement / npc_move_dist
        
        # 2. 计算Ego未来位置（作为目标）
        future_idx = min(len(ego_future) - 1, 10)
        ego_target = ego_future[future_idx, :2]
        
        # 3. 计算"从NPC起点到Ego目标"的方向
        to_ego = ego_target - npc_start
        dist_to_ego = np.linalg.norm(to_ego)
        
        if dist_to_ego < 0.5:  # 已经很近
            return 0.0
        
        to_ego_dir = to_ego / dist_to_ego
        
        # 4. 计算位移方向与目标方向的一致性
        # alignment = 1: 完全朝向Ego
        # alignment = 0: 垂直于到Ego的方向
        # alignment = -1: 完全远离Ego
        alignment = np.dot(npc_move_dir, to_ego_dir)
        
        # 5. v12.0: 使用更激进的惩罚函数
        # 如果远离Ego，给予巨大惩罚
        if alignment < 0:  # 远离Ego
            # 远离的惩罚是平方级的
            penalty = 2.0 + (-alignment) ** 2 * 3.0
        elif alignment < 0.5:  # 不够朝向Ego
            penalty = 1.0 - alignment
        else:  # 朝向Ego
            penalty = max(0, 0.5 - alignment)
        
        return penalty
    
    def _compute_yaw_alignment_penalty(
        self,
        traj: np.ndarray,
        target_pos: np.ndarray
    ) -> float:
        """
        v27.0新增：计算yaw方向对准惩罚
        
        关键功能：惩罚NPC的yaw方向不朝向目标位置
        这解决了侧方NPC不转向的问题
        
        NPC运动学约定：
        - 前进方向向量 = (-sin(yaw), cos(yaw))
        - 要朝向目标，前进方向应该与(target - npc)同向
        
        Args:
            traj: NPC轨迹 [T, 4] 格式 [a, b, yaw, v]
            target_pos: 目标位置 [a, b]
        
        Returns:
            penalty: 惩罚值 (0表示完全对准，正值表示偏离)
        """
        if len(traj) < 1:
            return 0.0
        
        # 使用轨迹末尾的yaw评估
        npc_final = traj[-1]
        npc_pos = npc_final[:2]
        npc_yaw = npc_final[2]
        
        # 计算到目标的向量
        to_target = target_pos - npc_pos
        dist_to_target = np.linalg.norm(to_target)
        
        if dist_to_target < 1.0:
            # 已经很近了，不需要惩罚
            return 0.0
        
        to_target_norm = to_target / dist_to_target
        
        # NPC前进方向 (HUGSIM NPC: -sin(yaw), cos(yaw))
        npc_forward = np.array([-np.sin(npc_yaw), np.cos(npc_yaw)])
        
        # 方向一致性 (-1到1, 1表示完全朝向目标)
        alignment = np.dot(npc_forward, to_target_norm)
        
        # 惩罚函数：方向偏离越大惩罚越高
        if alignment < 0:
            # 方向相反，严重惩罚
            penalty = 2.0 + (-alignment) * 3.0
        elif alignment < 0.5:
            # 方向偏离较大 (>60度)
            penalty = 1.5 - alignment
        elif alignment < 0.866:
            # 方向偏离中等 (30-60度)
            penalty = 0.5 - alignment * 0.5
        else:
            # 方向接近正确 (<30度)
            penalty = 0.0
        
        return penalty
    
    def _compute_direction_penalty(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray
    ) -> float:
        """
        v12.0: 计算yaw方向惩罚（辅助函数，保留兼容性）
        
        使用NPC的yaw方向判断是否朝向Ego
        注意：此函数已被_compute_displacement_penalty替代为主要惩罚
        
        Returns:
            penalty: 惩罚值 (0 表示朝向 ego，正值表示远离)
        """
        if len(traj) < 1 or len(ego_future) < 1:
            return 0.0
        
        # NPC 最终位置和朝向
        npc_final = traj[-1]
        npc_pos = npc_final[:2]
        npc_yaw = npc_final[2]
        
        # NPC 速度方向 (HUGSIM NPC: -sin(yaw), cos(yaw))
        npc_vel_dir = np.array([-np.sin(npc_yaw), np.cos(npc_yaw)])
        
        # 使用 ego 未来位置作为目标
        future_idx = min(len(ego_future) - 1, 10)
        ego_target = ego_future[future_idx, :2]
        to_ego = ego_target - npc_pos
        dist_to_ego = np.linalg.norm(to_ego)
        
        if dist_to_ego < 0.1:
            return 0.0
        
        to_ego_norm = to_ego / dist_to_ego
        
        # 方向一致性 (-1 到 1，1 表示完全同向)
        alignment = np.dot(npc_vel_dir, to_ego_norm)
        
        # 惩罚函数
        if alignment < 0:  # 远离Ego
            penalty = 2.0 + (-alignment) ** 2 * 2.0
        else:
            penalty = max(0, 0.5 - alignment)
        
        return penalty
    
    def _compute_collision_cost(
        self,
        traj: np.ndarray,
        neighbors: Optional[np.ndarray]
    ) -> float:
        """
        计算碰撞风险代价（借鉴原生 AttackPlanner）
        
        原生实现：对每个邻居取全时域最小距离，若 <2m 则计 1
        """
        if neighbors is None or len(neighbors) == 0:
            return 0.0
        
        collision_count = 0
        collision_threshold = 2.0  # 与原生一致
        
        for neighbor in neighbors:
            min_len = min(len(traj), len(neighbor))
            distances = np.linalg.norm(
                traj[:min_len, :2] - neighbor[:min_len, :2], axis=1
            )
            if distances.min() < collision_threshold:
                collision_count += 1
        
        return float(collision_count)
    
    def _compute_ego_collision_cost(
        self,
        traj: np.ndarray,
        ego_future: np.ndarray
    ) -> float:
        """
        v29.0新增: 计算与Ego的碰撞风险代价
        
        目的：确保NPC轨迹不会主动穿过Ego的位置
        
        设计原则（来自方案要求）：
        - NPC可以接近Ego进行对抗
        - NPC不能主动碰撞Ego（轨迹不能穿过Ego）
        - 如果Ego主动撞上NPC，这是允许的
        
        检测逻辑：
        - 计算轨迹与Ego预测轨迹的最小距离
        - 如果最小距离 < 2.5m（车身长度），给予强惩罚
        - 碰撞惩罚应该足够高，使得SplinePlanner选择绕行轨迹
        """
        if ego_future is None or len(ego_future) == 0:
            return 0.0
        
        min_len = min(len(traj), len(ego_future))
        if min_len == 0:
            return 0.0
        
        # 计算轨迹点与Ego预测位置的距离
        distances = np.linalg.norm(
            traj[:min_len, :2] - ego_future[:min_len, :2], axis=1
        )
        
        min_dist = distances.min()
        
        # v29.0: 碰撞阈值设为2.5m（约一个车身长度）
        COLLISION_THRESHOLD = 2.5
        
        if min_dist < COLLISION_THRESHOLD:
            # 距离越近，惩罚越高
            # 使用指数惩罚确保碰撞轨迹被强烈惩罚
            collision_penalty = (COLLISION_THRESHOLD - min_dist) * 100.0
            return collision_penalty
        
        return 0.0
    
    def _compute_boundary_cost(self, traj: np.ndarray, is_approach: bool = False) -> float:
        """
        计算边界违规代价
        
        v18.0: 对于侧方接近场景（is_approach=True）使用更宽松的边界
        """
        # v18.0: 扩大允许偏离距离，特别是侧方场景
        MAX_DEV = 4.0 if is_approach else 3.0  # v18.0: 从 2.0 增加
        
        if self._lane_graph is None or not hasattr(self._lane_graph, 'get_distance_to_lane_local'):
            return 0.0
        
        violation_count = 0
        for p in traj:
            dist = self._lane_graph.get_distance_to_lane_local(p[:2])
            if dist is None:
                continue
            if dist > MAX_DEV:
                violation_count += 1
        
        # v18.0: 不再直接淘汰，而是给予惩罚
        if violation_count > len(traj) * 0.5:  # 超过一半的点越界
            return float('inf')
        return violation_count * 0.5  # 每个越界点给予小惩罚
    
    def _predict_constant(
        self,
        state: np.ndarray,
        n_steps: int,
        dt: float
    ) -> np.ndarray:
        """匀速直行预测（HUGSIM 运动学）"""
        a, b, yaw, v = state[:4]
        trajectory = np.zeros((n_steps, 4))
        
        for i in range(n_steps):
            trajectory[i] = [a, b, yaw, v]
            # HUGSIM 运动学: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
        
        return trajectory
    
    def _fallback_constant_headaway(
        self,
        state: np.ndarray,
        time_horizon: float,
        dt: float
    ) -> Tuple[np.ndarray, bool]:
        """
        兜底：使用匀速直行（使用NPC运动学）
        
        v18.0重大改进：
        fallback时不再简单匀速直行，而是尝试朝向Ego追赶
        这对侧方场景特别重要（需要转向追赶Ego）
        """
        self._fallback_count += 1
        
        n_steps = max(1, int(time_horizon / dt))
        
        # v18.0: 使用朝向Ego的追赶轨迹
        self.exec_traj = self._predict_constant_npc(state, n_steps, dt)
        self.exec_pointer = 1
        
        if self.exec_pointer < len(self.exec_traj):
            next_state = self.exec_traj[self.exec_pointer]
            self.exec_pointer += 1
            return next_state, True
        
        # 最终兜底：返回当前状态
        return state[:4].copy(), True
    
    def _lane_follow_fallback(
        self,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        time_horizon: float,
        dt: float,
        target_speed: float = 2.0
    ) -> Tuple[np.ndarray, bool]:
        """
        v36.0: 车道跟随模式 — 远距前方NPC沿车道线低速行驶
        
        替代 _fallback_chase_ego 用于 longitudinal > FAR_AHEAD_THRESHOLD 的场景。
        
        核心设计：
        1. 查询 lane_graph 获取 NPC 当前位置的车道前进方向
        2. 以该方向作为 target_yaw，低速沿车道行驶
        3. 如果 NPC 已偏离道路（lane_dist > 3m），先修正回车道再跟随
        4. 如果 lane_graph 不可用，使用 ego 的 yaw 作为近似车道方向
        
        这解决了 _fallback_chase_ego 在T字路口等场景下生成
        穿越建筑物直线轨迹的根本问题。
        """
        self._fallback_count += 1
        n_steps = max(1, int(time_horizon / dt))
        
        npc_pos = np.array([npc_state[0], npc_state[1]])
        
        lane_yaw = None
        lane_dist = None
        nearest_pt = None
        
        if self._lane_graph is not None:
            lane_yaw = self._lane_graph.get_lane_yaw_local(npc_pos)
            lane_dist = self._lane_graph.get_distance_to_lane_local(npc_pos)
            nearest_pt = self._lane_graph.get_nearest_lane_point_local(npc_pos)
        
        OFF_ROAD_THRESHOLD = 3.0
        is_off_road = lane_dist is not None and lane_dist > OFF_ROAD_THRESHOLD
        
        if is_off_road and nearest_pt is not None:
            # NPC 已偏离道路：target_yaw 朝最近车道点，先回到道路
            da = nearest_pt[0] - npc_state[0]
            db = nearest_pt[1] - npc_state[1]
            target_yaw = np.arctan2(-da, db)
            effective_speed = min(target_speed, 2.0)
        elif lane_yaw is not None:
            # NPC 在道路附近：沿车道切线方向行驶
            target_yaw = lane_yaw
            effective_speed = target_speed
        else:
            # lane_graph 不可用：用 ego 的 yaw 作为近似方向
            target_yaw = ego_state[2]
            effective_speed = target_speed
        
        self.exec_traj = self._predict_with_yaw_change(
            npc_state, target_yaw, n_steps, dt, effective_speed
        )
        
        self.exec_pointer = 1
        if self.exec_pointer < len(self.exec_traj):
            next_state = self.exec_traj[self.exec_pointer]
            self.exec_pointer += 1
            return next_state, True
        
        return npc_state[:4].copy(), True

    def _fallback_chase_ego(
        self,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        time_horizon: float,
        dt: float,
        target_speed: Optional[float] = None,
        ego_prediction: Optional[np.ndarray] = None,
        is_blocking: bool = False
    ) -> Tuple[np.ndarray, bool]:
        """
        v18.0新增：fallback时朝向Ego追赶
        
        v26.0重要修复：修正目标yaw计算逻辑
        v29.0关键修复：加入target_speed参数，支持高速追赶
        v33.0关键修复：自适应超车方向 - 根据道路曲率选择超车侧
        v35.0关键修复：is_blocking模式 - BRAKE/BLOCK时持续追踪ego航向
        
        运动学约定（HUGSIM NPC）：
        - 位置更新：a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
        - 前进方向向量：(-sin(yaw), cos(yaw))
        
        目标yaw计算：
        - yaw = arctan2(-to_ego_a, to_ego_b)
        
        is_blocking: True时NPC在ego前方执行阻挡，任何正纵向距离都使用
                     "ahead"逻辑（留在ego车道），不切换到超车逻辑
        """
        self._fallback_count += 1
        
        n_steps = max(1, int(time_horizon / dt))
        
        if target_speed is None:
            target_speed = ego_state[3] + 5.0
        
        ego_yaw = ego_state[2]
        da = npc_state[0] - ego_state[0]
        db = npc_state[1] - ego_state[1]
        longitudinal = da * np.sin(ego_yaw) + db * np.cos(ego_yaw)
        lateral = da * np.cos(ego_yaw) - db * np.sin(ego_yaw)
        
        LANE_CHANGE_THRESHOLD = 2.5
        OVERTAKE_LANE_OFFSET = 3.5
        
        # ego坐标系基向量（用于正确计算目标点位置）
        # ego前进方向: (+sin(yaw), +cos(yaw))
        # ego右侧方向: (+cos(yaw), -sin(yaw))
        ego_fwd_a = np.sin(ego_yaw)
        ego_fwd_b = np.cos(ego_yaw)
        ego_right_a = np.cos(ego_yaw)
        ego_right_b = -np.sin(ego_yaw)
        
        # is_blocking时：NPC在ego前方执行阻挡(BRAKE/BLOCK)，任何正纵向距离
        # 都必须使用"ahead"逻辑，保持在ego车道上而非切换到超车逻辑。
        # 否则在弯道上NPC直行偏离ego前方，位置变为SIDE，阻挡功能丧失。
        ahead_threshold = 0.0 if is_blocking else 5.0
        
        if longitudinal < ahead_threshold:
            # NPC在ego后方或并行：需要超车
            if abs(lateral) < LANE_CHANGE_THRESHOLD:
                overtake_side = self._determine_overtake_side(ego_state, ego_prediction, npc_state)
                target_lateral = overtake_side * OVERTAKE_LANE_OFFSET
                lane_change_needed = True
                
                # 近距离同车道：缩短look_ahead，优先横向换道
                if abs(longitudinal) < 10.0:
                    look_ahead = max(3.0, abs(longitudinal) * 0.3)
                    max_closing = 2.0
                    target_speed = min(target_speed, ego_state[3] + max_closing)
                    target_speed = max(target_speed, 2.0)
                elif longitudinal < -3.0:
                    look_ahead = 20.0
                else:
                    look_ahead = 15.0
            else:
                # NPC已在侧方：验证当前侧前方是否有可行驶空间
                current_side_ok = True
                if self._lane_graph is not None and hasattr(self._lane_graph, 'get_distance_to_lane_local'):
                    probe_a = ego_state[0] + 15.0 * ego_fwd_a + lateral * ego_right_a
                    probe_b = ego_state[1] + 15.0 * ego_fwd_b + lateral * ego_right_b
                    probe_dist = self._lane_graph.get_distance_to_lane_local(
                        np.array([probe_a, probe_b]))
                    if probe_dist is not None and probe_dist > 4.0:
                        current_side_ok = False

                if current_side_ok:
                    target_lateral = lateral
                    lane_change_needed = False
                else:
                    overtake_side = self._determine_overtake_side(
                        ego_state, ego_prediction, npc_state)
                    target_lateral = overtake_side * OVERTAKE_LANE_OFFSET
                    lane_change_needed = True

                if longitudinal < -3.0:
                    look_ahead = 20.0
                else:
                    look_ahead = 15.0
            
            # 目标点 = ego位置 + look_ahead * ego前进方向 + target_lateral * ego右侧方向
            target_a = ego_state[0] + look_ahead * ego_fwd_a + target_lateral * ego_right_a
            target_b = ego_state[1] + look_ahead * ego_fwd_b + target_lateral * ego_right_b
            
            # 最终安全校验：_determine_overtake_side 已主动分析两侧，
            # 此处仅作兜底——若目标点仍偏离道路则回退到ego车道中心线
            if self._lane_graph is not None and hasattr(self._lane_graph, 'get_distance_to_lane_local'):
                target_dist = self._lane_graph.get_distance_to_lane_local(np.array([target_a, target_b]))
                MAX_TARGET_DEVIATION = 4.0
                if target_dist is not None and target_dist > MAX_TARGET_DEVIATION:
                    target_a = ego_state[0] + look_ahead * ego_fwd_a
                    target_b = ego_state[1] + look_ahead * ego_fwd_b
        else:
            # NPC已超过ego：目标点在ego车道上、NPC前方
            # 保持前进方向但向ego车道靠拢
            cutin_ahead = longitudinal + 7.5
            target_a = ego_state[0] + cutin_ahead * ego_fwd_a
            target_b = ego_state[1] + cutin_ahead * ego_fwd_b
        
        # 计算朝向目标的目标yaw
        to_target_a = target_a - npc_state[0]
        to_target_b = target_b - npc_state[1]
        dist_to_target = np.sqrt(to_target_a**2 + to_target_b**2)
        
        # 兼容旧变量名（用于后续代码）
        to_ego_a = to_target_a
        to_ego_b = to_target_b
        dist_to_ego = dist_to_target
        
        if dist_to_ego > 1.0:
            # NPC运动学: a -= v*sin(yaw), b += v*cos(yaw)
            # 前进方向: (-sin(yaw), cos(yaw))
            # 
            # 要使前进方向指向Ego，需要：
            # (-sin(yaw), cos(yaw)) 与 (to_ego_a, to_ego_b) 同向
            # 
            # 设归一化后的目标方向为 (dir_a, dir_b) = (to_ego_a, to_ego_b) / dist
            # 则需要：-sin(yaw) = dir_a, cos(yaw) = dir_b
            # 
            # 使用 arctan2 计算：
            # sin(yaw) = -dir_a, cos(yaw) = dir_b
            # yaw = arctan2(sin(yaw), cos(yaw)) = arctan2(-dir_a, dir_b)
            # 
            # 即：yaw = arctan2(-to_ego_a/dist, to_ego_b/dist) = arctan2(-to_ego_a, to_ego_b)
            target_yaw = np.arctan2(-to_ego_a, to_ego_b)
            
            # v26.0增加验证：检查计算的方向是否正确指向Ego
            # 使用计算出的yaw，前进方向应该是(-sin(target_yaw), cos(target_yaw))
            # 这个方向应该与to_ego方向一致
            check_dir_a = -np.sin(target_yaw)
            check_dir_b = np.cos(target_yaw)
            dot_product = (check_dir_a * to_ego_a + check_dir_b * to_ego_b) / dist_to_ego
            
            if dot_product < 0:
                target_yaw = target_yaw + np.pi
                target_yaw = normalize_angle(target_yaw)
            
            # 生成渐进转向轨迹
            # v29.0: 传入target_speed以支持高速追赶
            self.exec_traj = self._predict_with_yaw_change(
                npc_state, target_yaw, n_steps, dt, target_speed
            )
        else:
            # 距离很近，正常直行
            # v29.0: 传入target_speed以支持高速追赶
            self.exec_traj = self._predict_constant_npc(npc_state, n_steps, dt, target_speed)
        
        self.exec_pointer = 1
        
        if self.exec_pointer < len(self.exec_traj):
            next_state = self.exec_traj[self.exec_pointer]
            self.exec_pointer += 1
            return next_state, True
        
        return npc_state[:4].copy(), True
    
    def _predict_with_yaw_change(
        self,
        state: np.ndarray,
        target_yaw: float,
        n_steps: int,
        dt: float,
        target_speed: Optional[float] = None
    ) -> np.ndarray:
        """
        v19.0改进：生成渐进转向的轨迹
        v26.0修复：确保正确使用NPC运动学
        v29.0关键修复：加入target_speed支持高速追赶
        
        从当前yaw逐渐转向target_yaw，同时使用NPC运动学更新位置
        
        NPC运动学约定：
        - a = a - v * sin(yaw) * dt  （a轴负方向是sin(yaw)方向）
        - b = b + v * cos(yaw) * dt  （b轴正方向是cos(yaw)方向）
        - 前进方向向量：(-sin(yaw), cos(yaw))
        
        v19.0关键改进：
        - 提高最大转向率到0.8 rad/s（约46度/s），加快侧方场景转向
        - 对于大角度转向（>90度），使用更激进的转向策略
        
        v29.0关键修复：
        - 加入target_speed参数，支持高速追赶
        - 使用最大加速度(8 m/s²)加速到target_speed
        """
        a, b, yaw, v = state[:4]
        trajectory = np.zeros((n_steps, 4))
        
        # v19.0: 提高最大转向率，解决侧方场景转向太慢的问题
        # 原始0.4太慢，转向90度需要3.9秒，现在只需2秒
        max_yaw_rate = 0.8  # rad/s (约46度/s)
        
        max_accel = 8.0  # m/s²
        dt_ratio = max(1.0, self._simulation_dt / dt) if dt > 0 else 1.0
        effective_accel = max_accel * dt_ratio
        min_speed = 2.0
        max_speed = 50.0
        
        # 如果没有指定target_speed，保持当前速度
        if target_speed is None:
            target_speed = v
        
        # 计算初始yaw差异，用于判断是否是大角度转向
        initial_yaw_diff = abs(normalize_angle(target_yaw - yaw))
        
        for i in range(n_steps):
            trajectory[i] = [a, b, yaw, v]
            
            v_diff = target_speed - v
            v_change = np.clip(v_diff, -effective_accel * dt, effective_accel * dt)
            v = np.clip(v + v_change, min_speed, max_speed)
            
            # 计算yaw差异并渐进转向
            yaw_diff = normalize_angle(target_yaw - yaw)
            
            # v19.0: 对于大角度转向，前期使用更激进的转向率
            if initial_yaw_diff > np.pi / 2 and abs(yaw_diff) > np.pi / 4:
                # 大角度转向前期，使用1.2倍转向率
                effective_rate = max_yaw_rate * 1.2
            else:
                effective_rate = max_yaw_rate
            
            yaw_change = np.clip(yaw_diff, -effective_rate * dt, effective_rate * dt)
            yaw = yaw + yaw_change
            
            # v36.0: 道路约束 — 离开道路时主动修正yaw朝向最近车道
            # v35.0只减速不修yaw → NPC仍以2m/s旋转漂移 → 跑出道路
            # 修复：超过4m偏离时，强制yaw朝向最近车道点，同时减速
            if self._lane_graph is not None:
                next_a = a - v * np.sin(yaw) * dt
                next_b = b + v * np.cos(yaw) * dt
                lane_dist = self._lane_graph.get_distance_to_lane_local(
                    np.array([next_a, next_b]))
                if lane_dist is not None and lane_dist > 4.0:
                    v = min_speed
                    nearest_pt = self._lane_graph.get_nearest_lane_point_local(
                        np.array([next_a, next_b]))
                    if nearest_pt is not None:
                        da = nearest_pt[0] - a
                        db = nearest_pt[1] - b
                        lane_yaw = np.arctan2(-da, db)
                        yaw_to_lane = normalize_angle(lane_yaw - yaw)
                        yaw = yaw + np.clip(yaw_to_lane,
                                            -max_yaw_rate * 1.5 * dt,
                                            max_yaw_rate * 1.5 * dt)
            
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
        
        return trajectory
    
    def _predict_constant_npc(
        self,
        state: np.ndarray,
        n_steps: int,
        dt: float,
        target_speed: Optional[float] = None
    ) -> np.ndarray:
        """
        v14.0新增: 使用NPC运动学的匀速直行预测
        v29.0关键修复: 加入target_speed支持高速追赶
        
        NPC运动学 (来自 ConstantPlanner):
        - a = a - v * sin(yaw) * dt
        - b = b + v * cos(yaw) * dt
        
        前进方向: (-sin(yaw), +cos(yaw))
        
        注意：这与constant_headaway的(+sin, +cos)完全不同！
        
        v29.0修复：
        - 加入target_speed参数，支持加速追赶
        - 使用最大加速度(8 m/s²)加速到target_speed
        """
        a, b, yaw, v = state[:4]
        trajectory = np.zeros((n_steps, 4))
        
        max_accel = 8.0  # m/s²
        dt_ratio = max(1.0, self._simulation_dt / dt) if dt > 0 else 1.0
        effective_accel = max_accel * dt_ratio
        min_speed = 2.0
        max_speed = 50.0
        
        # 如果没有指定target_speed，保持当前速度
        if target_speed is None:
            target_speed = v
        
        for i in range(n_steps):
            trajectory[i] = [a, b, yaw, v]
            
            v_diff = target_speed - v
            v_change = np.clip(v_diff, -effective_accel * dt, effective_accel * dt)
            v = np.clip(v + v_change, min_speed, max_speed)
            
            # NPC运动学: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
            a = a - v * np.sin(yaw) * dt
            b = b + v * np.cos(yaw) * dt
        
        return trajectory
    
    def should_replan(self, step: int) -> bool:
        """
        判断是否应该重规划（借鉴原生 ATTACK_FREQ）
        """
        return step % self.attack_freq == 0
    
    def reset(self):
        """重置缓存"""
        self.exec_traj = None
        self.exec_pointer = 1
    
    def _determine_overtake_side(
        self,
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray] = None,
        npc_state: Optional[np.ndarray] = None,
    ) -> float:
        """
        v37.0: 主动分析两侧可行域，综合决策超车方向
        
        基于评分系统，综合三个因素选择最优超车侧：
        1. NPC当前横向位置 — NPC已偏向某侧时，优先从该侧超车（路径最短）
           例：NPC在ego右后方 → 右侧加分
        2. 两侧道路可行域 — 在ego前方多距离（8/15/22m）探测左右两侧是否有
           可行驶车道，距离车道越近得分越高；单侧不可行给予惩罚
        3. 道路曲率 — 弯道倾向于从内侧超车（右转→右侧，左转→左侧）
        
        Returns:
            +1.0 = 右侧超车, -1.0 = 左侧超车
        """
        OVERTAKE_PROBE_OFFSET = 3.5

        score_right = 0.0
        score_left = 0.0

        ego_yaw = ego_state[2]
        ego_fwd_a = np.sin(ego_yaw)
        ego_fwd_b = np.cos(ego_yaw)
        ego_right_a = np.cos(ego_yaw)
        ego_right_b = -np.sin(ego_yaw)

        # ===== 因素1: NPC当前横向位置 (权重 3.0) =====
        LATERAL_WEIGHT = 3.0
        if npc_state is not None:
            da = npc_state[0] - ego_state[0]
            db = npc_state[1] - ego_state[1]
            npc_lateral = da * np.cos(ego_yaw) - db * np.sin(ego_yaw)

            if abs(npc_lateral) > 1.0:
                if npc_lateral > 0:
                    score_right += LATERAL_WEIGHT
                else:
                    score_left += LATERAL_WEIGHT
            elif abs(npc_lateral) > 0.3:
                ratio = abs(npc_lateral) / 1.0
                if npc_lateral > 0:
                    score_right += LATERAL_WEIGHT * ratio
                else:
                    score_left += LATERAL_WEIGHT * ratio

        # ===== 因素2: 两侧道路可行域 (权重 4.0) =====
        SPACE_WEIGHT = 4.0
        MAX_FEASIBLE_DIST = 4.0

        if self._lane_graph is not None and hasattr(self._lane_graph, 'get_distance_to_lane_local'):
            right_score_acc = 0.0
            left_score_acc = 0.0
            n_probes = 0

            for probe_ahead in [8.0, 15.0, 22.0]:
                pb_a = ego_state[0] + probe_ahead * ego_fwd_a
                pb_b = ego_state[1] + probe_ahead * ego_fwd_b

                pr_a = pb_a + OVERTAKE_PROBE_OFFSET * ego_right_a
                pr_b = pb_b + OVERTAKE_PROBE_OFFSET * ego_right_b
                dr = self._lane_graph.get_distance_to_lane_local(np.array([pr_a, pr_b]))

                pl_a = pb_a - OVERTAKE_PROBE_OFFSET * ego_right_a
                pl_b = pb_b - OVERTAKE_PROBE_OFFSET * ego_right_b
                dl = self._lane_graph.get_distance_to_lane_local(np.array([pl_a, pl_b]))

                r_ok = dr is not None and dr <= MAX_FEASIBLE_DIST
                l_ok = dl is not None and dl <= MAX_FEASIBLE_DIST

                if r_ok:
                    right_score_acc += 1.0 - dr / MAX_FEASIBLE_DIST
                if l_ok:
                    left_score_acc += 1.0 - dl / MAX_FEASIBLE_DIST

                if r_ok and not l_ok:
                    right_score_acc += 0.5
                elif l_ok and not r_ok:
                    left_score_acc += 0.5

                n_probes += 1

            if n_probes > 0:
                score_right += SPACE_WEIGHT * right_score_acc / n_probes
                score_left += SPACE_WEIGHT * left_score_acc / n_probes

        # ===== 因素3: 道路曲率 (权重 2.0) =====
        CURVATURE_WEIGHT = 2.0
        if ego_prediction is not None and len(ego_prediction) >= 5:
            future_idx = min(len(ego_prediction) - 1, 15)
            displacement = ego_prediction[future_idx, :2] - ego_prediction[0, :2]
            lateral_component = (displacement[0] * np.cos(ego_yaw)
                                 - displacement[1] * np.sin(ego_yaw))

            CURVATURE_THRESHOLD = 1.0
            if lateral_component > CURVATURE_THRESHOLD:
                score_right += CURVATURE_WEIGHT
            elif lateral_component < -CURVATURE_THRESHOLD:
                score_left += CURVATURE_WEIGHT

        # ===== 综合决策 =====
        if score_right > score_left:
            return 1.0
        elif score_left > score_right:
            return -1.0
        else:
            return -1.0
    
    def get_statistics(self) -> dict:
        """获取统计信息"""
        return {
            'total_samples': self._total_samples,
            'fallback_count': self._fallback_count,
            'fallback_rate': self._fallback_count / max(1, self._total_samples)
        }

