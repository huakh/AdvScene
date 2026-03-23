# -*- coding: utf-8 -*-
"""
nominal_policy.py - 正常驾驶策略模块 (vNext)

提供合理的自主驾驶行为：
- IDM (Intelligent Driver Model) 跟驰模型
- MOBIL (Minimizing Overall Braking Induced by Lane changes) 换道模型
- 路径跟随控制

核心解决痛点(2)：无法对抗时要"正常开车"，不能夸张
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List, Any

from .constants import normalize_angle


@dataclass
class IDMParams:
    """IDM 参数"""
    v0: float = 10.0      # 期望速度 (m/s)
    T: float = 1.5        # 期望时距 (s)
    a_max: float = 2.0    # 最大加速度 (m/s²)
    b_comfort: float = 2.0  # 舒适减速度 (m/s²)
    s0: float = 2.0       # 最小间距 (m)
    delta: float = 4.0    # 加速度指数


@dataclass
class MOBILParams:
    """MOBIL 参数"""
    politeness: float = 0.5   # 礼貌因子 [0, 1]
    b_safe: float = 4.0       # 安全减速度阈值 (m/s²)
    a_th: float = 0.2         # 换道激励阈值 (m/s²)
    bias_right: float = 0.1   # 右侧换道偏好


@dataclass
class LaneChangeDecision:
    """换道决策结果"""
    should_change: bool
    target_direction: int  # -1=左, 0=不变, 1=右
    incentive: float       # 换道激励值
    is_safe: bool          # 安全性检查通过


class NominalPolicy:
    """
    正常驾驶策略
    
    组合 IDM 跟驰和 MOBIL 换道决策，提供合理的自主驾驶行为。
    当对抗车无法执行对抗动作时（太远、被夹住、不连通等），
    自动切换到此策略进行正常驾驶。
    
    解决痛点(2)：无法对抗时保持合理驾驶，不乱冲乱转
    """
    
    def __init__(
        self,
        v0: float = 10.0,
        T: float = 1.5,
        a_max: float = 2.0,
        b_comfort: float = 2.0,
        s0: float = 2.0,
        politeness: float = 0.5,
        b_safe: float = 4.0,
        lane_width: float = 3.5,
        **kwargs
    ):
        """
        初始化正常驾驶策略
        
        Args:
            v0: 期望速度
            T: 期望时距
            a_max: 最大加速度
            b_comfort: 舒适减速度
            s0: 最小间距
            politeness: MOBIL 礼貌因子
            b_safe: 安全减速度阈值
            lane_width: 车道宽度
        """
        self.idm_params = IDMParams(
            v0=v0,
            T=T,
            a_max=a_max,
            b_comfort=b_comfort,
            s0=s0
        )
        
        self.mobil_params = MOBILParams(
            politeness=politeness,
            b_safe=b_safe
        )
        
        self.lane_width = lane_width
        
        # 换道状态
        self._lane_change_in_progress = False
        self._lane_change_target_lat = 0.0
        self._lane_change_start_step = 0
        self._lane_change_duration = 2.0  # 换道持续时间（秒）
    
    def idm_acceleration(
        self,
        v: float,
        delta_v: float,
        s: float
    ) -> float:
        """
        IDM 加速度计算
        
        Args:
            v: 当前速度 (m/s)
            delta_v: 与前车的速度差 (m/s)，正值表示本车更快
            s: 与前车的间距 (m)
        
        Returns:
            加速度 (m/s²)
        """
        p = self.idm_params
        
        # 防止除零
        s = max(s, 0.1)
        v = max(v, 0.0)
        
        # 期望间距
        s_star = p.s0 + max(0, v * p.T + v * delta_v / (2 * np.sqrt(p.a_max * p.b_comfort)))
        
        # IDM 加速度
        acc = p.a_max * (1 - (v / p.v0) ** p.delta - (s_star / s) ** 2)
        
        # 限制在合理范围
        acc = np.clip(acc, -p.b_comfort * 2, p.a_max)
        
        return float(acc)
    
    def mobil_lane_change(
        self,
        ego_v: float,
        ego_acc: float,
        left_gap: Optional[Tuple[float, float]] = None,  # (front_gap, rear_gap)
        right_gap: Optional[Tuple[float, float]] = None,
        left_vehicles: Optional[List[Tuple[float, float]]] = None,  # [(delta_v, gap), ...]
        right_vehicles: Optional[List[Tuple[float, float]]] = None
    ) -> LaneChangeDecision:
        """
        MOBIL 换道决策
        
        Args:
            ego_v: 自车速度
            ego_acc: 当前加速度（IDM计算的）
            left_gap: 左侧前后间隙
            right_gap: 右侧前后间隙
            left_vehicles: 左侧车辆信息
            right_vehicles: 右侧车辆信息
        
        Returns:
            LaneChangeDecision: 换道决策
        """
        p = self.mobil_params
        
        best_direction = 0
        best_incentive = 0.0
        is_safe = True
        
        # 评估左换道
        if left_gap is not None:
            left_safe, left_incentive = self._evaluate_lane_change(
                ego_v, ego_acc, left_gap, left_vehicles, -1
            )
            if left_safe and left_incentive > p.a_th and left_incentive > best_incentive:
                best_direction = -1
                best_incentive = left_incentive
        
        # 评估右换道（加入右侧偏好）
        if right_gap is not None:
            right_safe, right_incentive = self._evaluate_lane_change(
                ego_v, ego_acc, right_gap, right_vehicles, 1
            )
            right_incentive += p.bias_right
            if right_safe and right_incentive > p.a_th and right_incentive > best_incentive:
                best_direction = 1
                best_incentive = right_incentive
        
        return LaneChangeDecision(
            should_change=best_direction != 0,
            target_direction=best_direction,
            incentive=best_incentive,
            is_safe=is_safe
        )
    
    def _evaluate_lane_change(
        self,
        ego_v: float,
        ego_acc: float,
        gap: Tuple[float, float],
        vehicles: Optional[List[Tuple[float, float]]],
        direction: int
    ) -> Tuple[bool, float]:
        """
        评估单侧换道
        
        Returns:
            (is_safe, incentive)
        """
        p = self.mobil_params
        front_gap, rear_gap = gap
        
        # 安全性检查
        min_safe_gap = 5.0  # 最小安全间隙
        if front_gap < min_safe_gap or rear_gap < min_safe_gap:
            return False, -float('inf')
        
        # 计算换道后的加速度（简化计算）
        if front_gap < 100:
            # 有前车
            new_acc = self.idm_acceleration(ego_v, 0, front_gap)
        else:
            # 无前车，自由行驶
            new_acc = self.idm_acceleration(ego_v, 0, 100)
        
        # 换道激励 = 自车收益 - 礼貌因子 * 他车损失
        self_benefit = new_acc - ego_acc
        
        # 简化他车损失计算
        other_cost = 0.0
        if rear_gap < 30 and vehicles:
            # 后车需要减速
            other_cost = 0.5  # 简化
        
        incentive = self_benefit - p.politeness * other_cost
        
        # 安全阈值检查
        if vehicles:
            for delta_v, veh_gap in vehicles:
                # 检查后车是否需要紧急制动
                if veh_gap < 10 and delta_v > 2:
                    decel_needed = delta_v ** 2 / (2 * veh_gap + 0.1)
                    if decel_needed > p.b_safe:
                        return False, -float('inf')
        
        return True, incentive
    
    def compute_action(
        self,
        state: np.ndarray,
        path: Optional[np.ndarray] = None,
        lead_vehicle: Optional[np.ndarray] = None,
        neighbors: Optional[np.ndarray] = None,
        dt: float = 0.2
    ) -> np.ndarray:
        """
        计算正常驾驶动作（vNext增强版：轨迹平滑 + 横向硬上限）
        
        vNext改进 (P0-3)：
        - waypoint 重采样 + 低通平滑
        - yaw_rate 和 lateral_acc 硬上限裁剪
        - 避免横向急转导致失稳
        
        Args:
            state: [a, b, yaw, v] 当前状态
            path: [N, 3] 参考路径 (x, y, yaw)
            lead_vehicle: [4] 前车状态 (a, b, yaw, v)，可选
            neighbors: [M, T, 4] 邻居轨迹，可选
            dt: 时间步长
        
        Returns:
            [a, b, yaw, v] 下一状态
        """
        a, b, yaw, v = state[0], state[1], state[2], state[3]
        
        # === vNext: 硬约束参数 ===
        MAX_YAW_RATE = 0.5        # 最大转向速率 (rad/s)
        MAX_LATERAL_ACC = 4.0     # 最大横向加速度 (m/s²)
        SMOOTHING_ALPHA = 0.3     # 低通滤波系数 (0~1, 越小越平滑)
        
        # 1. IDM 纵向控制
        if lead_vehicle is not None:
            dx = lead_vehicle[0] - a
            dy = lead_vehicle[1] - b
            gap = np.sqrt(dx**2 + dy**2)
            delta_v = v - lead_vehicle[3]
            acc = self.idm_acceleration(v, delta_v, gap)
        else:
            acc = self.idm_acceleration(v, 0, 100)
        
        # 2. 更新速度（带加速度限制）
        acc = np.clip(acc, -self.idm_params.b_comfort * 2, self.idm_params.a_max)
        new_v = v + acc * dt
        # v8.13: 保证最低速度2.0m/s，符合需求11禁止停车阻挡
        MIN_SPEED = 2.0
        new_v = max(MIN_SPEED, min(new_v, self.idm_params.v0 * 1.2))
        
        # 3. 横向控制（vNext增强版：带硬上限）
        if path is not None and len(path) > 1:
            # 路径平滑（可选重采样）
            smoothed_path = self._smooth_path(path) if len(path) > 3 else path
            
            # 纯追踪控制
            target_point, target_yaw = self._find_lookahead_point(
                np.array([a, b]), yaw, smoothed_path, lookahead=max(5, new_v * 1.5)
            )
            
            # === vNext: 横向控制硬上限 ===
            yaw_error = normalize_angle(target_yaw - yaw)
            
            # 计算期望转向速率
            desired_yaw_rate = yaw_error / max(dt, 0.01)
            
            # 硬上限1: yaw_rate 限制
            clamped_yaw_rate = np.clip(desired_yaw_rate, -MAX_YAW_RATE, MAX_YAW_RATE)
            
            # 硬上限2: lateral_acc 限制 (a_lat = v * yaw_rate)
            if new_v > 0.5:
                max_yaw_rate_from_lat = MAX_LATERAL_ACC / new_v
                clamped_yaw_rate = np.clip(clamped_yaw_rate, -max_yaw_rate_from_lat, max_yaw_rate_from_lat)
            
            # 低通滤波平滑
            if hasattr(self, '_last_yaw_rate'):
                clamped_yaw_rate = SMOOTHING_ALPHA * clamped_yaw_rate + (1 - SMOOTHING_ALPHA) * self._last_yaw_rate
            self._last_yaw_rate = clamped_yaw_rate
            
            yaw_change = clamped_yaw_rate * dt
            new_yaw = normalize_angle(yaw + yaw_change)
        else:
            new_yaw = yaw
        
        # 4. 更新位置 (HUGSIM坐标系: a -= v*sin(yaw), b += v*cos(yaw))
        avg_v = (v + new_v) / 2
        new_a = a - avg_v * np.sin(new_yaw) * dt
        new_b = b + avg_v * np.cos(new_yaw) * dt
        
        return np.array([new_a, new_b, new_yaw, new_v])
    
    def _smooth_path(self, path: np.ndarray, window_size: int = 3) -> np.ndarray:
        """
        路径平滑（简单移动平均）
        
        vNext (P0-3): waypoint 重采样 + 低通平滑
        
        Args:
            path: [N, 3+] 原始路径
            window_size: 平滑窗口大小
        
        Returns:
            平滑后的路径
        """
        if len(path) <= window_size:
            return path
        
        smoothed = path.copy()
        half_window = window_size // 2
        
        for i in range(half_window, len(path) - half_window):
            start_idx = i - half_window
            end_idx = i + half_window + 1
            # 只平滑 x, y 坐标
            smoothed[i, 0] = np.mean(path[start_idx:end_idx, 0])
            smoothed[i, 1] = np.mean(path[start_idx:end_idx, 1])
        
        return smoothed
    
    def _find_lookahead_point(
        self,
        position: np.ndarray,
        yaw: float,
        path: np.ndarray,
        lookahead: float = 10.0
    ) -> Tuple[np.ndarray, float]:
        """
        找到前视点
        
        Args:
            position: [x, y] 当前位置
            yaw: 当前航向
            path: [N, 3+] 路径点 (x, y, yaw, ...)
            lookahead: 前视距离
        
        Returns:
            (target_point, target_yaw)
        """
        # 找到最近点
        dists = np.linalg.norm(path[:, :2] - position, axis=1)
        nearest_idx = np.argmin(dists)
        
        # 从最近点向前搜索前视点
        cumulative_dist = 0.0
        target_idx = nearest_idx
        
        for i in range(nearest_idx, len(path) - 1):
            segment_dist = np.linalg.norm(path[i + 1, :2] - path[i, :2])
            cumulative_dist += segment_dist
            if cumulative_dist >= lookahead:
                target_idx = i + 1
                break
        else:
            target_idx = len(path) - 1
        
        target_point = path[target_idx, :2]
        
        # 计算目标航向 (HUGSIM坐标系: yaw = arctan2(-da, db))
        if target_idx > 0:
            da = target_point[0] - position[0]
            db = target_point[1] - position[1]
            target_yaw = np.arctan2(-da, db)
        else:
            target_yaw = path[target_idx, 2] if path.shape[1] > 2 else yaw
        
        return target_point, target_yaw
    
    def find_lead_vehicle(
        self,
        state: np.ndarray,
        neighbors: np.ndarray,
        path: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """
        找到前车
        
        Args:
            state: [a, b, yaw, v] 自车状态
            neighbors: [M, T, 4] 或 [M, 4] 邻居状态
            path: 参考路径（用于判断同车道）
        
        Returns:
            前车状态 [a, b, yaw, v] 或 None
        """
        if neighbors is None or len(neighbors) == 0:
            return None
        
        a, b, yaw, v = state[0], state[1], state[2], state[3]
        
        # 处理不同维度的 neighbors
        if neighbors.ndim == 3:
            # [M, T, 4] -> 取当前帧
            neighbor_states = neighbors[:, 0, :]
        else:
            neighbor_states = neighbors
        
        best_lead = None
        best_dist = float('inf')
        
        for neighbor in neighbor_states:
            # 计算相对位置 (HUGSIM: da, db)
            da = neighbor[0] - a
            db = neighbor[1] - b
            
            # 转换到自车坐标系 (HUGSIM坐标系)
            # 前进向量: (-sin(yaw), cos(yaw))
            # 左侧向量: (-cos(yaw), -sin(yaw))
            cos_yaw = np.cos(yaw)
            sin_yaw = np.sin(yaw)
            long = -da * sin_yaw + db * cos_yaw  # 纵向
            lat = -da * cos_yaw - db * sin_yaw   # 横向 (左正右负)
            
            # 前方且在同车道（横向距离小于车道宽度的一半）
            if long > 2 and abs(lat) < self.lane_width * 0.6:
                dist = np.sqrt(da**2 + db**2)
                if dist < best_dist:
                    best_dist = dist
                    best_lead = neighbor
        
        return best_lead
    
    def analyze_gaps(
        self,
        state: np.ndarray,
        neighbors: np.ndarray,
        direction: int  # -1=左, 1=右
    ) -> Optional[Tuple[float, float]]:
        """
        分析指定方向的间隙
        
        Args:
            state: 自车状态
            neighbors: 邻居状态
            direction: 换道方向
        
        Returns:
            (front_gap, rear_gap) 或 None
        """
        if neighbors is None or len(neighbors) == 0:
            return (100.0, 100.0)  # 无邻居，认为空间充足
        
        a, b, yaw, v = state[0], state[1], state[2], state[3]
        
        # 目标车道中心的横向偏移
        target_lat = direction * self.lane_width
        
        front_gap = 100.0
        rear_gap = 100.0
        
        # 处理不同维度
        if neighbors.ndim == 3:
            neighbor_states = neighbors[:, 0, :]
        else:
            neighbor_states = neighbors
        
        for neighbor in neighbor_states:
            da = neighbor[0] - a
            db = neighbor[1] - b
            
            # 转换到自车坐标系 (HUGSIM坐标系)
            cos_yaw = np.cos(yaw)
            sin_yaw = np.sin(yaw)
            long = -da * sin_yaw + db * cos_yaw  # 纵向
            lat = -da * cos_yaw - db * sin_yaw   # 横向
            
            # 检查是否在目标车道
            if abs(lat - target_lat) < self.lane_width * 0.6:
                dist = abs(long)
                if long > 0:  # 前方
                    front_gap = min(front_gap, dist)
                else:  # 后方
                    rear_gap = min(rear_gap, dist)
        
        return (front_gap, rear_gap)


class NominalController:
    """
    正常驾驶控制器（对外接口）
    
    封装 NominalPolicy，提供与 AdversarialCoach 兼容的接口
    """
    
    def __init__(self, **kwargs):
        self.policy = NominalPolicy(**kwargs)
        self.step_count = 0
    
    def compute_nominal_action(
        self,
        state: np.ndarray,
        ego_state: np.ndarray,
        path: Optional[np.ndarray],
        neighbors: Optional[np.ndarray],
        dt: float
    ) -> np.ndarray:
        """
        计算正常驾驶动作
        
        兼容 AdversarialCoach 的接口
        """
        self.step_count += 1
        
        # 找前车
        if neighbors is not None:
            lead = self.policy.find_lead_vehicle(state, neighbors, path)
        else:
            lead = None
        
        # 计算动作
        return self.policy.compute_action(
            state=state,
            path=path,
            lead_vehicle=lead,
            neighbors=neighbors,
            dt=dt
        )
