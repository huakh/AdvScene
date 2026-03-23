# -*- coding: utf-8 -*-
"""
kinematic_executor.py - 严格运动学执行模块

核心设计原则（参考 优化对抗行为方案设计.md）：
1. 严格运动学约束 - 所有位置更新必须通过 HUGSIM 运动学公式
2. 禁止直接修改位置 - 只调整速度/航向，通过运动学重算位置
3. 物理约束限制 - 加速度、转向率、速度范围

HUGSIM 运动学公式：
- a = a - v * sin(yaw) * dt
- b = b + v * cos(yaw) * dt

关键约束：
- MAX_YAW_RATE = 0.5 rad/s (约 28.6°/s)
- MAX_ACCEL = 5.0 m/s²
- MAX_DECEL = 6.0 m/s²
- MIN_SPEED = 2.0 m/s
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

from .constants import LANE_WIDTH, normalize_angle
# v31.0: MIN_ADVERSARIAL_SPEED, MAX_ACCEL, MAX_DECEL 通过 KinematicLimits 传入，不再直接使用常量


@dataclass
class KinematicLimits:
    """
    运动学限制参数
    
    v19.0: 提高max_yaw_rate到0.7 rad/s（约40度/s）
    v29.0: 提高max_accel到8.0 m/s²，支持高速追赶
    
    原始0.5 rad/s对于侧方场景转向太慢：
    - 转向90度需要π/2 / 0.5 = 3.14秒
    - 提高到0.8后只需1.96秒
    这对于从十字路口侧方追赶ego的场景至关重要
    
    v29.0: 提高加速度限制以支持后方NPC高速追赶
    """
    max_accel: float = 8.0       # v29.0: 从5.0提高到8.0 m/s²，支持激进追赶
    max_decel: float = 7.0       # v29.0: 从6.0提高到7.0 m/s²
    max_yaw_rate: float = 0.8    # v25.1: 从0.7提高到0.8 rad/s (约46度/s)，与其他模块一致
    min_speed: float = 2.0       # 最小速度 (m/s)
    max_speed: float = 50.0      # 最大速度 (m/s)


class KinematicExecutor:
    """
    严格运动学执行器
    
    核心原则：
    1. 所有位置更新必须通过 HUGSIM 运动学公式
    2. 不直接使用目标位置，而是计算需要的控制量
    3. 控制量（加速度、转向率）受物理约束限制
    
    与现有实现的关键区别：
    - 现有实现：直接赋值 state[0], state[1] 修改位置（导致闪现）
    - 本模块：只调整速度和航向，通过运动学公式计算位置
    """
    
    def __init__(self, limits: Optional[KinematicLimits] = None):
        """
        初始化执行器
        
        Args:
            limits: 运动学限制参数
        """
        self.limits = limits or KinematicLimits()
        self._last_step_clips = {'yaw_clip': False, 'accel_clip': False, 'speed_clip': False}
    
    def execute_step(
        self,
        current_state: np.ndarray,
        target_waypoint: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        执行单步运动学更新
        
        关键：不直接使用 target_waypoint 的位置，
        而是计算需要的控制量（加速度、转向率），
        然后通过 HUGSIM 运动学公式计算新位置。
        
        Args:
            current_state: 当前状态 [a, b, yaw, v]
            target_waypoint: 目标路点 [a, b, yaw, v]
            dt: 时间步长
        
        Returns:
            next_state: 下一状态 [a, b, yaw, v]
        """
        a, b, yaw, v = current_state[:4]
        target_a, target_b, target_yaw, target_v = target_waypoint[:4]
        
        # === 1. 计算目标航向变化 ===
        yaw_diff = normalize_angle(target_yaw - yaw)
        max_yaw_change = self.limits.max_yaw_rate * dt
        yaw_change = np.clip(yaw_diff, -max_yaw_change, max_yaw_change)
        
        # === 2. 计算目标速度变化 ===
        v_diff = target_v - v
        max_accel_change = self.limits.max_accel * dt
        max_decel_change = self.limits.max_decel * dt
        v_change = np.clip(v_diff, -max_decel_change, max_accel_change)
        
        # === 3. 更新状态 ===
        new_yaw = yaw + yaw_change
        pre_clip_v = v + v_change
        new_v = np.clip(pre_clip_v, self.limits.min_speed, self.limits.max_speed)
        
        # === Audit: L2 clip 检测（控制量层面） ===
        self._last_step_clips = {
            'yaw_clip': abs(yaw_diff) > max_yaw_change + 1e-9,
            'accel_clip': v_diff > max_accel_change + 1e-9 or v_diff < -(max_decel_change + 1e-9),
            'speed_clip': pre_clip_v < self.limits.min_speed - 1e-9 or pre_clip_v > self.limits.max_speed + 1e-9,
        }
        
        # === 4. 严格运动学公式计算位置 ===
        # HUGSIM: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
        # 使用平均速度和航向以提高精度
        avg_v = (v + new_v) / 2
        avg_yaw = yaw + yaw_change / 2
        
        new_a = a - avg_v * np.sin(avg_yaw) * dt
        new_b = b + avg_v * np.cos(avg_yaw) * dt
        
        return np.array([new_a, new_b, new_yaw, new_v])
    
    def get_last_step_clips(self) -> dict:
        """返回上一次 execute_step 的 L2 clip 审计（控制量层面二值检测）"""
        return self._last_step_clips.copy()
    
    def execute_trajectory(
        self,
        current_state: np.ndarray,
        trajectory: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        执行整条轨迹（逐点运动学更新）
        
        Args:
            current_state: 当前状态 [a, b, yaw, v]
            trajectory: 目标轨迹 [T, 4]
            dt: 时间步长
        
        Returns:
            executed_trajectory: 实际执行的轨迹 [T, 4]
        """
        n_steps = len(trajectory)
        executed = np.zeros((n_steps, 4))
        
        state = current_state.copy()
        for i in range(n_steps):
            target = trajectory[i]
            state = self.execute_step(state, target, dt)
            executed[i] = state
        
        return executed
    
    def recompute_position(
        self,
        current_state: np.ndarray,
        target_v: float,
        target_yaw: float,
        dt: float
    ) -> np.ndarray:
        """
        用修正后的速度和航向重新计算位置
        
        这是修复闪现问题的核心方法：
        当需要调整速度或航向时，不直接修改位置，
        而是用新的速度和航向通过运动学公式重新计算位置。
        
        Args:
            current_state: 当前状态 [a, b, yaw, v]
            target_v: 目标速度
            target_yaw: 目标航向
            dt: 时间步长
        
        Returns:
            new_state: 新状态 [a, b, yaw, v]
        """
        a, b, yaw, v = current_state[:4]
        
        # 限制航向变化率
        yaw_diff = normalize_angle(target_yaw - yaw)
        max_yaw_change = self.limits.max_yaw_rate * dt
        yaw_change = np.clip(yaw_diff, -max_yaw_change, max_yaw_change)
        new_yaw = yaw + yaw_change
        
        # 限制速度变化
        v_diff = target_v - v
        max_accel_change = self.limits.max_accel * dt
        max_decel_change = self.limits.max_decel * dt
        v_change = np.clip(v_diff, -max_decel_change, max_accel_change)
        new_v = np.clip(
            v + v_change,
            self.limits.min_speed,
            self.limits.max_speed
        )
        
        # 运动学更新
        avg_v = (v + new_v) / 2
        avg_yaw = yaw + yaw_change / 2
        
        new_a = a - avg_v * np.sin(avg_yaw) * dt
        new_b = b + avg_v * np.cos(avg_yaw) * dt
        
        return np.array([new_a, new_b, new_yaw, new_v])
    
    def apply_speed_factor(
        self,
        current_state: np.ndarray,
        proposed_state: np.ndarray,
        speed_factor: float,
        dt: float
    ) -> np.ndarray:
        """
        应用速度因子并重新计算位置
        
        用于安全护盾减速干预：不直接修改位置，
        而是调整速度后用运动学重新计算。
        
        Args:
            current_state: 当前状态 [a, b, yaw, v]
            proposed_state: 提议的下一状态 [a, b, yaw, v]
            speed_factor: 速度因子 (0-1)
            dt: 时间步长
        
        Returns:
            adjusted_state: 调整后的状态 [a, b, yaw, v]
        """
        # 计算新速度
        proposed_v = proposed_state[3]
        new_v = max(self.limits.min_speed, proposed_v * speed_factor)
        
        # 保持提议的航向
        new_yaw = proposed_state[2]
        
        # 用运动学重新计算位置
        return self.recompute_position(current_state, new_v, new_yaw, dt)
    
    def predict_state(
        self,
        current_state: np.ndarray,
        accel: float,
        yaw_rate: float,
        dt: float
    ) -> np.ndarray:
        """
        根据控制量预测下一状态
        
        Args:
            current_state: 当前状态 [a, b, yaw, v]
            accel: 加速度 (m/s²)
            yaw_rate: 转向率 (rad/s)
            dt: 时间步长
        
        Returns:
            predicted_state: 预测状态 [a, b, yaw, v]
        """
        a, b, yaw, v = current_state[:4]
        
        # 限制控制量
        accel = np.clip(accel, -self.limits.max_decel, self.limits.max_accel)
        yaw_rate = np.clip(yaw_rate, -self.limits.max_yaw_rate, self.limits.max_yaw_rate)
        
        # 更新状态
        new_yaw = yaw + yaw_rate * dt
        new_v = np.clip(
            v + accel * dt,
            self.limits.min_speed,
            self.limits.max_speed
        )
        
        # 运动学更新
        avg_v = (v + new_v) / 2
        avg_yaw = yaw + (yaw_rate * dt) / 2
        
        new_a = a - avg_v * np.sin(avg_yaw) * dt
        new_b = b + avg_v * np.cos(avg_yaw) * dt
        
        return np.array([new_a, new_b, new_yaw, new_v])
    
    def validate_transition(
        self,
        current_state: np.ndarray,
        next_state: np.ndarray,
        dt: float
    ) -> Tuple[bool, str]:
        """
        验证状态转换是否符合运动学约束
        
        Args:
            current_state: 当前状态 [a, b, yaw, v]
            next_state: 下一状态 [a, b, yaw, v]
            dt: 时间步长
        
        Returns:
            (is_valid, reason): 是否有效和原因
        """
        # 检查加速度
        dv = next_state[3] - current_state[3]
        accel = dv / dt
        if accel > self.limits.max_accel * 1.1:
            return False, f"acceleration too high: {accel:.2f} > {self.limits.max_accel}"
        if accel < -self.limits.max_decel * 1.1:
            return False, f"deceleration too high: {abs(accel):.2f} > {self.limits.max_decel}"
        
        # 检查转向率
        dyaw = normalize_angle(next_state[2] - current_state[2])
        yaw_rate = abs(dyaw) / dt
        if yaw_rate > self.limits.max_yaw_rate * 1.1:
            return False, f"yaw rate too high: {yaw_rate:.2f} > {self.limits.max_yaw_rate}"
        
        # 检查速度范围
        if next_state[3] < self.limits.min_speed * 0.9:
            return False, f"speed too low: {next_state[3]:.2f} < {self.limits.min_speed}"
        if next_state[3] > self.limits.max_speed * 1.1:
            return False, f"speed too high: {next_state[3]:.2f} > {self.limits.max_speed}"
        
        # 检查位移连续性
        da = next_state[0] - current_state[0]
        db = next_state[1] - current_state[1]
        displacement = np.sqrt(da**2 + db**2)
        expected_displacement = current_state[3] * dt * 1.2  # 允许 20% 容差
        if displacement > expected_displacement + 0.5:
            return False, f"displacement too large: {displacement:.2f}m"
        
        return True, "ok"
    


# === 工厂函数 ===

def create_kinematic_executor(
    min_speed: float = 2.0,
    max_speed: float = 50.0,
    max_accel: float = 8.0,  # v29.0: 从6.0提高到8.0，支持高速追赶
    max_decel: float = 7.0,  # v25.1: 与ControllerConfig一致
    max_yaw_rate: float = 0.8  # v25.1: 从0.5提高到0.8，与KinematicLimits和ControllerConfig一致
) -> KinematicExecutor:
    """
    创建运动学执行器
    
    Args:
        min_speed: 最小速度 (m/s)
        max_speed: 最大速度 (m/s)
        max_accel: 最大加速度 (m/s²)
        max_decel: 最大减速度 (m/s²)
        max_yaw_rate: 最大转向率 (rad/s)
    
    Returns:
        KinematicExecutor: 运动学执行器实例
    """
    limits = KinematicLimits(
        max_accel=max_accel,
        max_decel=max_decel,
        max_yaw_rate=max_yaw_rate,
        min_speed=min_speed,
        max_speed=max_speed
    )
    return KinematicExecutor(limits)

