# -*- coding: utf-8 -*-
"""
frenet.py - Frenet 坐标系工具模块 (vNext)

提供车道级别的 Frenet 坐标转换功能：
- 笛卡尔坐标 <-> Frenet 坐标 (s, d)
- 路径跟踪的横向/纵向分解
- 曲率估计

基于方案文档设计，与 HUGSIM 完全耦合。
"""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass

from .constants import normalize_angle


@dataclass
class FrenetState:
    """Frenet 状态"""
    s: float           # 纵向位置（沿路径弧长）
    d: float           # 横向偏移（正=左，负=右）
    s_dot: float       # 纵向速度
    d_dot: float       # 横向速度
    yaw_diff: float    # 与路径切线的航向差


class FrenetConverter:
    """
    Frenet 坐标转换器
    
    将笛卡尔坐标系下的位置和速度转换为相对于参考路径的 Frenet 坐标。
    用于精确的车道级别规划和控制。
    """
    
    def __init__(self, reference_path: np.ndarray, path_yaw: Optional[np.ndarray] = None):
        """
        初始化 Frenet 转换器
        
        Args:
            reference_path: [N, 2] 参考路径点 (x, y)
            path_yaw: [N] 路径各点的航向角（如果不提供则自动计算）
        """
        self.path = np.asarray(reference_path)
        if self.path.ndim == 1:
            self.path = self.path.reshape(-1, 2)
        
        # 计算累积弧长
        self.s_values = self._compute_arc_length()
        
        # 计算或使用提供的航向角
        if path_yaw is not None:
            self.path_yaw = np.asarray(path_yaw)
        else:
            self.path_yaw = self._compute_path_yaw()
        
        # 计算曲率（可选，用于更精确的转换）
        self.curvature = self._compute_curvature()
    
    def _compute_arc_length(self) -> np.ndarray:
        """计算路径累积弧长"""
        if len(self.path) < 2:
            return np.array([0.0])
        
        diffs = np.diff(self.path, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        s_values = np.zeros(len(self.path))
        s_values[1:] = np.cumsum(segment_lengths)
        return s_values
    
    def _compute_path_yaw(self) -> np.ndarray:
        """计算路径各点的航向角"""
        if len(self.path) < 2:
            return np.array([0.0])
        
        yaw = np.zeros(len(self.path))
        
        # 使用前向差分计算航向
        for i in range(len(self.path) - 1):
            dx = self.path[i + 1, 0] - self.path[i, 0]
            dy = self.path[i + 1, 1] - self.path[i, 1]
            yaw[i] = np.arctan2(dy, dx)
        
        # 最后一个点使用前一个点的航向
        yaw[-1] = yaw[-2] if len(yaw) > 1 else 0.0
        
        return yaw
    
    def _compute_curvature(self) -> np.ndarray:
        """计算路径曲率"""
        if len(self.path) < 3:
            return np.zeros(len(self.path))
        
        curvature = np.zeros(len(self.path))
        
        for i in range(1, len(self.path) - 1):
            # 使用三点曲率公式
            p0, p1, p2 = self.path[i - 1], self.path[i], self.path[i + 1]
            
            # 两段的向量
            v1 = p1 - p0
            v2 = p2 - p1
            
            # 计算曲率 k = |cross(v1, v2)| / (|v1| * |v2| * |v1 + v2| / 2)
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            
            if norm1 > 1e-6 and norm2 > 1e-6:
                # 简化曲率计算
                curvature[i] = 2 * cross / (norm1 * norm2 * (norm1 + norm2) + 1e-6)
        
        curvature[0] = curvature[1] if len(curvature) > 1 else 0.0
        curvature[-1] = curvature[-2] if len(curvature) > 1 else 0.0
        
        return curvature
    
    def find_closest_point(self, x: float, y: float) -> Tuple[int, float]:
        """
        找到路径上离给定点最近的点
        
        Returns:
            (index, projection_ratio): 最近点索引和在该段上的投影比例
        """
        point = np.array([x, y])
        
        # 计算到所有路径点的距离
        distances = np.linalg.norm(self.path - point, axis=1)
        closest_idx = np.argmin(distances)
        
        # 精细化：检查相邻段的投影
        best_idx = closest_idx
        best_ratio = 0.0
        best_dist = distances[closest_idx]
        
        for idx in [closest_idx - 1, closest_idx]:
            if 0 <= idx < len(self.path) - 1:
                p1, p2 = self.path[idx], self.path[idx + 1]
                segment = p2 - p1
                segment_len = np.linalg.norm(segment)
                
                if segment_len > 1e-6:
                    # 计算投影
                    t = np.dot(point - p1, segment) / (segment_len ** 2)
                    t = np.clip(t, 0.0, 1.0)
                    
                    proj_point = p1 + t * segment
                    proj_dist = np.linalg.norm(point - proj_point)
                    
                    if proj_dist < best_dist:
                        best_dist = proj_dist
                        best_idx = idx
                        best_ratio = t
        
        return best_idx, best_ratio
    
    def cartesian_to_frenet(
        self, 
        x: float, 
        y: float, 
        yaw: float = 0.0, 
        v: float = 0.0
    ) -> FrenetState:
        """
        笛卡尔坐标转 Frenet 坐标
        
        Args:
            x, y: 笛卡尔位置
            yaw: 航向角
            v: 速度
        
        Returns:
            FrenetState: Frenet 状态
        """
        idx, ratio = self.find_closest_point(x, y)
        
        # 计算 s（纵向位置）
        if idx < len(self.s_values) - 1:
            segment_s = self.s_values[idx + 1] - self.s_values[idx]
            s = self.s_values[idx] + ratio * segment_s
        else:
            s = self.s_values[idx]
        
        # 计算 d（横向偏移）
        if idx < len(self.path) - 1:
            p1, p2 = self.path[idx], self.path[idx + 1]
            path_yaw_at_point = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
            proj_point = p1 + ratio * (p2 - p1)
        else:
            path_yaw_at_point = self.path_yaw[idx]
            proj_point = self.path[idx]
        
        # 横向偏移（正=左，负=右）
        dx = x - proj_point[0]
        dy = y - proj_point[1]
        
        # 使用路径法向量计算 d
        normal_yaw = path_yaw_at_point + np.pi / 2
        d = dx * np.cos(normal_yaw) + dy * np.sin(normal_yaw)
        
        # 航向差
        yaw_diff = normalize_angle(yaw - path_yaw_at_point)
        
        # 速度分解
        s_dot = v * np.cos(yaw_diff)
        d_dot = v * np.sin(yaw_diff)
        
        return FrenetState(s=s, d=d, s_dot=s_dot, d_dot=d_dot, yaw_diff=yaw_diff)
    
    def frenet_to_cartesian(
        self, 
        s: float, 
        d: float, 
        s_dot: float = 0.0, 
        d_dot: float = 0.0
    ) -> Tuple[float, float, float, float]:
        """
        Frenet 坐标转笛卡尔坐标
        
        Args:
            s: 纵向位置
            d: 横向偏移
            s_dot: 纵向速度
            d_dot: 横向速度
        
        Returns:
            (x, y, yaw, v): 笛卡尔状态
        """
        # 找到 s 对应的路径点
        idx = np.searchsorted(self.s_values, s, side='right') - 1
        idx = np.clip(idx, 0, len(self.path) - 2)
        
        # 在段内插值
        if idx < len(self.s_values) - 1:
            segment_s = self.s_values[idx + 1] - self.s_values[idx]
            if segment_s > 1e-6:
                ratio = (s - self.s_values[idx]) / segment_s
            else:
                ratio = 0.0
        else:
            ratio = 1.0
        
        ratio = np.clip(ratio, 0.0, 1.0)
        
        # 路径上的点和航向
        p1, p2 = self.path[idx], self.path[min(idx + 1, len(self.path) - 1)]
        path_point = p1 + ratio * (p2 - p1)
        path_yaw = np.arctan2(p2[1] - p1[1], p2[0] - p1[0]) if np.linalg.norm(p2 - p1) > 1e-6 else self.path_yaw[idx]
        
        # 加上横向偏移
        normal_yaw = path_yaw + np.pi / 2
        x = path_point[0] + d * np.cos(normal_yaw)
        y = path_point[1] + d * np.sin(normal_yaw)
        
        # 计算航向和速度
        v = np.sqrt(s_dot ** 2 + d_dot ** 2)
        yaw_diff = np.arctan2(d_dot, s_dot) if v > 1e-6 else 0.0
        yaw = normalize_angle(path_yaw + yaw_diff)
        
        return x, y, yaw, v
    
    def get_path_yaw_at_s(self, s: float) -> float:
        """获取指定 s 位置的路径航向"""
        idx = np.searchsorted(self.s_values, s, side='right') - 1
        idx = np.clip(idx, 0, len(self.path_yaw) - 1)
        return self.path_yaw[idx]
    
    def get_curvature_at_s(self, s: float) -> float:
        """获取指定 s 位置的曲率"""
        idx = np.searchsorted(self.s_values, s, side='right') - 1
        idx = np.clip(idx, 0, len(self.curvature) - 1)
        return self.curvature[idx]
    
    @property
    def total_length(self) -> float:
        """路径总长度"""
        return self.s_values[-1] if len(self.s_values) > 0 else 0.0


def compute_longitudinal_lateral(
    ego_pos: np.ndarray,
    ego_yaw: float,
    target_pos: np.ndarray
) -> Tuple[float, float]:
    """
    计算目标相对于 ego 的纵向和横向距离
    
    Args:
        ego_pos: [x, y] ego 位置
        ego_yaw: ego 航向角
        target_pos: [x, y] 目标位置
    
    Returns:
        (longitudinal, lateral): 纵向距离（正=前方），横向距离（正=左侧）
    """
    # 相对位置
    dx = target_pos[0] - ego_pos[0]
    dy = target_pos[1] - ego_pos[1]
    
    # 旋转到 ego 坐标系
    cos_yaw = np.cos(ego_yaw)
    sin_yaw = np.sin(ego_yaw)
    
    # 纵向（沿航向）和横向（垂直航向）
    longitudinal = dx * cos_yaw + dy * sin_yaw
    lateral = -dx * sin_yaw + dy * cos_yaw
    
    return longitudinal, lateral


def compute_relative_position(
    state: np.ndarray,
    ego_state: np.ndarray
) -> Tuple[float, float, float]:
    """
    计算周车相对于主车的位置关系
    
    Args:
        state: [a, b, yaw, v] 周车状态
        ego_state: [a, b, yaw, v] 主车状态
    
    Returns:
        (distance, longitudinal, lateral): 距离、纵向、横向
    """
    pos = np.array([state[0], state[1]])
    ego_pos = np.array([ego_state[0], ego_state[1]])
    ego_yaw = ego_state[2]
    
    distance = np.linalg.norm(pos - ego_pos)
    longitudinal, lateral = compute_longitudinal_lateral(ego_pos, ego_yaw, pos)
    
    return distance, longitudinal, lateral
