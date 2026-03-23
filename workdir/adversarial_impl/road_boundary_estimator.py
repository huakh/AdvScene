# -*- coding: utf-8 -*-
"""
道路边界估计器 (RoadBoundaryEstimator)

在无HD地图时，基于场景初始条件估计道路边界约束：
1. 基于Ego初始位置和航向估计主道路方向
2. 基于NPC初始位置估计道路范围
3. 提供边界检查接口

HUGSIM坐标系:
- a轴: 横向 (左为正)
- b轴: 纵向 (前为正)
- yaw=0时朝向b轴正方向
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict

from .constants import normalize_angle


@dataclass
class RoadSegment:
    """道路段定义"""
    center_a: float          # 中心线a坐标
    center_b: float          # 中心线b坐标
    heading: float           # 道路方向 (yaw)
    half_width: float        # 半宽度
    length: float            # 长度
    
    def contains_point(self, a: float, b: float, margin: float = 0.0) -> bool:
        """检查点是否在道路段内"""
        # 转换到道路局部坐标系
        da = a - self.center_a
        db = b - self.center_b
        
        # 旋转到道路坐标系 (HUGSIM: yaw=0时朝b轴正方向)
        cos_h = np.cos(self.heading)
        sin_h = np.sin(self.heading)
        
        # 纵向距离 (沿道路方向)
        longitudinal = -da * sin_h + db * cos_h
        # 横向距离 (垂直于道路)
        lateral = -da * cos_h - db * sin_h
        
        # 检查是否在道路范围内
        in_length = -self.length * 0.5 <= longitudinal <= self.length * 1.5
        in_width = abs(lateral) <= self.half_width + margin
        
        return in_length and in_width
    
    def get_lateral_distance(self, a: float, b: float) -> float:
        """获取点到道路中心线的横向距离"""
        da = a - self.center_a
        db = b - self.center_b
        
        cos_h = np.cos(self.heading)
        sin_h = np.sin(self.heading)
        
        # 横向距离
        lateral = -da * cos_h - db * sin_h
        return lateral


class RoadBoundaryEstimator:
    """
    道路边界估计器
    
    在无HD地图时提供道路边界约束：
    1. 基于初始条件估计道路几何
    2. 提供边界检查
    3. 约束轨迹生成
    """
    
    # 默认参数
    DEFAULT_LANE_WIDTH = 3.5      # 默认车道宽度
    DEFAULT_ROAD_WIDTH = 12.0     # 默认道路总宽度 (约3车道)
    DEFAULT_ROAD_LENGTH = 100.0   # 默认道路长度
    MAX_LATERAL_OFFSET = 8.0      # 最大允许横向偏移
    
    def __init__(self):
        """初始化估计器"""
        self._main_road: Optional[RoadSegment] = None
        self._side_roads: List[RoadSegment] = []
        self._initialized = False
        self._ego_initial_state: Optional[np.ndarray] = None
        self._npc_initial_states: Dict[str, np.ndarray] = {}
    
    def initialize_from_scene(
        self,
        ego_state: np.ndarray,
        npc_states: Dict[str, np.ndarray]
    ):
        """
        从场景初始条件初始化道路边界
        
        Args:
            ego_state: Ego初始状态 [a, b, yaw, v]
            npc_states: NPC初始状态字典 {agent_id: [a, b, yaw, v]}
        """
        self._ego_initial_state = ego_state.copy()
        self._npc_initial_states = {k: v.copy() for k, v in npc_states.items()}
        
        # 估计主道路 (基于Ego)
        ego_a, ego_b, ego_yaw = ego_state[0], ego_state[1], ego_state[2]
        self._main_road = RoadSegment(
            center_a=ego_a,
            center_b=ego_b,
            heading=ego_yaw,
            half_width=self.DEFAULT_ROAD_WIDTH / 2,
            length=self.DEFAULT_ROAD_LENGTH
        )
        
        # 检测并添加侧道路 (基于NPC位置和航向)
        self._side_roads = []
        for agent_id, npc_state in npc_states.items():
            npc_a, npc_b, npc_yaw = npc_state[0], npc_state[1], npc_state[2]
            
            # 检查NPC航向是否与主道路不同 (>30度差异视为侧道路)
            yaw_diff = normalize_angle(npc_yaw - ego_yaw)
            if abs(yaw_diff) > np.radians(30):
                # 这是侧道路上的NPC
                side_road = RoadSegment(
                    center_a=npc_a,
                    center_b=npc_b,
                    heading=npc_yaw,
                    half_width=self.DEFAULT_LANE_WIDTH * 1.5,  # 侧道路较窄
                    length=50.0
                )
                self._side_roads.append(side_road)
        
        self._initialized = True
        # v16.0: 减少打印
    
    def is_within_road(
        self, 
        a: float, 
        b: float, 
        yaw: float = 0.0,
        margin: float = 1.0
    ) -> bool:
        """
        检查位置是否在道路范围内
        
        Args:
            a, b: 位置坐标
            yaw: 航向 (可选，用于匹配道路方向)
            margin: 边界余量
            
        Returns:
            bool: 是否在道路内
        """
        if not self._initialized:
            return True  # 未初始化时默认通过
        
        # 检查主道路
        if self._main_road.contains_point(a, b, margin):
            return True
        
        # 检查侧道路
        for side_road in self._side_roads:
            if side_road.contains_point(a, b, margin):
                return True
        
        return False
    
    def get_nearest_road_lateral_distance(self, a: float, b: float) -> float:
        """获取到最近道路中心线的横向距离"""
        if not self._initialized:
            return 0.0
        
        min_dist = float('inf')
        
        # 检查主道路
        dist = abs(self._main_road.get_lateral_distance(a, b))
        min_dist = min(min_dist, dist)
        
        # 检查侧道路
        for side_road in self._side_roads:
            dist = abs(side_road.get_lateral_distance(a, b))
            min_dist = min(min_dist, dist)
        
        return min_dist
    
    def constrain_position(
        self,
        a: float,
        b: float,
        yaw: float,
        reference_road: Optional[RoadSegment] = None
    ) -> Tuple[float, float]:
        """
        将位置约束到道路范围内
        
        Args:
            a, b: 原始位置
            yaw: 航向
            reference_road: 参考道路 (可选)
            
        Returns:
            (constrained_a, constrained_b): 约束后的位置
        """
        if not self._initialized:
            return a, b
        
        # 选择最匹配的道路
        road = reference_road or self._find_best_matching_road(a, b, yaw)
        if road is None:
            road = self._main_road
        
        # 计算横向偏移
        lateral = road.get_lateral_distance(a, b)
        
        # 如果超出边界，约束到边界内
        max_lateral = road.half_width - 1.0  # 留1米余量
        if abs(lateral) > max_lateral:
            # 需要约束
            correction = (abs(lateral) - max_lateral) * np.sign(lateral)
            
            # 在道路坐标系中修正
            cos_h = np.cos(road.heading)
            sin_h = np.sin(road.heading)
            
            # 横向修正 (HUGSIM: lateral = -da*cos(yaw) - db*sin(yaw))
            # 反向修正: da = -correction * cos(yaw), db = -correction * sin(yaw)
            a_new = a + correction * cos_h
            b_new = b + correction * sin_h
            
            return a_new, b_new
        
        return a, b
    
    def get_road_bounds_at_position(
        self,
        a: float,
        b: float,
        yaw: float
    ) -> Tuple[float, float]:
        """
        获取当前位置的道路边界 (横向)
        
        Returns:
            (left_bound, right_bound): 相对于当前位置的左右边界
        """
        if not self._initialized:
            return -self.MAX_LATERAL_OFFSET, self.MAX_LATERAL_OFFSET
        
        road = self._find_best_matching_road(a, b, yaw)
        if road is None:
            road = self._main_road
        
        lateral = road.get_lateral_distance(a, b)
        left_bound = road.half_width - lateral
        right_bound = road.half_width + lateral
        
        return left_bound, right_bound
    
    def _find_best_matching_road(
        self,
        a: float,
        b: float,
        yaw: float
    ) -> Optional[RoadSegment]:
        """找到最匹配的道路"""
        best_road = None
        best_score = float('inf')
        
        # 检查主道路
        main_dist = abs(self._main_road.get_lateral_distance(a, b))
        main_yaw_diff = abs(normalize_angle(yaw - self._main_road.heading))
        main_score = main_dist + main_yaw_diff * 5  # 航向差异权重更高
        
        if main_score < best_score:
            best_score = main_score
            best_road = self._main_road
        
        # 检查侧道路
        for side_road in self._side_roads:
            side_dist = abs(side_road.get_lateral_distance(a, b))
            side_yaw_diff = abs(normalize_angle(yaw - side_road.heading))
            side_score = side_dist + side_yaw_diff * 5
            
            if side_score < best_score:
                best_score = side_score
                best_road = side_road
        
        return best_road
    
    def get_target_yaw_for_road(self, a: float, b: float, current_yaw: float) -> float:
        """
        获取应该转向的道路航向
        
        用于引导NPC从侧道路转向主道路
        """
        if not self._initialized:
            return current_yaw
        
        # 检查当前是否在侧道路上
        for side_road in self._side_roads:
            if side_road.contains_point(a, b, margin=2.0):
                # 在侧道路上，应该转向主道路
                return self._main_road.heading
        
        # 在主道路上，保持主道路方向
        return self._main_road.heading
