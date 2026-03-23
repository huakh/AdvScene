# -*- coding: utf-8 -*-
"""
位置分析模块 (PositionAnalyzer)

职责：计算NPC相对于主车的位置关系
- 坐标变换到主车参考系
- 位置分类 (BEHIND, AHEAD, LEFT, RIGHT, FAR)
- 同车道检测

Requirements: 1.1
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import numpy as np

from .constants import normalize_angle, get_far_distance_threshold

if TYPE_CHECKING:
    from .lane_graph import LaneGraph


class RelativePosition(Enum):
    """NPC相对于主车的位置分类"""
    BEHIND = "behind"      # 纵向距离 < -5m (在主车后方)
    AHEAD = "ahead"        # 纵向距离 > 5m (在主车前方)
    LEFT = "left"          # |纵向| <= 5m, 横向 > 1.5m (在主车左侧)
    RIGHT = "right"        # |纵向| <= 5m, 横向 < -1.5m (在主车右侧)
    FAR = "far"            # 距离 > 80m (距离过远)
    # v25.0新增：十字路口等横向远离场景
    LATERAL_APPROACH = "lateral_approach"  # 横向距离占比高，需要转向接近


@dataclass
class PositionInfo:
    """
    位置分析结果
    
    v25.1坐标约定修正：
    - longitudinal: + = NPC在Ego前方, - = NPC在Ego后方
    - lateral: + = NPC在Ego右侧, - = NPC在Ego左侧 (基于右手系)
    """
    position: RelativePosition      # 位置分类
    longitudinal: float             # 纵向距离 (+ = 前方, - = 后方)
    lateral: float                  # 横向距离 (+ = 右侧, - = 左侧) v25.1修正注释
    distance: float                 # 欧氏距离
    same_lane: bool                 # 是否在同一车道
    ego_lane_id: Optional[str]      # 主车当前车道ID
    npc_lane_id: Optional[str]      # NPC当前车道ID
    relative_yaw: float             # 相对航向角 (rad)
    relative_speed: float           # 相对速度 (m/s, + = NPC更快)


class PositionAnalyzer:
    """
    位置分析器
    
    计算NPC相对于主车的位置关系，用于行为选择决策。
    所有计算在主车参考系下进行。
    """
    
    # 位置分类阈值
    # v30.6: 统一使用constants.py中的阈值，避免不一致
    LONGITUDINAL_THRESHOLD = 5.0
    LATERAL_THRESHOLD = 2.5
    FAR_DISTANCE_THRESHOLD = 150.0  # 默认值，运行时通过 get_far_distance_threshold() 动态获取
    
    def __init__(self):
        """初始化位置分析器"""
        self.FAR_DISTANCE_THRESHOLD = get_far_distance_threshold()
    
    def analyze(
        self,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        lane_graph: Optional['LaneGraph'] = None,
        ego_prediction: Optional[np.ndarray] = None
    ) -> PositionInfo:
        """
        分析NPC相对于主车的位置
        
        Args:
            npc_state: NPC状态 [x, y, yaw, v]
            ego_state: 主车状态 [x, y, yaw, v]
            lane_graph: 车道图 (可选，用于同车道检测)
            ego_prediction: 主车预测轨迹 [T, 4] (可选，用于确定实际运动方向)
            
        Returns:
            PositionInfo: 位置分析结果
        """
        # 提取状态 (HUGSIM坐标系: a, b, yaw, v)
        npc_a, npc_b, npc_yaw, npc_v = npc_state[:4]
        ego_a, ego_b, ego_yaw, ego_v = ego_state[:4]
        
        # 计算相对位置 (HUGSIM坐标系)
        da = npc_a - ego_a
        db = npc_b - ego_b
        
        # v10.2: 使用 Ego 预测轨迹确定实际运动方向
        # 问题背景: Ego 的 yaw 值可能与实际运动方向不一致
        # (因为 Transfuser 控制器可能有复杂的行为逻辑)
        # 解决方案: 使用预测轨迹的位移方向作为"实际前进方向"
        if ego_prediction is not None and len(ego_prediction) >= 5:
            # 使用轨迹位移确定运动方向
            future_idx = min(len(ego_prediction) - 1, 10)  # 约 1-2 秒后
            ego_future_a = ego_prediction[future_idx, 0]
            ego_future_b = ego_prediction[future_idx, 1]
            
            move_da = ego_future_a - ego_a
            move_db = ego_future_b - ego_b
            move_dist = np.sqrt(move_da**2 + move_db**2)
            
            if move_dist > 0.5:  # 有明显位移才使用
                # 使用位移方向作为前进方向
                forward_a = move_da / move_dist
                forward_b = move_db / move_dist
                
                # 纵向距离 (沿位移方向, +表示在前方)
                longitudinal = da * forward_a + db * forward_b
                # 横向距离 (垂直于位移方向, 向右为正)
                lateral = da * forward_b - db * forward_a
            else:
                # 位移太小，fallback 到 yaw 计算
                longitudinal, lateral = self._compute_from_yaw(da, db, ego_yaw)
        else:
            # 无预测轨迹，使用 yaw 计算
            longitudinal, lateral = self._compute_from_yaw(da, db, ego_yaw)
        
        # 欧氏距离
        distance = np.sqrt(da**2 + db**2)
        
        # 相对航向角
        relative_yaw = normalize_angle(npc_yaw - ego_yaw)
        
        # 相对速度
        relative_speed = npc_v - ego_v
        
        # 位置分类
        position = self._classify_position(longitudinal, lateral, distance)
        
        # 同车道检测
        # v8.1: 使用LaneGraph的本地坐标查询方法（内部自动坐标转换）
        same_lane = False
        ego_lane_id = None
        npc_lane_id = None
        
        if lane_graph is not None and hasattr(lane_graph, 'get_lane_id_local'):
            # v8.1: 使用正确的本地坐标查询
            ego_lane_id = lane_graph.get_lane_id_local(ego_a, ego_b)
            npc_lane_id = lane_graph.get_lane_id_local(npc_a, npc_b)
            same_lane = (ego_lane_id is not None and 
                        npc_lane_id is not None and 
                        ego_lane_id == npc_lane_id)
        
        # 备用方案：使用横向距离判断同车道
        if ego_lane_id is None and npc_lane_id is None:
            LANE_WIDTH = 3.5  # 标准车道宽度
            if abs(lateral) < LANE_WIDTH / 2:
                same_lane = True
        
        return PositionInfo(
            position=position,
            longitudinal=longitudinal,
            lateral=lateral,
            distance=distance,
            same_lane=same_lane,
            ego_lane_id=ego_lane_id,
            npc_lane_id=npc_lane_id,
            relative_yaw=relative_yaw,
            relative_speed=relative_speed
        )
    
    def _classify_position(
        self,
        longitudinal: float,
        lateral: float,
        distance: float
    ) -> RelativePosition:
        """
        根据相对位置分类
        
        v25.0更新：增加十字路口侧方场景识别
        
        分类逻辑:
        1. 距离 > 150m → FAR
        2. v25.0新增: 横向距离占比高 → LATERAL_APPROACH (十字路口场景)
        3. 纵向 < -5m → BEHIND
        4. 纵向 > 5m → AHEAD
        5. |纵向| <= 5m:
           - 横向 < -1.5m → LEFT (NPC在ego左侧)
           - 横向 > +1.5m → RIGHT (NPC在ego右侧)
           - 否则根据纵向判断 AHEAD/BEHIND
        
        v10.1: 更新符号约定
        - 纵向: +表示在前方, -表示在后方
        - 横向: +表示在右侧, -表示在左侧
        """
        result = None
        
        # 远距离
        if distance > self.FAR_DISTANCE_THRESHOLD:
            result = RelativePosition.FAR
        
        # v25.1更新：十字路口侧方场景识别（放宽条件）
        # 关键改进：当横向距离占比较高时，判定为LATERAL_APPROACH
        # 这解决了十字路口NPC被错误判定为BEHIND的问题
        abs_lateral = abs(lateral)
        abs_longitudinal = abs(longitudinal)
        lateral_ratio = 0.0
        
        if result is None:
            # v25.1放宽条件：横向距离>5m（从8m降低）且 总距离>8m（从10m降低）
            # 这更好地识别十字路口侧方NPC场景
            if abs_lateral > 5.0 and distance > 8.0:
                total_offset = abs_lateral + abs_longitudinal
                if total_offset > 0:
                    lateral_ratio = abs_lateral / total_offset
                    # v25.1放宽条件：横向占比>30%（从35%降低）
                    if lateral_ratio > 0.30:
                        result = RelativePosition.LATERAL_APPROACH
        
        # 后方
        if result is None and longitudinal < -self.LONGITUDINAL_THRESHOLD:
            result = RelativePosition.BEHIND
        
        # 前方
        if result is None and longitudinal > self.LONGITUDINAL_THRESHOLD:
            result = RelativePosition.AHEAD
        
        # 侧方 (|纵向| <= 5m)
        # v10.1: 横向符号约定更新
        # lateral < -1.5 表示NPC在ego左侧 → LEFT
        # lateral > +1.5 表示NPC在ego右侧 → RIGHT
        if result is None and lateral < -self.LATERAL_THRESHOLD:
            result = RelativePosition.LEFT
        if result is None and lateral > self.LATERAL_THRESHOLD:
            result = RelativePosition.RIGHT
        
        # 非常接近，根据纵向判断
        if result is None:
            if longitudinal >= 0:
                result = RelativePosition.AHEAD
            else:
                result = RelativePosition.BEHIND
        
        return result
    
    @staticmethod
    def _compute_from_yaw(da: float, db: float, ego_yaw: float) -> tuple:
        """
        使用 yaw 计算纵向和横向距离
        
        v10.2: 使用 Ego 的运动学公式
        Ego: a += v * sin(yaw), b += v * cos(yaw)
        前进向量: (+sin(yaw), +cos(yaw))
        
        v11.0: 验证符号正确性
        - da = npc_a - ego_a (正值表示NPC的a坐标大于Ego)
        - db = npc_b - ego_b (正值表示NPC的b坐标大于Ego)
        - Ego前进方向 = (+sin(yaw), +cos(yaw))
        - longitudinal > 0 表示NPC在Ego前方
        - lateral > 0 表示NPC在Ego右侧 (基于右手系)
        """
        cos_yaw = np.cos(ego_yaw)
        sin_yaw = np.sin(ego_yaw)
        
        # 纵向距离 (沿 Ego 前进方向)
        # longitudinal = da * sin(yaw) + db * cos(yaw)
        # 正值 = NPC在Ego前方
        longitudinal = da * sin_yaw + db * cos_yaw
        
        # 横向距离 (垂直于前进方向)
        # lateral = da * cos(yaw) - db * sin(yaw)
        # 正值 = NPC在Ego右侧
        lateral = da * cos_yaw - db * sin_yaw
        
        return longitudinal, lateral
    
    def get_approach_direction(self, position_info: PositionInfo) -> str:
        """
        获取接近方向建议
        
        Args:
            position_info: 位置分析结果
            
        Returns:
            str: 接近方向 ("chase", "intercept", "wait", "nominal", "lateral_approach")
        """
        pos = position_info.position
        
        if pos == RelativePosition.FAR:
            return "nominal"  # 太远，正常驾驶
        elif pos == RelativePosition.BEHIND:
            return "chase"    # 后方，追赶
        elif pos == RelativePosition.AHEAD:
            return "wait"     # 前方，等待/减速
        elif pos == RelativePosition.LATERAL_APPROACH:
            return "lateral_approach"  # v25.0: 十字路口侧方，转向接近
        else:  # LEFT or RIGHT
            return "intercept"  # 侧方，拦截
