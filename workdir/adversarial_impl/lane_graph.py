# -*- coding: utf-8 -*-
"""
lane_graph.py - 车道图导航模块 (vNext)

提供基于车道拓扑的路径规划功能：
- 从 UnifiedMap.vector_map 构建车道图
- Dijkstra 最短路径规划
- 可达性判断
- 拦截点（rendezvous）规划

核心解决痛点(1)：任意位置的对抗行为生成
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple, Any
from heapq import heappush, heappop
from collections import defaultdict

from .constants import normalize_angle


@dataclass
class LaneNode:
    """车道节点"""
    lane_id: str
    center_xy: np.ndarray       # [N, 2] 中心线点
    length: float
    speed_limit: float = 10.0
    next_lanes: List[str] = field(default_factory=list)
    prev_lanes: List[str] = field(default_factory=list)
    left_lane: Optional[str] = None
    right_lane: Optional[str] = None
    
    @property
    def start_point(self) -> np.ndarray:
        """车道起点"""
        return self.center_xy[0] if len(self.center_xy) > 0 else np.array([0., 0.])
    
    @property
    def end_point(self) -> np.ndarray:
        """车道终点"""
        return self.center_xy[-1] if len(self.center_xy) > 0 else np.array([0., 0.])


@dataclass
class RoutePlan:
    """路径规划结果"""
    lane_sequence: List[str]    # 车道ID序列
    waypoints: np.ndarray       # [M, 2] 合并后的路径点
    total_length: float
    estimated_time: float
    is_reachable: bool
    
    def get_point_at_distance(self, distance: float) -> Optional[np.ndarray]:
        """获取距离起点指定距离处的点"""
        if self.waypoints is None or len(self.waypoints) < 2:
            return None
        
        cumulative = 0.0
        for i in range(len(self.waypoints) - 1):
            segment_len = np.linalg.norm(self.waypoints[i + 1] - self.waypoints[i])
            if cumulative + segment_len >= distance:
                ratio = (distance - cumulative) / (segment_len + 1e-6)
                return self.waypoints[i] + ratio * (self.waypoints[i + 1] - self.waypoints[i])
            cumulative += segment_len
        
        return self.waypoints[-1]


class LaneGraph:
    """
    车道图导航器
    
    基于 UnifiedMap.vector_map 构建，提供：
    - 最短路径规划（Dijkstra）
    - 可达性判断
    - 换道路径生成
    - 拦截点规划
    
    解决痛点(1)：任意位置都能规划到交互走廊的路径
    """
    
    def __init__(self, unified_map, default_speed: float = 8.0):
        """
        初始化车道图
        
        Args:
            unified_map: HUGSIM 的 UnifiedMap 实例
            default_speed: 默认车速（用于时间估计）
        """
        self.unified_map = unified_map
        self.vector_map = unified_map.vector_map if unified_map is not None else None
        self.default_speed = default_speed
        self.nodes: Dict[str, LaneNode] = {}
        self._adjacency: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        
        # v8.1: 存储坐标转换参数（用于本地↔世界坐标转换）
        # v8.18: 使用原始yaw（ego_start_yaw_original）进行坐标转换
        # 原因: NPC的本地坐标(a,b)是基于原始坐标系定义的，不是修正后的坐标系
        self._ego_start_pos = None
        self._ego_start_yaw = None
        if unified_map is not None:
            if hasattr(unified_map, 'ego_start_pos'):
                self._ego_start_pos = np.array(unified_map.ego_start_pos, dtype=np.float64)
            # v8.18: 优先使用原始yaw进行坐标转换
            if hasattr(unified_map, 'ego_start_yaw_original'):
                self._ego_start_yaw = float(unified_map.ego_start_yaw_original)
                pass  # v16.0: 减少打印
            elif hasattr(unified_map, 'ego_start_yaw'):
                self._ego_start_yaw = float(unified_map.ego_start_yaw)
        
        # 懒加载标记
        self._built = False
    
    def _ensure_built(self):
        """确保图已构建"""
        if not self._built:
            self._build_graph()
            self._built = True
    
    def _build_graph(self):
        """
        从 vector_map 构建车道图
        
        注意：trajdata 的 vector_map API 可能有所不同，需要适配
        """
        if self.vector_map is None:
            pass  # v16.0: 减少打印
            return
        
        try:
            # 尝试获取所有车道
            # trajdata API: vector_map.lanes 或 vector_map.get_lanes()
            lanes = self._get_all_lanes()
            
            for lane in lanes:
                lane_id = self._get_lane_id(lane)
                if lane_id is None:
                    continue
                
                # 获取中心线
                center_xy = self._get_lane_center(lane)
                if center_xy is None or len(center_xy) < 2:
                    continue
                
                # 计算长度
                length = self._compute_lane_length(center_xy)
                
                # 获取速度限制
                speed_limit = self._get_speed_limit(lane)
                
                # 获取连接关系
                next_lanes = self._get_next_lanes(lane)
                prev_lanes = self._get_prev_lanes(lane)
                left_lane = self._get_left_lane(lane)
                right_lane = self._get_right_lane(lane)
                
                # 创建节点
                node = LaneNode(
                    lane_id=lane_id,
                    center_xy=center_xy,
                    length=length,
                    speed_limit=speed_limit,
                    next_lanes=next_lanes,
                    prev_lanes=prev_lanes,
                    left_lane=left_lane,
                    right_lane=right_lane
                )
                self.nodes[lane_id] = node
            
            # 构建邻接表（用于 Dijkstra）
            self._build_adjacency()
            
            pass  # v16.0: 减少打印
            
        except Exception as e:
            pass  # v16.0: 静默处理graph构建错误
            import traceback
            traceback.print_exc()
    
    def _get_all_lanes(self) -> List[Any]:
        """获取所有车道（适配不同 API）"""
        try:
            # trajdata 风格
            if hasattr(self.vector_map, 'lanes'):
                return list(self.vector_map.lanes.values()) if isinstance(self.vector_map.lanes, dict) else list(self.vector_map.lanes)
            elif hasattr(self.vector_map, 'get_lanes'):
                return self.vector_map.get_lanes()
            elif hasattr(self.vector_map, 'get_road_lanes'):
                return self.vector_map.get_road_lanes()
            else:
                # 尝试迭代
                return list(self.vector_map)
        except Exception:
            return []
    
    def _get_lane_id(self, lane) -> Optional[str]:
        """获取车道 ID"""
        if hasattr(lane, 'id'):
            return str(lane.id)
        elif hasattr(lane, 'lane_id'):
            return str(lane.lane_id)
        elif hasattr(lane, 'name'):
            return str(lane.name)
        return None
    
    def _get_lane_center(self, lane) -> Optional[np.ndarray]:
        """获取车道中心线"""
        try:
            if hasattr(lane, 'center'):
                center = lane.center
                if hasattr(center, 'xy'):
                    return np.array(center.xy)
                elif hasattr(center, 'points'):
                    return np.array(center.points)[:, :2]
                else:
                    return np.array(center)[:, :2]
            elif hasattr(lane, 'centerline'):
                return np.array(lane.centerline)[:, :2]
            elif hasattr(lane, 'polyline'):
                return np.array(lane.polyline)[:, :2]
        except Exception:
            pass
        return None
    
    def _compute_lane_length(self, center_xy: np.ndarray) -> float:
        """计算车道长度"""
        if len(center_xy) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(center_xy, axis=0), axis=1).sum())
    
    def _get_speed_limit(self, lane) -> float:
        """获取速度限制"""
        if hasattr(lane, 'speed_limit'):
            return float(lane.speed_limit) if lane.speed_limit else self.default_speed
        return self.default_speed
    
    def _get_next_lanes(self, lane) -> List[str]:
        """获取后继车道"""
        try:
            if hasattr(lane, 'next_lanes'):
                return [str(lid) for lid in lane.next_lanes]
            elif hasattr(lane, 'successors'):
                return [str(lid) for lid in lane.successors]
        except Exception:
            pass
        return []
    
    def _get_prev_lanes(self, lane) -> List[str]:
        """获取前驱车道"""
        try:
            if hasattr(lane, 'prev_lanes'):
                return [str(lid) for lid in lane.prev_lanes]
            elif hasattr(lane, 'predecessors'):
                return [str(lid) for lid in lane.predecessors]
        except Exception:
            pass
        return []
    
    def _get_left_lane(self, lane) -> Optional[str]:
        """获取左侧相邻车道"""
        try:
            if hasattr(lane, 'left_lane') and lane.left_lane:
                return str(lane.left_lane)
            elif hasattr(lane, 'adj_lanes_left') and lane.adj_lanes_left:
                return str(lane.adj_lanes_left[0])
        except Exception:
            pass
        return None
    
    def _get_right_lane(self, lane) -> Optional[str]:
        """获取右侧相邻车道"""
        try:
            if hasattr(lane, 'right_lane') and lane.right_lane:
                return str(lane.right_lane)
            elif hasattr(lane, 'adj_lanes_right') and lane.adj_lanes_right:
                return str(lane.adj_lanes_right[0])
        except Exception:
            pass
        return None
    
    def _build_adjacency(self):
        """构建邻接表"""
        self._adjacency.clear()
        
        for lane_id, node in self.nodes.items():
            # 后继车道：权重 = 当前车道长度 / 速度
            cost = node.length / max(node.speed_limit, 1.0)
            
            for next_id in node.next_lanes:
                if next_id in self.nodes:
                    self._adjacency[lane_id].append((next_id, cost))
            
            # 换道：权重 = 换道惩罚（稍高于直行）
            lane_change_penalty = 2.0
            
            if node.left_lane and node.left_lane in self.nodes:
                self._adjacency[lane_id].append((node.left_lane, lane_change_penalty))
            
            if node.right_lane and node.right_lane in self.nodes:
                self._adjacency[lane_id].append((node.right_lane, lane_change_penalty))
    
    def get_current_lane(self, position: np.ndarray, yaw: float = 0.0) -> Optional[str]:
        """
        获取当前所在车道
        
        Args:
            position: [x, y] 位置
            yaw: 航向角（用于方向过滤）
        
        Returns:
            车道 ID 或 None
        """
        self._ensure_built()
        
        if len(self.nodes) == 0:
            return None
        
        best_lane = None
        best_dist = float('inf')
        
        for lane_id, node in self.nodes.items():
            if node.center_xy is None or len(node.center_xy) < 2:
                continue
            
            # 计算到中心线的最小距离
            dists = np.linalg.norm(node.center_xy - position, axis=1)
            min_dist = dists.min()
            
            if min_dist < best_dist:
                best_dist = min_dist
                best_lane = lane_id
        
        # 距离阈值（超过一定距离认为不在任何车道上）
        if best_dist > 5.0:
            return None
        
        return best_lane
    
    def get_lane_id(self, x: float, y: float) -> Optional[str]:
        """
        获取指定位置所在的车道ID
        
        这是 get_current_lane 的简化接口，用于 PositionAnalyzer 的同车道检测。
        
        Args:
            x: x坐标（世界坐标）
            y: y坐标（世界坐标）
        
        Returns:
            车道 ID 或 None
        """
        return self.get_current_lane(np.array([x, y]))
    
    def get_lane_id_local(self, a: float, b: float) -> Optional[str]:
        """
        v8.1: 获取本地坐标位置所在的车道ID
        
        自动进行本地→世界坐标转换后查询
        
        Args:
            a: 本地a坐标（lateral）
            b: 本地b坐标（longitudinal）
        
        Returns:
            车道 ID 或 None
        """
        world_pos = self.local_to_world(np.array([a, b]))
        if world_pos is None:
            return None
        return self.get_current_lane(world_pos)
    
    def local_to_world(self, local_pos: np.ndarray) -> Optional[np.ndarray]:
        """
        v8.1: 本地坐标 (a, b) → 世界坐标 (x, y)
        
        Args:
            local_pos: [a, b] 本地坐标
        
        Returns:
            [x, y] 世界坐标，如果无法转换返回 None
        """
        if self._ego_start_pos is None or self._ego_start_yaw is None:
            return None
        
        a, b = float(local_pos[0]), float(local_pos[1])
        
        # 使用与CachedUnifiedMap相同的转换公式
        alpha = np.arctan2(a, b)  # arctan2(a, b)
        beta = self._ego_start_yaw - alpha
        dist = np.sqrt(a**2 + b**2)
        delta_x = dist * np.cos(beta)
        delta_y = dist * np.sin(beta)
        
        world_x = delta_x + self._ego_start_pos[0]
        world_y = delta_y + self._ego_start_pos[1]
        
        return np.array([world_x, world_y])
    
    def world_to_local(self, world_pos: np.ndarray) -> Optional[np.ndarray]:
        """
        v8.1: 世界坐标 (x, y) → 本地坐标 (a, b)
        
        Args:
            world_pos: [x, y] 世界坐标
        
        Returns:
            [a, b] 本地坐标，如果无法转换返回 None
        """
        if self._ego_start_pos is None or self._ego_start_yaw is None:
            return None
        
        dx = world_pos[0] - self._ego_start_pos[0]
        dy = world_pos[1] - self._ego_start_pos[1]
        
        beta = np.arctan2(dy, dx)
        alpha = self._ego_start_yaw - beta
        dist = np.sqrt(dx**2 + dy**2)
        
        a = dist * np.sin(alpha)
        b = dist * np.cos(alpha)
        
        return np.array([a, b])
    
    def get_nearest_lane_point_local(self, local_pos: np.ndarray) -> Optional[np.ndarray]:
        """
        v8.1: 获取本地坐标位置最近的车道中心点（返回本地坐标）
        
        Args:
            local_pos: [a, b] 本地坐标
        
        Returns:
            [a, b] 最近车道点的本地坐标，如果无法找到返回 None
        """
        world_pos = self.local_to_world(local_pos)
        if world_pos is None:
            return None
        
        best_point = self._find_nearest_point_world(world_pos)
        if best_point is None:
            return None
        
        return self.world_to_local(best_point)
    
    def _find_nearest_point_world(self, world_pos: np.ndarray) -> Optional[np.ndarray]:
        """
        找到世界坐标位置最近的车道中心点
        """
        self._ensure_built()
        
        if len(self.nodes) == 0:
            return None
        
        best_point = None
        best_dist = float('inf')
        
        for lane_id, node in self.nodes.items():
            if node.center_xy is not None and len(node.center_xy) > 0:
                dists = np.linalg.norm(node.center_xy - world_pos, axis=1)
                min_idx = dists.argmin()
                if dists[min_idx] < best_dist:
                    best_dist = dists[min_idx]
                    best_point = node.center_xy[min_idx]
        
        return best_point
    
    def get_lane_yaw_local(self, local_pos: np.ndarray) -> Optional[float]:
        """
        v36.0: 获取本地坐标位置处车道的前进方向 yaw（HUGSIM 本地坐标系）
        
        用于车道跟随：NPC 可以用返回的 yaw 作为 target_yaw 来沿车道行驶。
        
        算法：找到最近车道上最近的点及其下一个点，用两点连线方向
        计算世界坐标方向，再转换为 HUGSIM 本地坐标系的 yaw。
        
        Args:
            local_pos: [a, b] 本地坐标
        
        Returns:
            车道方向的 yaw（HUGSIM 本地坐标系：a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt），
            如果无法计算返回 None
        """
        world_pos = self.local_to_world(local_pos)
        if world_pos is None:
            return None
        
        self._ensure_built()
        if len(self.nodes) == 0:
            return None
        
        best_lane_id = None
        best_idx = 0
        best_dist = float('inf')
        
        for lane_id, node in self.nodes.items():
            if node.center_xy is None or len(node.center_xy) < 2:
                continue
            dists = np.linalg.norm(node.center_xy - world_pos, axis=1)
            min_idx = int(dists.argmin())
            if dists[min_idx] < best_dist:
                best_dist = dists[min_idx]
                best_lane_id = lane_id
                best_idx = min_idx
        
        if best_lane_id is None:
            return None
        
        center_xy = self.nodes[best_lane_id].center_xy
        if best_idx >= len(center_xy) - 1:
            best_idx = len(center_xy) - 2
        
        p0_world = center_xy[best_idx]
        p1_world = center_xy[best_idx + 1]
        
        p0_local = self.world_to_local(p0_world)
        p1_local = self.world_to_local(p1_world)
        if p0_local is None or p1_local is None:
            return None
        
        da = p1_local[0] - p0_local[0]
        db = p1_local[1] - p0_local[1]
        if abs(da) < 1e-8 and abs(db) < 1e-8:
            return None
        
        return float(np.arctan2(-da, db))

    def get_distance_to_lane_local(self, local_pos: np.ndarray) -> Optional[float]:
        """
        v8.1: 获取本地坐标位置到最近车道的距离
        
        Args:
            local_pos: [a, b] 本地坐标
        
        Returns:
            距离（米），如果无法计算返回 None
        """
        world_pos = self.local_to_world(local_pos)
        if world_pos is None:
            return None
        
        self._ensure_built()
        
        if len(self.nodes) == 0:
            return None
        
        min_dist = float('inf')
        for lane_id, node in self.nodes.items():
            if node.center_xy is not None and len(node.center_xy) > 0:
                dists = np.linalg.norm(node.center_xy - world_pos, axis=1)
                dist = dists.min()
                if dist < min_dist:
                    min_dist = dist
        
        return min_dist if min_dist < float('inf') else None
    
    def shortest_path(
        self, 
        start_lane: str, 
        goal_lane: str,
        max_iterations: int = 1000
    ) -> RoutePlan:
        """
        Dijkstra 最短路径规划
        
        Args:
            start_lane: 起始车道 ID
            goal_lane: 目标车道 ID
            max_iterations: 最大迭代次数
        
        Returns:
            RoutePlan: 规划结果
        """
        self._ensure_built()
        
        # 不可达的默认返回
        unreachable = RoutePlan(
            lane_sequence=[],
            waypoints=np.array([]),
            total_length=float('inf'),
            estimated_time=float('inf'),
            is_reachable=False
        )
        
        if start_lane not in self.nodes or goal_lane not in self.nodes:
            return unreachable
        
        if start_lane == goal_lane:
            node = self.nodes[start_lane]
            return RoutePlan(
                lane_sequence=[start_lane],
                waypoints=node.center_xy.copy(),
                total_length=node.length,
                estimated_time=node.length / max(node.speed_limit, 1.0),
                is_reachable=True
            )
        
        # Dijkstra
        dist = {start_lane: 0.0}
        prev = {start_lane: None}
        pq = [(0.0, start_lane)]
        visited = set()
        iterations = 0
        
        while pq and iterations < max_iterations:
            iterations += 1
            current_dist, current = heappop(pq)
            
            if current in visited:
                continue
            visited.add(current)
            
            if current == goal_lane:
                break
            
            for neighbor, edge_cost in self._adjacency.get(current, []):
                if neighbor in visited:
                    continue
                
                new_dist = current_dist + edge_cost
                if neighbor not in dist or new_dist < dist[neighbor]:
                    dist[neighbor] = new_dist
                    prev[neighbor] = current
                    heappush(pq, (new_dist, neighbor))
        
        # 重建路径
        if goal_lane not in prev:
            return unreachable
        
        path = []
        current = goal_lane
        while current is not None:
            path.append(current)
            current = prev[current]
        path.reverse()
        
        # 合并路径点
        waypoints = self._merge_lane_waypoints(path)
        total_length = sum(self.nodes[lid].length for lid in path if lid in self.nodes)
        estimated_time = dist.get(goal_lane, float('inf'))
        
        return RoutePlan(
            lane_sequence=path,
            waypoints=waypoints,
            total_length=total_length,
            estimated_time=estimated_time,
            is_reachable=True
        )
    
    def _merge_lane_waypoints(self, lane_ids: List[str]) -> np.ndarray:
        """合并车道路径点"""
        all_points = []
        
        for lid in lane_ids:
            if lid in self.nodes:
                node = self.nodes[lid]
                if node.center_xy is not None and len(node.center_xy) > 0:
                    all_points.append(node.center_xy)
        
        if not all_points:
            return np.array([])
        
        return np.vstack(all_points)
    
    def find_rendezvous_lane(
        self,
        agent_pos: np.ndarray,
        agent_yaw: float,
        ego_pos: np.ndarray,
        ego_yaw: float = 0.0,
        ego_future: Optional[np.ndarray] = None,
        lookahead_distance: float = 50.0,
        direction_threshold: float = np.pi / 3  # 60度方向一致性阈值
    ) -> Optional[Dict[str, Any]]:
        """
        找到最佳拦截点（rendezvous）- vNext增强版
        
        基于 ego 的预测轨迹，找到周车可达且能形成对抗的位置
        
        vNext改进 (P0-2)：
        - 加入方向一致性约束（夹角 < 60°）
        - 综合 ETA + 距离 + 方向一致性 评分
        - 避免路口选错方向
        
        Args:
            agent_pos: [x, y] 周车当前位置
            agent_yaw: 周车当前航向
            ego_pos: [x, y] 主车当前位置
            ego_yaw: 主车当前航向
            ego_future: [T, 4] 主车预测轨迹 (x, y, yaw, v)
            lookahead_distance: 前瞻距离
            direction_threshold: 方向一致性阈值（弧度）
        
        Returns:
            Dict with 'lane_id', 'position', 'eta', 'route', 'direction_score' or None
        """
        self._ensure_built()
        
        if len(self.nodes) == 0:
            return None
        
        # 获取周车当前车道
        agent_lane = self.get_current_lane(agent_pos, agent_yaw)
        if agent_lane is None:
            agent_lane = self._find_nearest_lane(agent_pos)
        
        if agent_lane is None:
            return None
        
        # 采样候选拦截点（带方向信息）
        candidates = []  # [(pos, target_yaw), ...]
        
        # 1. 从 ego_future 采样点（包含方向信息）
        if ego_future is not None and len(ego_future) > 0:
            sample_indices = [len(ego_future) // 4, len(ego_future) // 2, 
                            3 * len(ego_future) // 4, len(ego_future) - 1]
            for idx in sample_indices:
                if idx < len(ego_future):
                    future_point = ego_future[idx]
                    if hasattr(future_point, 'numpy'):
                        future_point = future_point.numpy()
                    pos = np.array(future_point[:2])
                    target_yaw = float(future_point[2]) if len(future_point) > 2 else ego_yaw
                    candidates.append((pos, target_yaw))
        
        # 2. ego 当前位置前方采样（沿车道方向）
        ego_lane = self.get_current_lane(ego_pos, ego_yaw)
        if ego_lane and ego_lane in self.nodes:
            node = self.nodes[ego_lane]
            for dist in [20, 40, 60]:
                if dist < node.length and len(node.center_xy) >= 2:
                    ratio = dist / node.length
                    idx = int(ratio * (len(node.center_xy) - 1))
                    idx = min(idx, len(node.center_xy) - 1)
                    pos = node.center_xy[idx]
                    # 计算车道方向
                    lane_yaw = self._compute_lane_direction(node.center_xy, idx)
                    candidates.append((pos, lane_yaw))
        
        # 3. ego 当前位置（使用 ego 方向）
        candidates.append((ego_pos, ego_yaw))
        
        # 评估每个候选点
        best_candidate = None
        best_score = float('inf')
        best_route = None
        best_direction_score = 0.0
        
        for pos, target_yaw in candidates:
            target_lane = self.get_current_lane(pos, target_yaw)
            if target_lane is None:
                target_lane = self._find_nearest_lane(pos)
            
            if target_lane is None:
                continue
            
            route = self.shortest_path(agent_lane, target_lane)
            if not route.is_reachable:
                continue
            
            # === vNext: 方向一致性检查 ===
            direction_score = self._compute_direction_score(
                agent_pos, agent_yaw, pos, target_yaw, route
            )
            
            # 方向差异过大则跳过（避免路口选错方向）
            if direction_score < 0.5:  # cos(60°) ≈ 0.5
                continue
            
            # === 综合评分 ===
            # ETA + 距离惩罚 - 方向奖励
            dist_to_ego = np.linalg.norm(pos - ego_pos)
            score = (route.estimated_time 
                    + 0.1 * dist_to_ego 
                    - 2.0 * direction_score)  # 方向一致性奖励
            
            if score < best_score:
                best_score = score
                best_candidate = pos
                best_route = route
                best_direction_score = direction_score
        
        if best_candidate is None or best_route is None:
            return None
        
        return {
            'lane_id': best_route.lane_sequence[-1] if best_route.lane_sequence else None,
            'position': best_candidate,
            'eta': best_route.estimated_time,
            'route': best_route,
            'lane_sequence': best_route.lane_sequence,
            'direction_score': best_direction_score
        }
    
    def _compute_lane_direction(self, center_xy: np.ndarray, idx: int) -> float:
        """计算车道在指定索引处的方向"""
        if len(center_xy) < 2:
            return 0.0
        
        # 使用前后点计算方向
        if idx >= len(center_xy) - 1:
            idx = len(center_xy) - 2
        
        dx = center_xy[idx + 1, 0] - center_xy[idx, 0]
        dy = center_xy[idx + 1, 1] - center_xy[idx, 1]
        
        return float(np.arctan2(dy, dx))
    
    def _compute_direction_score(
        self,
        agent_pos: np.ndarray,
        agent_yaw: float,
        target_pos: np.ndarray,
        target_yaw: float,
        route: 'RoutePlan'
    ) -> float:
        """
        计算方向一致性评分
        
        评估周车沿规划路径到达目标点后，是否与目标方向一致
        
        Returns:
            方向一致性得分 [0, 1]，1表示完全一致
        """
        # 计算从周车到目标点的向量方向
        vec = target_pos - agent_pos
        approach_yaw = np.arctan2(vec[1], vec[0])
        
        # 计算与目标方向的夹角
        yaw_diff = abs(normalize_angle(approach_yaw - target_yaw))
        
        # cos 转换为 [0, 1] 分数
        # 夹角越小（方向越一致），得分越高
        direction_score = max(0, np.cos(yaw_diff))
        
        return float(direction_score)
    
    def _find_nearest_lane(self, position: np.ndarray) -> Optional[str]:
        """找到最近的车道"""
        best_lane = None
        best_dist = float('inf')
        
        for lane_id, node in self.nodes.items():
            if node.center_xy is None or len(node.center_xy) == 0:
                continue
            
            dists = np.linalg.norm(node.center_xy - position, axis=1)
            min_dist = dists.min()
            
            if min_dist < best_dist:
                best_dist = min_dist
                best_lane = lane_id
        
        return best_lane
    
    def is_reachable(self, from_lane: str, to_lane: str) -> bool:
        """检查两个车道之间是否可达"""
        route = self.shortest_path(from_lane, to_lane)
        return route.is_reachable
    
    def get_lane_waypoints(self, lane_id: str) -> Optional[np.ndarray]:
        """获取车道路径点"""
        if lane_id in self.nodes:
            return self.nodes[lane_id].center_xy.copy()
        return None
