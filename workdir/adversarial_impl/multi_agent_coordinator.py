# -*- coding: utf-8 -*-
"""
多车协调模块 (MultiAgentCoordinator)

职责：协调多个NPC的对抗行为
- 角色分配 (BLOCKER, SQUEEZER, CHASER)
- 轨迹冲突检测与解决
- 优先级管理

Requirements: 6.1-6.5, 7.1-7.5, 8.1-8.3
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
import numpy as np

from .position_analyzer import RelativePosition, PositionInfo, PositionAnalyzer
from .trajectory_sampler import Trajectory, BehaviorType

if TYPE_CHECKING:
    from .lane_graph import LaneGraph


class NPCRole(Enum):
    """NPC角色"""
    BLOCKER = "blocker"              # 主要阻挡车辆 (前方阻挡)
    SQUEEZER = "squeezer"            # 侧方挤压车辆 (阻止变道，保持并行)
    CHASER = "chaser"                # 后方追赶车辆 (施加压力)
    SECONDARY_BLOCKER = "secondary_blocker"  # v24.0新增：次要阻挡车辆（双前方场景）
    NOMINAL = "nominal"              # 正常驾驶 (无对抗角色)


@dataclass
class CoordinationPlan:
    """协调计划"""
    role_assignments: Dict[str, NPCRole]           # NPC ID → 角色
    trajectories: Dict[str, Trajectory]            # NPC ID → 轨迹
    priorities: Dict[str, int]                     # NPC ID → 优先级 (数字越小优先级越高)
    conflicts_resolved: bool                       # 冲突是否已解决


@dataclass
class NPCInfo:
    """NPC信息"""
    npc_id: str
    state: np.ndarray                              # [x, y, yaw, v]
    position_info: PositionInfo                    # 相对主车的位置
    trajectory: Optional[Trajectory] = None        # 规划的轨迹


class MultiAgentCoordinator:
    """
    多车协调器
    
    v8.2: 通过全局轨迹规划实现NPC协调，而非被动碰撞检测
    
    负责协调多个NPC的对抗行为，确保：
    1. 角色分配合理 (有且仅有一个BLOCKER)
    2. NPC之间不发生碰撞 - 通过空间分离策略实现
    3. 优先级高的NPC优先执行
    
    协调策略:
    - BLOCKER: 负责前方阻挡，保持在ego正前方
    - SQUEEZER: 负责侧方挤压，保持在ego侧方，与BLOCKER保持横向分离
    - CHASER: 负责后方追赶，保持在ego后方
    """
    
    # v8.8: 基于轨迹的碰撞检测参数
    TRAJECTORY_COLLISION_DIST = 3.5  # 轨迹碰撞距离阈值（略大于实际检测3m）
    CONFLICT_CHECK_HORIZON = 4.0  # 冲突检测时域 (s)
    
    # v8.8: 空间分离参数（仅在轨迹交叉时触发）
    LATERAL_SEPARATION = 4.0    # 横向分离距离 (m)
    LONGITUDINAL_SEPARATION = 6.0  # 纵向分离距离 (m)
    
    def __init__(self):
        """初始化协调器"""
        self._position_analyzer = PositionAnalyzer()
        self._role_assignments: Dict[str, NPCRole] = {}
        self._priorities: Dict[str, int] = {}
        self._spatial_constraints: Dict[str, dict] = {}  # v8.2: 空间约束
    
    def coordinate(
        self,
        npc_states: Dict[str, np.ndarray],
        ego_state: np.ndarray,
        ego_prediction: Optional[np.ndarray],
        lane_graph: Optional['LaneGraph'],
        existing_trajectories: Optional[Dict[str, Trajectory]] = None
    ) -> CoordinationPlan:
        """
        协调多个NPC
        
        Args:
            npc_states: NPC状态字典 {npc_id: [x, y, yaw, v]}
            ego_state: 主车状态 [x, y, yaw, v]
            ego_prediction: 主车预测轨迹 [T, 4]
            lane_graph: 车道图
            existing_trajectories: 已有轨迹 (可选)
            
        Returns:
            CoordinationPlan: 协调计划
        """
        if len(npc_states) == 0:
            return CoordinationPlan(
                role_assignments={},
                trajectories={},
                priorities={},
                conflicts_resolved=True
            )
        
        # 1. 分析每个NPC的位置
        npc_infos = self._analyze_positions(npc_states, ego_state, lane_graph, ego_prediction)
        
        # 2. 分配角色
        role_assignments = self._assign_roles(npc_infos)
        
        # 3. 分配优先级
        priorities = self._assign_priorities(npc_infos, role_assignments)
        
        # v8.2: 4. 计算空间约束 - 确保NPCs轨迹不相交
        self._compute_spatial_constraints(npc_infos, role_assignments, ego_state)
        
        # 5. 检测并解决轨迹冲突
        trajectories = existing_trajectories or {}
        conflicts_resolved = self._resolve_conflicts(
            npc_infos, trajectories, priorities
        )
        
        return CoordinationPlan(
            role_assignments=role_assignments,
            trajectories=trajectories,
            priorities=priorities,
            conflicts_resolved=conflicts_resolved
        )
    
    def _compute_spatial_constraints(
        self,
        npc_infos: List[NPCInfo],
        role_assignments: Dict[str, NPCRole],
        ego_state: np.ndarray
    ):
        """
        v8.2: 计算每个NPC的空间约束，确保轨迹不相交
        
        策略:
        - BLOCKER: 占据ego正前方区域
        - SQUEEZER: 占据ego侧方区域，与BLOCKER横向分离
        - CHASER: 占据ego后方区域
        
        这些约束会传递给AdversarialController，用于轨迹生成
        """
        self._spatial_constraints = {}
        
        # 找出各角色的NPC
        blocker_id = None
        squeezer_ids = []
        
        for npc_id, role in role_assignments.items():
            if role == NPCRole.BLOCKER:
                blocker_id = npc_id
            elif role == NPCRole.SQUEEZER:
                squeezer_ids.append(npc_id)
        
        # 为每个NPC分配空间区域
        for npc_info in npc_infos:
            npc_id = npc_info.npc_id
            role = role_assignments.get(npc_id, NPCRole.NOMINAL)
            
            constraint = {
                'role': role,
                'avoid_zones': [],  # 需要避开的区域
                'target_zone': None  # 目标区域
            }
            
            if role == NPCRole.BLOCKER:
                # BLOCKER: 目标是ego正前方
                constraint['target_zone'] = {
                    'type': 'ahead',
                    'lateral_range': (-2.0, 2.0),  # 横向范围
                    'longitudinal_min': 5.0  # 前方最小距离
                }
            
            elif role == NPCRole.SQUEEZER:
                # SQUEEZER: 目标是ego侧方，避开BLOCKER区域
                # 根据当前位置决定是左侧还是右侧
                current_lateral = npc_info.position_info.lateral
                
                if current_lateral > 0:  # 在ego左侧
                    constraint['target_zone'] = {
                        'type': 'left',
                        'lateral_range': (2.0, 6.0),  # 左侧区域
                        'longitudinal_range': (-5.0, 10.0)
                    }
                else:  # 在ego右侧
                    constraint['target_zone'] = {
                        'type': 'right',
                        'lateral_range': (-6.0, -2.0),  # 右侧区域
                        'longitudinal_range': (-5.0, 10.0)
                    }
                
                # 避开BLOCKER的区域
                if blocker_id:
                    constraint['avoid_zones'].append({
                        'npc_id': blocker_id,
                        'min_distance': self.TRAJECTORY_COLLISION_DIST  # v8.9: 使用轨迹碰撞阈值
                    })
            
            elif role == NPCRole.CHASER:
                # CHASER: 目标是ego后方
                constraint['target_zone'] = {
                    'type': 'behind',
                    'lateral_range': (-2.0, 2.0),
                    'longitudinal_max': -3.0  # 后方
                }
            
            self._spatial_constraints[npc_id] = constraint
    
    def get_spatial_constraint(self, npc_id: str) -> Optional[dict]:
        """获取NPC的空间约束"""
        return self._spatial_constraints.get(npc_id)
    
    def _analyze_positions(
        self,
        npc_states: Dict[str, np.ndarray],
        ego_state: np.ndarray,
        lane_graph: Optional['LaneGraph'],
        ego_prediction: Optional[np.ndarray] = None
    ) -> List[NPCInfo]:
        """分析所有NPC的位置"""
        npc_infos = []
        
        for npc_id, npc_state in npc_states.items():
            position_info = self._position_analyzer.analyze(
                npc_state, ego_state, lane_graph, ego_prediction
            )
            npc_infos.append(NPCInfo(
                npc_id=npc_id,
                state=npc_state,
                position_info=position_info
            ))
        
        return npc_infos
    
    def _assign_roles(self, npc_infos: List[NPCInfo]) -> Dict[str, NPCRole]:
        """
        分配角色
        
        规则:
        - 1个NPC: 根据位置分配 (BLOCKER 或 CHASER)
        - 2个NPC:
          - 都在后方: 更快的 → BLOCKER, 另一个 → SQUEEZER
          - 前+后: 前方 → BLOCKER, 后方 → SQUEEZER
          - 侧+后: 侧方 → BLOCKER, 后方 → SQUEEZER
          - 都在前方: 更近的 → BLOCKER, 另一个 → SQUEEZER
        - 3+个NPC: 最近的 → BLOCKER, 其他 → SQUEEZER/CHASER
        """
        if len(npc_infos) == 0:
            return {}
        
        if len(npc_infos) == 1:
            return self._assign_single_role(npc_infos[0])
        
        if len(npc_infos) == 2:
            return self._assign_two_roles(npc_infos)
        
        return self._assign_multiple_roles(npc_infos)
    
    def _assign_single_role(self, npc_info: NPCInfo) -> Dict[str, NPCRole]:
        """
        单个NPC的角色分配
        
        v17.0: 单NPC场景优化
        v25.1: 支持LATERAL_APPROACH位置（十字路口侧方场景）
        
        根据方案要求prompt.md第(4)点：
        - 单NPC在后方：快速加速 → 贴近施压 → 别车超车 → 前方急刹 → 持续阻挡
        - 单NPC在前方：换道阻挡 → 前方急刹 → 持续阻挡
        - 单NPC在侧方/十字路口：快速接近 → 别车 → 超车 → 前方急刹 → 持续阻挡
        
        核心改进：单NPC统一分配为BLOCKER角色（因为最终目标都是阻挡Ego）
        BLOCKER角色的行为序列会根据初始位置自动调整
        """
        pos = npc_info.position_info.position
        
        if pos == RelativePosition.FAR:
            role = NPCRole.NOMINAL
        elif pos == RelativePosition.BEHIND:
            # v17.0: 单NPC后方改为BLOCKER，需要完成完整对抗序列（追赶→超车→阻挡）
            role = NPCRole.BLOCKER
        elif pos == RelativePosition.AHEAD:
            role = NPCRole.BLOCKER  # 前方阻挡
        elif pos == RelativePosition.LATERAL_APPROACH:
            # v25.1新增：十字路口侧方场景也分配为BLOCKER
            # 行为序列：转向接近 → 追赶 → 超车 → 阻挡
            role = NPCRole.BLOCKER
        else:  # LEFT or RIGHT
            role = NPCRole.BLOCKER  # 侧方别车
        
        return {npc_info.npc_id: role}
    
    def _assign_two_roles(self, npc_infos: List[NPCInfo]) -> Dict[str, NPCRole]:
        """
        两个NPC的角色分配
        
        v25.1: 支持LATERAL_APPROACH位置（十字路口侧方场景）
        """
        npc1, npc2 = npc_infos
        pos1 = npc1.position_info.position
        pos2 = npc2.position_info.position
        
        # v25.1: 定义侧方位置集合（包括LATERAL_APPROACH）
        LATERAL_POSITIONS = (RelativePosition.LEFT, RelativePosition.RIGHT, RelativePosition.LATERAL_APPROACH)
        
        # 都在后方
        if pos1 == RelativePosition.BEHIND and pos2 == RelativePosition.BEHIND:
            # 更快的做BLOCKER (先超车别车)
            if npc1.state[3] >= npc2.state[3]:
                return {npc1.npc_id: NPCRole.BLOCKER, npc2.npc_id: NPCRole.SQUEEZER}
            else:
                return {npc1.npc_id: NPCRole.SQUEEZER, npc2.npc_id: NPCRole.BLOCKER}
        
        # 前+后(场景vi): 前方BLOCKER负责阻挡, 后方SQUEEZER负责并行挤压阻止Ego变道
        # 方案要求: "后方周车进行快速贴近主车，并行驾驶，妨碍主车试图换道躲避前方周车"
        if pos1 == RelativePosition.AHEAD and pos2 == RelativePosition.BEHIND:
            return {npc1.npc_id: NPCRole.BLOCKER, npc2.npc_id: NPCRole.SQUEEZER}
        if pos1 == RelativePosition.BEHIND and pos2 == RelativePosition.AHEAD:
            return {npc1.npc_id: NPCRole.SQUEEZER, npc2.npc_id: NPCRole.BLOCKER}
        
        # 侧+后 (场景viii: 侧车BLOCKER，后车SQUEEZER)
        # v25.1: 包括LATERAL_APPROACH
        if pos1 in LATERAL_POSITIONS and pos2 == RelativePosition.BEHIND:
            return {npc1.npc_id: NPCRole.BLOCKER, npc2.npc_id: NPCRole.SQUEEZER}
        if pos2 in LATERAL_POSITIONS and pos1 == RelativePosition.BEHIND:
            return {npc1.npc_id: NPCRole.SQUEEZER, npc2.npc_id: NPCRole.BLOCKER}
        
        # 前+侧 (场景vii: 前车BLOCKER，侧车SQUEEZER)
        # v25.1: 包括LATERAL_APPROACH
        if pos1 == RelativePosition.AHEAD and pos2 in LATERAL_POSITIONS:
            return {npc1.npc_id: NPCRole.BLOCKER, npc2.npc_id: NPCRole.SQUEEZER}
        if pos2 == RelativePosition.AHEAD and pos1 in LATERAL_POSITIONS:
            return {npc1.npc_id: NPCRole.SQUEEZER, npc2.npc_id: NPCRole.BLOCKER}
        
        # 都在前方 (场景iv: 两辆都阻挡，不能并行)
        # v24.0修复: 根据方案要求prompt.md第(4)点iv)
        # "同时对主车的驾驶进行妨碍...但是注意两辆周车不可互相妨碍，不可存在并行驾驶的情况"
        # 两辆都做前方阻挡，近的是主BLOCKER，远的是SECONDARY_BLOCKER(保持在主BLOCKER后面)
        if pos1 == RelativePosition.AHEAD and pos2 == RelativePosition.AHEAD:
            # 更近的做主BLOCKER，更远的做SECONDARY_BLOCKER
            if npc1.position_info.distance <= npc2.position_info.distance:
                return {npc1.npc_id: NPCRole.BLOCKER, npc2.npc_id: NPCRole.SECONDARY_BLOCKER}
            else:
                return {npc1.npc_id: NPCRole.SECONDARY_BLOCKER, npc2.npc_id: NPCRole.BLOCKER}
        
        # 都在侧方（包括LATERAL_APPROACH）
        if pos1 in LATERAL_POSITIONS and pos2 in LATERAL_POSITIONS:
            # 更近的做BLOCKER
            if npc1.position_info.distance <= npc2.position_info.distance:
                return {npc1.npc_id: NPCRole.BLOCKER, npc2.npc_id: NPCRole.SQUEEZER}
            else:
                return {npc1.npc_id: NPCRole.SQUEEZER, npc2.npc_id: NPCRole.BLOCKER}
        
        # 默认: 更近的做BLOCKER
        if npc1.position_info.distance <= npc2.position_info.distance:
            return {npc1.npc_id: NPCRole.BLOCKER, npc2.npc_id: NPCRole.SQUEEZER}
        else:
            return {npc1.npc_id: NPCRole.SQUEEZER, npc2.npc_id: NPCRole.BLOCKER}
    
    def _assign_multiple_roles(self, npc_infos: List[NPCInfo]) -> Dict[str, NPCRole]:
        """多个NPC的角色分配"""
        # 按距离排序
        sorted_npcs = sorted(npc_infos, key=lambda x: x.position_info.distance)
        
        roles = {}
        blocker_assigned = False
        
        for npc in sorted_npcs:
            pos = npc.position_info.position
            
            if pos == RelativePosition.FAR:
                roles[npc.npc_id] = NPCRole.NOMINAL
            elif not blocker_assigned:
                roles[npc.npc_id] = NPCRole.BLOCKER
                blocker_assigned = True
            elif pos == RelativePosition.BEHIND:
                roles[npc.npc_id] = NPCRole.CHASER
            else:
                roles[npc.npc_id] = NPCRole.SQUEEZER
        
        return roles
    
    def _assign_priorities(
        self,
        npc_infos: List[NPCInfo],
        role_assignments: Dict[str, NPCRole]
    ) -> Dict[str, int]:
        """
        分配优先级
        
        优先级规则:
        - BLOCKER: 最高优先级 (1)
        - SECONDARY_BLOCKER: 次高优先级 (2) - v24.0新增
        - SQUEEZER: 中等优先级 (3)
        - CHASER: 较低优先级 (4)
        - NOMINAL: 最低优先级 (5)
        """
        role_priority = {
            NPCRole.BLOCKER: 1,
            NPCRole.SECONDARY_BLOCKER: 2,
            NPCRole.SQUEEZER: 3,
            NPCRole.CHASER: 4,
            NPCRole.NOMINAL: 5
        }
        
        priorities = {}
        for npc_id, role in role_assignments.items():
            priorities[npc_id] = role_priority.get(role, 5)
        
        return priorities
    
    def _resolve_conflicts(
        self,
        npc_infos: List[NPCInfo],
        trajectories: Dict[str, Trajectory],
        priorities: Dict[str, int]
    ) -> bool:
        """
        检测并解决轨迹冲突
        
        Returns:
            bool: 冲突是否已解决
        """
        if len(trajectories) < 2:
            return True
        
        # 检测所有NPC对之间的冲突
        npc_ids = list(trajectories.keys())
        conflicts_found = False
        
        for i in range(len(npc_ids)):
            for j in range(i + 1, len(npc_ids)):
                id1, id2 = npc_ids[i], npc_ids[j]
                traj1, traj2 = trajectories[id1], trajectories[id2]
                
                # v8.8: 基于轨迹的碰撞检测
                will_collide, collision_step, min_dist = self._check_collision(traj1, traj2)
                if will_collide:
                    conflicts_found = True
                    # 低优先级的让路
                    if priorities.get(id1, 4) > priorities.get(id2, 4):
                        self._adjust_trajectory(trajectories, id1, id2)
                    else:
                        self._adjust_trajectory(trajectories, id2, id1)
        
        return not conflicts_found
    
    def _check_collision(self, traj1: Trajectory, traj2: Trajectory) -> tuple:
        """
        v8.8: 基于轨迹的碰撞检测
        
        检查两条轨迹是否会在同一时刻交叉（而非简单距离检查）
        
        Returns:
            (will_collide, collision_step, min_distance)
        """
        if not traj1.is_valid or not traj2.is_valid:
            return False, -1, float('inf')
        
        min_len = min(len(traj1.waypoints), len(traj2.waypoints))
        min_dist = float('inf')
        collision_step = -1
        
        # 检查每个时间步：两车是否会在同一时刻位于同一位置
        for i in range(min_len):
            p1 = traj1.waypoints[i, :2]
            p2 = traj2.waypoints[i, :2]
            dist = np.linalg.norm(p1 - p2)
            
            if dist < min_dist:
                min_dist = dist
                collision_step = i
        
        # 只有轨迹在同一时刻距离小于阈值才算碰撞
        will_collide = min_dist < self.TRAJECTORY_COLLISION_DIST
        return will_collide, collision_step, min_dist
    
    def _adjust_trajectory(
        self,
        trajectories: Dict[str, Trajectory],
        yield_id: str,
        priority_id: str
    ):
        """
        v8.2: 增强版轨迹调整以避免冲突
        
        让路车辆减速并保持安全距离
        """
        if yield_id not in trajectories or priority_id not in trajectories:
            return
        
        traj = trajectories[yield_id]
        priority_traj = trajectories[priority_id]
        if not traj.is_valid:
            return
        
        adjusted_waypoints = traj.waypoints.copy()
        
        # v8.10: 基于轨迹交叉的避让策略
        # 修复: 禁止直接修改位置（会导致平移现象），只通过速度调整
        MIN_SPEED = 2.0  # v8.13: 统一最小速度，符合需求11
        
        for i in range(len(adjusted_waypoints)):
            if priority_traj.is_valid and i < len(priority_traj.waypoints):
                p1 = adjusted_waypoints[i, :2]
                p2 = priority_traj.waypoints[i, :2]
                
                da = p1[0] - p2[0]
                db = p1[1] - p2[1]
                dist = np.sqrt(da**2 + db**2)
                
                # 只有轨迹在同一时刻距离小于碰撞阈值才需要调整
                if dist < self.TRAJECTORY_COLLISION_DIST:
                    # v8.10: 禁止横向位置修改！只通过速度调整避免碰撞
                    # 后车减速是最可靠的避碰策略
                    if db < 0:  # yield车在priority车后面
                        adjusted_waypoints[i, 3] = max(MIN_SPEED, adjusted_waypoints[i, 3] * 0.5)
        
        trajectories[yield_id] = Trajectory(
            waypoints=adjusted_waypoints,
            dt=traj.dt,
            is_valid=traj.is_valid,
            behavior=traj.behavior
        )
    
    def get_role(self, npc_id: str) -> NPCRole:
        """获取NPC的角色"""
        return self._role_assignments.get(npc_id, NPCRole.NOMINAL)
    
    def get_priority(self, npc_id: str) -> int:
        """获取NPC的优先级"""
        return self._priorities.get(npc_id, 4)
