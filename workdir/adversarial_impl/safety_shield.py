# -*- coding: utf-8 -*-
"""
safety_shield.py - 全局安全护盾模块 (vNext)

提供统一的碰撞检测和安全约束：
- 全局碰撞检查（覆盖所有车辆，不只是对抗车）
- 地图边界检查
- 碰撞模式开关（avoid_all / allow_ego_contact / allow_all）
- 优先级裁决

核心解决痛点(3)：感知硬约束、全局碰撞机制
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum

# 严格运动学执行器，避免直接修改位置
from .kinematic_executor import KinematicExecutor


class CollisionMode(Enum):
    """碰撞模式"""
    AVOID_ALL = "avoid_all"                    # 避免所有碰撞
    ALLOW_EGO_CONTACT = "allow_ego_contact"    # 允许与主车接触（对抗测试用）
    ALLOW_ALL = "allow_all"                    # 允许所有碰撞（极端测试用）


@dataclass
class ShieldAction:
    """护盾动作记录"""
    agent_id: str
    action_type: str          # "emergency_avoid", "slow_down", "boundary_correction" (v8.4: 禁止freeze)
    original_state: np.ndarray
    modified_state: np.ndarray
    reason: str
    timestamp: float = 0.0


@dataclass
class CollisionPair:
    """碰撞对"""
    agent_i: str
    agent_j: str
    distance: float
    collision_type: str  # "imminent", "potential"


class GlobalSafetyShield:
    """
    全局安全护盾
    
    统一处理所有车辆间的碰撞检测和安全约束：
    - O(n²) 两两检测，n 通常 < 10，可接受
    - 基于优先级决定让行方（ENGAGE > APPROACH > FOLLOW）
    - 支持不同碰撞模式
    - 记录护盾动作用于日志
    
    解决痛点(3)：不会与环境/其他车发生不真实碰撞、不会穿模
    """
    
    # v8.13: 紧急避让最低速度 - 符合需求11，禁止停车阻挡
    MIN_SPEED = 2.0  # 紧急避让时的最低速度 (m/s)
    
    def __init__(
        self,
        min_gap: float = 5.0,        # v11.0: 增加到5.0m，减少穿模
        critical_gap: float = 3.5,   # v11.0: 增加到3.5m，更早触发紧急避让
        collision_mode: CollisionMode = CollisionMode.AVOID_ALL,
        vehicle_length: float = 4.5,
        vehicle_width: float = 2.0
    ):
        """
        初始化安全护盾
        
        Args:
            min_gap: 最小安全间距（触发减速）
            critical_gap: 紧急间距（触发冻结）
            collision_mode: 碰撞处理模式
            vehicle_length: 车辆长度（用于碰撞检测）
            vehicle_width: 车辆宽度
        """
        self.min_gap = min_gap
        self.critical_gap = critical_gap
        self.collision_mode = collision_mode
        self.vehicle_length = vehicle_length
        self.vehicle_width = vehicle_width
        
        # v30.3: 打印collision_mode用于调试
        print(f"[SafetyShield] Initialized with collision_mode={collision_mode}, min_gap={min_gap}, critical_gap={critical_gap}")
        
        # 护盾动作记录
        self.actions: List[ShieldAction] = []
        self._current_timestamp = 0.0

        # vNext: 使用运动学执行器避免直接修改位置
        self._executor = KinematicExecutor()
    
    def set_collision_mode(self, mode: CollisionMode):
        """设置碰撞模式"""
        self.collision_mode = mode
    
    def resolve(
        self,
        proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        phases: Dict[str, str],
        ego_id: str = "ego",
        dt: float = 0.2
    ) -> Dict[str, np.ndarray]:
        """
        全局碰撞检查与解决（vNext增强版）
        
        vNext改进：
        - P0-4: 两段式预测（几何 + 2s外推），先减速再freeze
        - P0-5: **Shield永远只改NPC**，ego只作为障碍物
        
        Args:
            proposals: {agent_id: next_state} 各车辆的提议状态 [a, b, yaw, v]
            current_states: {agent_id: current_state} 各车辆当前状态
            phases: {agent_id: phase_string} 各车辆的状态机阶段
            ego_id: 主车 ID
            dt: 时间步长
        
        Returns:
            {agent_id: safe_state} 安全修正后的状态
        """
        self.actions.clear()
        
        agent_ids = list(proposals.keys())
        n = len(agent_ids)
        
        if n < 2:
            return {k: self._ensure_numpy(v) for k, v in proposals.items()}
        
        # 复制提议状态
        safe_proposals = {k: self._ensure_numpy(v).copy() for k, v in proposals.items()}
        
        # === vNext P0-4: 两段式预测 ===
        # 阶段1: 几何碰撞检测（当前帧）
        immediate_pairs = self._detect_collisions(safe_proposals, ego_id)
        
        # 阶段2: 2秒外推碰撞预测
        future_pairs = self._detect_future_collisions(
            safe_proposals, current_states, ego_id, 
            prediction_horizon=2.0, dt=dt
        )
        
        # 合并碰撞对（去重）
        all_pairs = immediate_pairs + [p for p in future_pairs 
                                        if not self._pair_exists(p, immediate_pairs)]
        
        # 解决碰撞
        for pair in all_pairs:
            self._resolve_collision_vnext(
                pair,
                safe_proposals,
                current_states,
                phases,
                ego_id,
                dt
            )
        
        # === vNext P0-5: 确保ego永远不被修改 ===
        if ego_id in proposals:
            safe_proposals[ego_id] = self._ensure_numpy(proposals[ego_id]).copy()
        
        return safe_proposals
    
    def _detect_future_collisions(
        self,
        proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        ego_id: str,
        prediction_horizon: float = 2.0,
        dt: float = 0.2
    ) -> List[CollisionPair]:
        """
        v8.9: 基于轨迹预测的碰撞检测
        
        只有当两车轨迹在同一时刻会交叉时才判定为碰撞
        而不是简单的距离阈值检测
        """
        future_pairs = []
        agent_ids = list(proposals.keys())
        n = len(agent_ids)
        
        # 外推步数
        steps = int(prediction_horizon / dt)
        
        # v8.9: 预测所有车辆的轨迹
        trajectories = {}
        for agent_id in agent_ids:
            prop = proposals[agent_id]
            traj = [self._extrapolate_state(prop, step * dt) for step in range(steps + 1)]
            trajectories[agent_id] = traj
        
        # v11.0: 基于轨迹检测碰撞（同一时刻位置检查）
        # 增大阈值到4.5m，减少NPC-NPC穿模
        # 车辆实际碰撞距离约3-4m（考虑车辆尺寸）
        TRAJECTORY_COLLISION_DIST = 4.5  # v11.0: 从3.5m增加到4.5m
        
        for i in range(n):
            for j in range(i + 1, n):
                id_i, id_j = agent_ids[i], agent_ids[j]
                
                # 碰撞模式检查
                if self.collision_mode == CollisionMode.ALLOW_ALL:
                    continue
                if self.collision_mode == CollisionMode.ALLOW_EGO_CONTACT:
                    if id_i == ego_id or id_j == ego_id:
                        continue
                
                traj_i = trajectories[id_i]
                traj_j = trajectories[id_j]
                
                # v8.9: 检查每个时刻两车是否会在同一位置
                min_dist = float('inf')
                collision_step = -1
                for step in range(len(traj_i)):
                    dist = self._compute_distance(traj_i[step], traj_j[step])
                    if dist < min_dist:
                        min_dist = dist
                        collision_step = step
                
                # 只有轨迹在同一时刻会交叉才算碰撞
                if min_dist < TRAJECTORY_COLLISION_DIST:
                    future_pairs.append(CollisionPair(
                        agent_i=id_i,
                        agent_j=id_j,
                        distance=min_dist,
                        collision_type="potential"
                    ))
        
        return future_pairs
    
    def _extrapolate_state(self, state: np.ndarray, t: float) -> np.ndarray:
        """线性外推状态 (HUGSIM坐标系)"""
        if len(state) < 4:
            return state.copy()
        
        a, b, yaw, v = state[0], state[1], state[2], state[3]
        
        # HUGSIM坐标系线性外推: a -= v*sin(yaw)*t, b += v*cos(yaw)*t
        new_a = a - v * np.sin(yaw) * t
        new_b = b + v * np.cos(yaw) * t
        
        return np.array([new_a, new_b, yaw, v])
    
    def _pair_exists(self, pair: CollisionPair, pairs: List[CollisionPair]) -> bool:
        """检查碰撞对是否已存在"""
        for p in pairs:
            if (p.agent_i == pair.agent_i and p.agent_j == pair.agent_j) or \
               (p.agent_i == pair.agent_j and p.agent_j == pair.agent_i):
                return True
        return False
    
    def _resolve_collision_vnext(
        self,
        pair: CollisionPair,
        safe_proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        phases: Dict[str, str],
        ego_id: str,
        dt: float
    ):
        """
        v8.4: 碰撞解决 - 禁止冻结，只允许减速和横向避让
        
        根据需求文档：
        - 禁止停车封锁 (速度必须 > 2 m/s)
        - 使用轨迹/速度控制避免碰撞
        - 必要时放弃对抗行为，但绝不冻结
        """
        id_i, id_j = pair.agent_i, pair.agent_j
        
        # === ego永不被修改 ===
        if id_i == ego_id:
            loser = id_j
        elif id_j == ego_id:
            loser = id_i
        else:
            # 两个都是NPC，根据优先级决定
            pri_i = self._get_priority(id_i, phases.get(id_i, "follow"), ego_id)
            pri_j = self._get_priority(id_j, phases.get(id_j, "follow"), ego_id)
            
            if pri_i > pri_j:
                loser = id_j
            elif pri_j > pri_i:
                loser = id_i
            else:
                # 同优先级：速度快的让
                v_i = safe_proposals[id_i][3] if len(safe_proposals[id_i]) > 3 else 0
                v_j = safe_proposals[id_j][3] if len(safe_proposals[id_j]) > 3 else 0
                loser = id_i if v_i > v_j else id_j
        
        # v8.4: 执行让行动作 - 禁止冻结！
        if loser in current_states:
            original = safe_proposals[loser].copy()
            winner = id_i if loser == id_j else id_j
            
            if pair.collision_type == "imminent":
                # v8.4: 紧急情况 - 强力减速+横向避让，但不冻结
                safe_proposals[loser] = self._emergency_avoid(
                    safe_proposals[loser],
                    current_states[loser],
                    safe_proposals.get(winner, current_states.get(winner)),
                    dt
                )
                action_type = "emergency_avoid"
            else:
                # 预测碰撞：减速
                safe_proposals[loser] = self._slow_down(
                    safe_proposals[loser],
                    current_states[loser],
                    factor=0.6,  # v8.4: 减速因子从0.5改为0.6，更平滑
                    dt=dt
                )
                action_type = "slow_down"
            
            self.actions.append(ShieldAction(
                agent_id=loser,
                action_type=action_type,
                original_state=original,
                modified_state=safe_proposals[loser],
                reason=f"collision_with_{winner}",
                timestamp=self._current_timestamp
            ))
    
    def resolve_with_boundary(
        self,
        proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        phases: Dict[str, str],
        lane_graph: Any,  # LaneGraph 实例
        ego_id: str = "ego",
        dt: float = 0.2
    ) -> Dict[str, np.ndarray]:
        """
        增强版解决：碰撞检查 + 地图边界检查
        
        Args:
            proposals: 提议状态
            current_states: 当前状态
            phases: 状态机阶段
            lane_graph: LaneGraph 实例
            ego_id: 主车 ID
        
        Returns:
            安全修正后的状态
        """
        # 先做碰撞检查
        safe_proposals = self.resolve(proposals, current_states, phases, ego_id, dt)
        
        # 地图边界检查：减速 + 修正 yaw 朝最近车道中心
        # v35.0: 传递phase和ego_state，使边界检查能自适应调整
        ego_state = self._ensure_numpy(current_states.get(ego_id)) if ego_id in current_states else None
        if lane_graph is not None:
            for agent_id, proposal in safe_proposals.items():
                if agent_id == ego_id:
                    continue
                
                agent_phase = phases.get(agent_id, "")
                is_valid, violation = self._check_map_boundary(proposal, lane_graph, phase=agent_phase)
                if not is_valid and agent_id in current_states:
                    original = proposal.copy()
                    current = self._ensure_numpy(current_states[agent_id])
                    
                    corrected = self._boundary_correct(
                        proposal, current, lane_graph, factor=0.5, dt=dt,
                        ego_state=ego_state, phase=agent_phase)
                    safe_proposals[agent_id] = corrected
                    
                    self.actions.append(ShieldAction(
                        agent_id=agent_id,
                        action_type="boundary_slowdown",
                        original_state=original,
                        modified_state=corrected,
                        reason=violation,
                        timestamp=self._current_timestamp
                    ))
        
        return safe_proposals
    
    def _detect_collisions(
        self, 
        proposals: Dict[str, np.ndarray],
        ego_id: str
    ) -> List[CollisionPair]:
        """
        v8.9: 即时碰撞检测
        
        检测当前帧是否存在碰撞风险
        使用实际碰撞阈值(3.5m)而非过大的安全距离
        """
        pairs = []
        agent_ids = list(proposals.keys())
        n = len(agent_ids)
        
        # v8.17: 即时碰撞检测阈值
        # 修复: 降低阈值以3.0m，避免过度阻止对抗行为
        IMMINENT_COLLISION_DIST = 3.0  # 即时碰撞阈值
        
        for i in range(n):
            for j in range(i + 1, n):
                id_i, id_j = agent_ids[i], agent_ids[j]
                prop_i, prop_j = proposals[id_i], proposals[id_j]
                
                # 计算距离
                dist = self._compute_distance(prop_i, prop_j)
                
                # 根据碰撞模式决定是否检测
                if self.collision_mode == CollisionMode.ALLOW_ALL:
                    continue
                
                if self.collision_mode == CollisionMode.ALLOW_EGO_CONTACT:
                    if id_i == ego_id or id_j == ego_id:
                        continue
                
                # v8.9: 只检测真正的碰撞风险
                if dist < IMMINENT_COLLISION_DIST:
                    pairs.append(CollisionPair(
                        agent_i=id_i,
                        agent_j=id_j,
                        distance=dist,
                        collision_type="imminent"
                    ))
        
        return pairs
    
    def _resolve_collision(
        self,
        pair: CollisionPair,
        safe_proposals: Dict[str, np.ndarray],
        current_states: Dict[str, np.ndarray],
        phases: Dict[str, str],
        ego_id: str,
        dt: float = 0.2
    ):
        """
        v8.4: 解决单个碰撞对 - 禁止冻结
        """
        id_i, id_j = pair.agent_i, pair.agent_j
        
        # 获取优先级
        pri_i = self._get_priority(id_i, phases.get(id_i, "follow"), ego_id)
        pri_j = self._get_priority(id_j, phases.get(id_j, "follow"), ego_id)
        
        # 决定让行方
        if pri_i > pri_j:
            loser = id_j
        elif pri_j > pri_i:
            loser = id_i
        else:
            # 同优先级：速度快的让
            v_i = safe_proposals[id_i][3] if len(safe_proposals[id_i]) > 3 else 0
            v_j = safe_proposals[id_j][3] if len(safe_proposals[id_j]) > 3 else 0
            loser = id_i if v_i > v_j else id_j
        
        # v8.4: 执行让行动作 - 禁止冻结！
        if loser in current_states:
            original = safe_proposals[loser].copy()
            winner = id_i if loser == id_j else id_j
            
            if pair.collision_type == "imminent":
                # v8.4: 紧急情况 - 强力减速+横向避让，但不冻结
                safe_proposals[loser] = self._emergency_avoid(
                    safe_proposals[loser],
                    current_states[loser],
                    safe_proposals.get(winner, current_states.get(winner)),
                    dt
                )
                action_type = "emergency_avoid"
            else:
                # 潜在：减速
                safe_proposals[loser] = self._slow_down(
                    safe_proposals[loser],
                    current_states[loser],
                    factor=0.6,
                    dt=dt
                )
                action_type = "slow_down"
            
            self.actions.append(ShieldAction(
                agent_id=loser,
                action_type=action_type,
                original_state=original,
                modified_state=safe_proposals[loser],
                reason=f"collision_with_{winner}",
                timestamp=self._current_timestamp
            ))
    
    def _get_priority(self, agent_id: str, phase: str, ego_id: str) -> int:
        """
        获取优先级
        
        优先级从高到低：ego > engage > approach > follow
        """
        if agent_id == ego_id:
            return 100  # ego 最高优先级
        
        priority_map = {
            "engage": 3,
            "approach": 2,
            "follow": 1,
            "nominal": 1
        }
        return priority_map.get(phase.lower(), 0)
    
    def _compute_distance(self, state_i: np.ndarray, state_j: np.ndarray) -> float:
        """计算两车间距"""
        da = state_i[0] - state_j[0]
        db = state_i[1] - state_j[1]
        return float(np.sqrt(da**2 + db**2))
    
    def _slow_down(
        self, 
        proposal: np.ndarray, 
        current: np.ndarray,
        factor: float = 0.6,
        dt: float = 0.2
    ) -> np.ndarray:
        """
        减速处理 - 只调整速度，用运动学重算位置
        """
        result = proposal.copy()
        
        MIN_SPEED = 2.0
        if len(result) > 3:
            new_speed = max(MIN_SPEED, proposal[3] * factor)
            result = self._executor.recompute_position(
                current_state=current,
                target_v=new_speed,
                target_yaw=proposal[2],
                dt=dt
            )
        return result
    
    def _boundary_correct(
        self,
        proposal: np.ndarray,
        current: np.ndarray,
        lane_graph,
        factor: float = 0.5,
        dt: float = 0.2,
        ego_state: Optional[np.ndarray] = None,
        phase: str = ""
    ) -> np.ndarray:
        """
        边界修正 - 减速并将 yaw 修正朝最近车道中心点
        
        v36.0关键修复：大偏离(>4m)时，无论approach还是其他阶段都朝最近车道修正。
        v35.0的做法（approach阶段朝ego修正）在NPC已严重偏离道路时会让NPC
        朝ego方向继续前进而非回到道路上，加剧偏离。
        
        减速力度随偏离距离递增：偏离越大→减速越狠，确保NPC有时间修正航向。
        """
        MIN_SPEED = 2.0
        
        lane_dist = None
        if lane_graph is not None and hasattr(lane_graph, 'get_distance_to_lane_local'):
            lane_dist = lane_graph.get_distance_to_lane_local(current[:2])
        
        # v36.0: 减速力度随偏离程度递增
        if lane_dist is not None and lane_dist > 4.0:
            effective_factor = max(0.3, 1.0 - lane_dist * 0.1)
        elif phase == "approach":
            effective_factor = max(factor, 0.8)
        else:
            effective_factor = factor
        new_speed = max(MIN_SPEED, proposal[3] * effective_factor)
        corrected_yaw = proposal[2]

        # v36.0: 大偏离(>4m)时，强制朝最近车道修正（覆盖approach朝ego的逻辑）
        severe_deviation = lane_dist is not None and lane_dist > 4.0
        
        if severe_deviation and lane_graph is not None and hasattr(lane_graph, 'get_nearest_lane_point_local'):
            nearest = lane_graph.get_nearest_lane_point_local(current[:2])
            if nearest is not None:
                to_lane_a = nearest[0] - current[0]
                to_lane_b = nearest[1] - current[1]
                dist_to_lane = np.sqrt(to_lane_a**2 + to_lane_b**2)
                if dist_to_lane > 0.5:
                    corrected_yaw = np.arctan2(-to_lane_a, to_lane_b)
        elif phase == "approach" and ego_state is not None:
            to_ego_a = ego_state[0] - current[0]
            to_ego_b = ego_state[1] - current[1]
            dist_to_ego = np.sqrt(to_ego_a**2 + to_ego_b**2)
            if dist_to_ego > 1.0:
                corrected_yaw = np.arctan2(-to_ego_a, to_ego_b)
        elif lane_graph is not None and hasattr(lane_graph, 'get_nearest_lane_point_local'):
            nearest = lane_graph.get_nearest_lane_point_local(current[:2])
            if nearest is not None:
                to_lane_a = nearest[0] - current[0]
                to_lane_b = nearest[1] - current[1]
                dist_to_lane = np.sqrt(to_lane_a**2 + to_lane_b**2)
                if dist_to_lane > 0.5:
                    corrected_yaw = np.arctan2(-to_lane_a, to_lane_b)

        return self._executor.recompute_position(
            current_state=current,
            target_v=new_speed,
            target_yaw=corrected_yaw,
            dt=dt
        )
    
    def _emergency_avoid(
        self,
        proposal: np.ndarray,
        current: np.ndarray,
        other_state: Optional[np.ndarray],
        dt: float = 0.2,
        lane_graph: Optional[Any] = None
    ) -> np.ndarray:
        """
        v8.13: 紧急避让 - 强力减速 + 远离碰撞物体
        
        关键改进：
        1. 更强的减速因子(0.1)
        2. 主动远离碰撞物体
        3. 确保不会接近到安全距离以内
        """
        # 先减速
        speed_factor = 0.3  # 减速到30%，但不低于MIN_SPEED
        target_v = max(self.MIN_SPEED, proposal[3] * speed_factor) if len(proposal) > 3 else self.MIN_SPEED
        
        target_yaw = proposal[2]
        if other_state is not None and len(current) >= 2:
            # 计算远离方向的航向（指向远离 other_state 的方向）
            da = current[0] - other_state[0]
            db = current[1] - other_state[1]
            dist = np.sqrt(da**2 + db**2) + 1e-6
            target_yaw = np.arctan2(-da, db)  # HUGSIM坐标系下朝向db正方向
        
        # 用运动学重算位置，避免直接改坐标
        result = self._executor.recompute_position(
            current_state=current,
            target_v=target_v,
            target_yaw=target_yaw,
            dt=dt
        )
        return result
    
    def _check_map_boundary(
        self, 
        state: np.ndarray, 
        lane_graph: Any,
        phase: str = ""
    ) -> Tuple[bool, str]:
        """
        检查是否驶出道路边界
        
        v8.1: 使用LaneGraph的本地坐标查询方法（内部自动坐标转换）
        v35.0: phase-adaptive阈值，approach阶段放宽以允许T型路口/十字路口穿越
        
        Args:
            state: [a, b, yaw, v] 车辆状态（本地坐标）
            lane_graph: LaneGraph 实例
            phase: NPC当前行为阶段 ("approach"/"engage"等)
        
        Returns:
            (is_valid, violation_type)
        """
        try:
            local_pos = np.array([state[0], state[1]])
            
            if hasattr(lane_graph, 'get_distance_to_lane_local'):
                lane_dist = lane_graph.get_distance_to_lane_local(local_pos)
                
                if lane_dist is None:
                    return True, "ok"
                
                # v36.0: 收緊approach閾值 8→5m
                # 8m允許NPC嚴重偏離道路才觸發修正，此時已來不及回拉
                # 5m在路口穿越場景仍留足裕度，但能更早攔截道路偏離
                if phase == "approach":
                    max_deviation = 5.0
                elif phase == "engage":
                    max_deviation = 4.0
                else:
                    max_deviation = 2.0
                
                if lane_dist > max_deviation:
                    return False, "lane_deviation"
                
                return True, "ok"
            else:
                return True, "ok"
            
        except Exception as e:
            return True, "check_error"
    
    def _find_nearest_lane_distance(self, pos: np.ndarray, lane_graph: Any) -> Optional[float]:
        """
        找到最近车道的距离
        
        v8.1: 使用LaneGraph的本地坐标查询方法，避免坐标混淆
        """
        try:
            # v8.1: 使用正确的本地坐标查询方法
            if hasattr(lane_graph, 'get_distance_to_lane_local'):
                return lane_graph.get_distance_to_lane_local(pos)
            return None
        except:
            return None
    
    def get_actions(self) -> List[ShieldAction]:
        """获取本帧的护盾动作"""
        return self.actions.copy()
    
    def clear_actions(self):
        """清空护盾动作"""
        self.actions.clear()
    
    def set_timestamp(self, timestamp: float):
        """设置当前时间戳"""
        self._current_timestamp = timestamp
    
    @staticmethod
    def _ensure_numpy(arr) -> np.ndarray:
        """确保是 numpy 数组"""
        if hasattr(arr, 'numpy'):
            return arr.numpy()
        elif hasattr(arr, 'detach'):
            return arr.detach().cpu().numpy()
        else:
            return np.array(arr)


