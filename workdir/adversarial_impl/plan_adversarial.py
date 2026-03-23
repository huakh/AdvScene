# -*- coding: utf-8 -*-
"""
plan_adversarial.py - 优化后的控制器调度模块 (vNext)

基于: sim/utils/plan.py
核心改进:
    1. 集成 OptimizedAdversarialController (基于 SplinePlanner)
    2. 使用 GlobalSafetyShield + GlobalHardConstraintGuard 进行安全保护
    3. 所有碰撞避免通过运动学重算实现，禁止直接修改位置坐标
    4. 支持静态障碍物检测 (从 HUGSimEnv 获取 Gaussian 语义点云)

设计原则:
    - 严格运动学约束: 位置更新必须通过 HUGSIM 运动学公式
    - 硬边界约束: 道路边界、静态障碍是不可违反的硬约束
    - 分层安全: 规划层软约束 + 执行层硬约束

注意: 此文件是 sim/utils/plan.py 的副本并进行了修改，
      原文件保持不变！
"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation as SCR
from collections import namedtuple
from sim.utils.agent_controller import constant_headaway
from sim.utils import agent_controller
from collections import defaultdict
from trajdata import AgentType, UnifiedDataset
from trajdata.maps import MapAPI
from trajdata.simulation import SimulationScene
from sim.utils.sim_utils import rt2pose, pose2rt
from sim.utils.agent_controller import IDM, AttackPlanner, ConstantPlanner, UnicyclePlanner
import os
import json

# ===== v7.0: 导入新的模块化架构 =====
from workdir.adversarial_impl.safety_shield import GlobalSafetyShield, CollisionMode
from workdir.adversarial_impl.lane_graph import LaneGraph
# vNext: AdversarialController 现在是 OptimizedAdversarialController 的别名
from workdir.adversarial_impl import AdversarialController
from workdir.adversarial_impl.multi_agent_coordinator import MultiAgentCoordinator, NPCRole
from workdir.adversarial_impl.road_boundary_estimator import RoadBoundaryEstimator

# ===== v8.0: 导入优化后的控制器 (基于 SplinePlanner) =====
from workdir.adversarial_impl.optimized_adversarial_controller import OptimizedAdversarialController
from workdir.adversarial_impl.hard_constraint_guard import GlobalHardConstraintGuard


Model = namedtuple('Models', ['model_path', 'controller', 'controller_args'])

# Audit: 分量级阈值，用于 L3/L4 状态空间 override 比较
_EPS_POS = 0.01    # 位置 (m)
_EPS_YAW = 0.001   # 航向 (rad)
_EPS_V   = 0.01    # 速度 (m/s)

def _to_np4(t):
    """将 [a,b,yaw,v] tensor/array 转为 numpy float64 长度4"""
    if hasattr(t, 'detach'):
        t = t.detach().cpu()
    a = np.asarray(t, dtype=np.float64).ravel()
    return a[:4]

def _state_differs(s1, s2):
    """判断两个 [a,b,yaw,v] 提案是否超出分量级阈值"""
    a = _to_np4(s1)
    b = _to_np4(s2)
    return (abs(a[0] - b[0]) > _EPS_POS or
            abs(a[1] - b[1]) > _EPS_POS or
            abs(a[2] - b[2]) > _EPS_YAW or
            abs(a[3] - b[3]) > _EPS_V)


def constant_headaway_npc(states, num_steps=10, dt=0.2):
    """
    v26.0新增：使用NPC运动学的恒速直行预测
    
    与 constant_headaway 的关键区别：
    - constant_headaway 使用 Ego运动学: x += v*sin(yaw)*dt, y += v*cos(yaw)*dt
    - 本函数使用 NPC运动学: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
    
    HUGSIM运动学约定（参考 openspec-apply.md）：
    - Ego: a += v*sin(yaw)*dt, b += v*cos(yaw)*dt, 前进方向 (+sin, +cos)
    - NPC: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt, 前进方向 (-sin, +cos)
    
    禁止规则：❌ 使用 constant_headaway 生成NPC轨迹
    
    Args:
        states: [N, 4] tensor, 每行是 [a, b, yaw, v]
        num_steps: 预测步数
        dt: 时间步长
    
    Returns:
        trajs: [N, num_steps, 4] tensor, 每帧是 [a, b, yaw, v]
    """
    a = states[:, 0]
    b = states[:, 1]
    yaw = states[:, 2]
    speed = states[:, 3]
    
    # 生成时间步
    t_steps = torch.arange(num_steps, device=states.device, dtype=states.dtype) * dt
    
    # v26.0关键：NPC运动学是 a -= v*sin(yaw)*dt，所以 da 是负的
    # dx = -v*sin(yaw)*t （a轴方向变化）
    # dy = +v*cos(yaw)*t （b轴方向变化）
    da = torch.outer(-speed * torch.sin(yaw), t_steps)  # 注意负号！
    db = torch.outer(speed * torch.cos(yaw), t_steps)
    
    a_traj = a.unsqueeze(1) + da
    b_traj = b.unsqueeze(1) + db
    
    # yaw 和 speed 保持不变
    yaw_traj = yaw.unsqueeze(1).repeat(1, num_steps)
    speed_traj = speed.unsqueeze(1).repeat(1, num_steps)
    
    trajs = torch.stack((a_traj, b_traj, yaw_traj, speed_traj), dim=-1)
    
    return trajs


class planner:
    """
    vNext: 支持全局碰撞检查 + LaneGraph + SafetyShield 的planner
    """
    
    def __init__(self, plan_list, scene_path=None, dt=0.2, unified_map=None, ground=None):
        self.unified_map = unified_map
        self.ground = ground
        self.PREDICT_STEPS = 20
        self.NUM_NEIGHBORS = 3
        
        self.rectify_angle = 0
        if self.unified_map is not None:
            self.rectify_angle = self.unified_map.rectify_angle
        
        # plan_list: a, b, height, yaw, v, model_path, controller, controller_args: dict
        self.stats, self.route, self.controller, self.ckpts, self.wlhs = {}, {}, {}, {}, {}
        self.dt = dt
        self.ATTACK_FREQ = 3
        
        # v6.0: 追踪对抗控制器
        self.adversarial_agents = []
        
        # v8.12: 追踪上次处理的时间戳，防止重复调用导致状态跳变
        self._last_processed_timestamp = -1.0
        
        # === vNext: 多车协调器 ===
        self._multi_agent_coordinator = MultiAgentCoordinator()
        
        # === vNext: 初始化全局 Safety Shield ===
        self._safety_shield = None
        self._lane_graph = None
        # vNext: 全局硬约束保护（避免后处理直接改位置）
        from workdir.adversarial_impl.hard_constraint_guard import GuardConfig
        self._hard_guard = GlobalHardConstraintGuard(config=GuardConfig.from_dynamic_config())
        # 对抗场景默认允许与Ego接触，避免全局护盾把追击NPC持续减速成“让行”。
        collision_mode_str = "allow_ego_contact"
        # v33.1: 渲染高度平滑缓存，抑制地面估计噪声导致的“上下抖动”
        self._last_render_heights = {}
        
        for iid, args in enumerate(plan_list):
            if args[6] == "UnicyclePlanner":
                self.ckpts[f'agent_{iid}'] = os.path.join(args[5], 'gs.pth')
                with open(os.path.join(args[5], 'wlh.json')) as f:
                    self.wlhs[f'agent_{iid}'] = json.load(f)
                uc_configs = args[7]
                self.controller[f"agent_{iid}"] = UnicyclePlanner(os.path.join(scene_path, f"unicycle_{uc_configs['uc_id']}.pth"), speed=uc_configs['speed'])
                a, b, v, pitchroll, yaw, h = self.controller[f"agent_{iid}"].uc_model.forward(0.0)
                self.stats[f'agent_{iid}'] = torch.tensor([a, b, args[2], yaw, v])
                self.route[f'agent_{iid}'] = None
            else:
                model = Model(*args[5:])
                self.stats[f'agent_{iid}'] = torch.tensor(args[:5])  # a, b, height, yaw, v
                # v8.12: 移除对yaw的rectify_angle修正
                # rectify_angle是用于渲染坐标转换的，不应该修改NPC的内部状态
                # 否则当rectify_angle=π时，NPC会面向相反方向导致运动学异常
                # self.stats[f'agent_{iid}'][3] += self.rectify_angle  # REMOVED
                self.route[f'agent_{iid}'] = None
                self.ckpts[f'agent_{iid}'] = os.path.join(model.model_path, 'gs.pth')
                with open(os.path.join(model.model_path, 'wlh.json')) as f:
                    self.wlhs[f'agent_{iid}'] = json.load(f)
                
                # ===== v8.0: 支持优化后的 OptimizedAdversarialController =====
                if model.controller == "OptimizedAdversarialController":
                    # v8.0: 使用优化后的控制器 (基于 SplinePlanner)
                    self.controller[f'agent_{iid}'] = OptimizedAdversarialController(**model.controller_args)
                    self.adversarial_agents.append(f'agent_{iid}')
                    # v30.3修复: 使用hasattr检查而非isinstance，因为omegaconf.DictConfig不是dict子类
                    if hasattr(model.controller_args, 'get'):
                        collision_mode_str = model.controller_args.get('collision_mode', 'allow_ego_contact')
                    # v16.0: 减少打印
                
                # ===== vNext: AdversarialController 自动映射到 OptimizedAdversarialController =====
                elif model.controller == "AdversarialController":
                    # vNext: GUI 中选择 AdversarialController 时，自动使用优化后的控制器
                    # 优化后的控制器基于 SplinePlanner，解决了直接修改位置导致的闪现问题
                    self.controller[f'agent_{iid}'] = OptimizedAdversarialController(**model.controller_args)
                    self.adversarial_agents.append(f'agent_{iid}')
                    # v30.3修复: 使用hasattr检查而非isinstance，因为omegaconf.DictConfig不是dict子类
                    if hasattr(model.controller_args, 'get'):
                        collision_mode_str = model.controller_args.get('collision_mode', 'allow_ego_contact')
                    # v16.0: 减少打印
                elif model.controller in ("AdversarialCoach",):
                    # 旧版兼容：AdversarialCoach 已弃用，自动转换为 OptimizedAdversarialController
                    # AdversarialCoach deprecated
                    self.controller[f'agent_{iid}'] = OptimizedAdversarialController(**model.controller_args)
                    self.adversarial_agents.append(f'agent_{iid}')
                else:
                    # 别名映射：兼容 GUI 等工具生成的名称
                    _controller_alias = {"IDMPlanner": "IDM"}
                    ctrl_name = _controller_alias.get(model.controller, model.controller)
                    self.controller[f'agent_{iid}'] = getattr(agent_controller, ctrl_name)(**model.controller_args)
                
                if model.controller == "AttackPlanner":
                    self.ATTACK_FREQ = model.controller_args["ATTACK_FREQ"]
        
        # === v2.0: 初始化 SafetyShield ===
        if True:  # v2.0模块已直接导入
            collision_mode_map = {
                'avoid_all': CollisionMode.AVOID_ALL,
                'allow_ego_contact': CollisionMode.ALLOW_EGO_CONTACT,
                'allow_all': CollisionMode.ALLOW_ALL
            }
            self._safety_shield = GlobalSafetyShield(
                min_gap=4.5,
                critical_gap=2.0,
                collision_mode=collision_mode_map.get(collision_mode_str, CollisionMode.ALLOW_EGO_CONTACT)
            )
            # v16.0: 减少打印
        
        # === vNext: 初始化 LaneGraph（懒加载）===
        self._init_lane_graph()

    def _init_lane_graph(self):
        """v2.0: 初始化LaneGraph并注入到AdversarialController"""
        # 初始化道路边界估计器 (无HD地图时使用)
        self._boundary_estimator = RoadBoundaryEstimator()
        
        if self.unified_map is None:
            pass  # v16.0: will use RoadBoundaryEstimator
            self._init_boundary_estimator_from_agents()
            return
        
        try:
            self._lane_graph = LaneGraph(self.unified_map)
            # v16.0: 减少打印
            
            # 注入到所有AdversarialCoach和AdversarialController
            for agent_id in self.adversarial_agents:
                controller = self.controller.get(agent_id)
                if hasattr(controller, 'set_lane_graph'):
                    controller.set_lane_graph(self._lane_graph)
                    # v16.0: 减少打印
            # 注入到全局硬约束保护器
            if self._hard_guard is not None:
                self._hard_guard.set_lane_graph(self._lane_graph)
        except Exception as e:
            pass  # v16.0: LaneGraph init failed silently
            self._lane_graph = None
            # 回退到边界估计器
            self._init_boundary_estimator_from_agents()
        
        # vNext: 初始化护盾动作日志
        self._shield_action_log = []
        
        # Audit: L4 步级二值累计（per agent）
        self._l4_shield_any_steps = {}   # {agent_id: count}
        self._l4_shield_by_type_steps = {}  # {agent_id: {type: count}}
        self._l4_pp_any_steps = {}       # {agent_id: count}
        self._l4_pp_by_type_steps = {}   # {agent_id: {type: count}}
        self._l4_total_plan_steps = 0    # plan_traj 被调用的总次数
    
    def _init_boundary_estimator_from_agents(self):
        """
        从agent初始位置初始化道路边界估计器
        
        当无HD地图时，使用agent的初始位置来估计道路边界
        注意: 实际初始化将在第一次plan_traj时完成，此时有ego状态
        """
        self._boundary_estimator_initialized = False
        
        # 注入到所有AdversarialController (实际初始化稍后进行)
        for agent_id in self.adversarial_agents:
            controller = self.controller.get(agent_id)
            if hasattr(controller, 'set_boundary_estimator'):
                controller.set_boundary_estimator(self._boundary_estimator)
                # v16.0: 减少打印
    
    def _update_boundary_estimator(self, ego_state):
        """
        使用实际的ego状态更新边界估计器
        
        在第一次plan_traj时调用，此时有正确的ego位置
        """
        if self._boundary_estimator is None:
            return
        
        if hasattr(self, '_boundary_estimator_initialized') and self._boundary_estimator_initialized:
            return
        
        # 收集NPC初始状态
        npc_states = {}
        for agent_id in self.adversarial_agents:
            if agent_id in self.stats:
                state = self.stats[agent_id]
                # stats格式: [a, b, height, yaw, v]
                npc_states[agent_id] = np.array([
                    state[0].item() if hasattr(state[0], 'item') else float(state[0]),
                    state[1].item() if hasattr(state[1], 'item') else float(state[1]),
                    state[3].item() if hasattr(state[3], 'item') else float(state[3]),  # yaw
                    state[4].item() if hasattr(state[4], 'item') else float(state[4])   # v
                ])
        
        if npc_states:
            # 转换ego_state为numpy
            ego_np = ego_state.numpy() if hasattr(ego_state, 'numpy') else np.array(ego_state)
            self._boundary_estimator.initialize_from_scene(ego_np, npc_states)
            self._boundary_estimator_initialized = True
            # v16.0: 减少打印
    
    def _log_shield_action(self, action, timestamp: float):
        """
        vNext: 记录护盾动作到日志
        
        Args:
            action: ShieldAction 实例
            timestamp: 当前时间戳
        """
        log_entry = {
            'timestamp': timestamp,
            'agent_id': action.agent_id,
            'action_type': action.action_type,
            'reason': action.reason,
            'original_pos': action.original_state[:2].tolist() if hasattr(action.original_state, 'tolist') else list(action.original_state[:2]),
            'modified_pos': action.modified_state[:2].tolist() if hasattr(action.modified_state, 'tolist') else list(action.modified_state[:2])
        }
        
        if not hasattr(self, '_shield_action_log'):
            self._shield_action_log = []
        
        self._shield_action_log.append(log_entry)
    
    def get_shield_action_log(self):
        """获取护盾动作日志（用于保存）"""
        if not hasattr(self, '_shield_action_log'):
            return []
        return self._shield_action_log

    def update_ground(self, ground):
        self.ground = ground

    def set_static_points(self, points):
        """
        vNext: 设置静态障碍物点云
        
        从 HUGSimEnv 接收 Gaussian 语义分割得到的静态障碍物点云，
        用于 NPC 的静态碰撞检测。
        
        Args:
            points: torch.Tensor [N, 3] 静态障碍物点云 (x, y, z)
        """
        self._static_points = points
        
        # 传递给硬约束保护器
        if self._hard_guard is not None:
            # 转换为简单的 numpy 格式 [[x, y], ...]
            if hasattr(points, 'cpu'):
                points_np = points.detach().cpu().numpy()
            else:
                points_np = np.array(points)
            
            # 降采样以提高性能（每10个点取1个）
            if len(points_np) > 1000:
                indices = np.random.choice(len(points_np), size=1000, replace=False)
                points_np = points_np[indices]
            
            # 转换为 [N, 2] 格式 (只需要 x, z 坐标，对应 a, b)
            # 注意：Gaussian 坐标系中 y 是高度，x 和 z 对应 HUGSIM 的 a 和 b
            static_obstacles = []
            for p in points_np:
                static_obstacles.append(np.array([p[0], p[2]]))  # [a, b] = [x, z]
            
            for guard in self._hard_guard._guards.values():
                guard.set_static_obstacles(static_obstacles)
            
            # v16.0: 减少打印

    def update_agent_route(self):
        assert self.unified_map is not None, "Map shouldn't be None to forecast agent path"
        for iid, stat in self.stats.items():
            path = self.unified_map.get_route(stat)
            if path is None:
                pass  # v16.0: path not found silently
            if path is not None:
                self.route[iid] = torch.from_numpy(np.hstack([path[:, :2], path[:, -1:]]))

    def get_l4_audit_data(self):
        """返回 L4 层（shield + postprocess）的 per-agent 审计数据"""
        n = max(self._l4_total_plan_steps, 1)
        data = {}
        for iid in self.adversarial_agents:
            shield_any = self._l4_shield_any_steps.get(iid, 0)
            shield_bt = self._l4_shield_by_type_steps.get(iid, {})
            pp_any = self._l4_pp_any_steps.get(iid, 0)
            pp_bt = self._l4_pp_by_type_steps.get(iid, {})
            data[iid] = {
                'L4_shield': {
                    'any': shield_any,
                    'ratio': shield_any / n,
                    'by_type': dict(shield_bt),
                    'by_type_ratio': {k: v / n for k, v in shield_bt.items()},
                },
                'L4_postprocess': {
                    'any': pp_any,
                    'ratio': pp_any / n,
                    'by_type': dict(pp_bt),
                    'by_type_ratio': {k: v / n for k, v in pp_bt.items()},
                },
                'l4_total_plan_steps': self._l4_total_plan_steps,
            }
        return data

    def ground_height(self, u, v):
        """
        v33.0: 使用距离加权多相机插值估计地面高度，避免相机切换导致的高度跳变
        """
        cam_poses, cam_height, _ = self.ground
        cam_dist = np.sqrt(
            (cam_poses[:-1, 0, 3] - u) ** 2 + (cam_poses[:-1, 2, 3] - v) ** 2
        )
        
        # 取最近的 K 个相机做距离加权平均
        K = min(3, len(cam_dist))
        top_k_indices = np.argpartition(cam_dist, K)[:K]
        top_k_dists = cam_dist[top_k_indices]
        
        # 反距离加权 (1/d)，最近的权重最大
        eps = 1e-6
        weights = 1.0 / (top_k_dists + eps)
        weights /= weights.sum()
        
        weighted_height = 0.0
        for idx, w in zip(top_k_indices, weights):
            c2w = cam_poses[idx]
            w2c = np.linalg.inv(c2w)
            uv_local = w2c[:3, :3] @ np.array([u, 0, v]) + w2c[:3, 3]
            uv_local[1] = 0
            uv_world = c2w[:3, :3] @ uv_local + c2w[:3, 3]
            weighted_height += w * uv_world[1]
        
        return weighted_height + cam_height

    # ===== v8.2: IDM运动学校正 =====
    
    def _correct_idm_kinematics(self, current_state, idm_output, dt, has_path=True):
        """
        v8.2: 校正IDM输出以符合HUGSIM运动学
        v26.0: 修复无路径时的异常行为
        
        问题：IDM使用线性插值向路径点移动，导致车辆"平移"
        修复：使用IDM计算的速度，但用HUGSIM运动学更新位置
        
        v26.0关键修复：
        - 当无路径(path=None)时，IDM返回原状态的深拷贝
        - 此时不应进行运动学更新（保持原位），否则会导致异常行为
        - 添加has_path参数控制是否进行运动学校正
        
        HUGSIM运动学：
        - a = a - v * sin(yaw) * dt
        - b = b + v * cos(yaw) * dt
        
        Args:
            current_state: [a, b, yaw, v] 当前状态
            idm_output: IDM计算的下一状态（位置可能有问题）
            dt: 时间步长
            has_path: v26.0新增 - 是否有路径，无路径时使用简单运动学保持直行
        
        Returns:
            校正后的状态 [a, b, yaw, v]
        """
        import torch
        
        # 提取当前状态
        if isinstance(current_state, torch.Tensor):
            a, b, yaw, v = current_state[0].item(), current_state[1].item(), current_state[2].item(), current_state[3].item()
        else:
            a, b, yaw, v = current_state[0], current_state[1], current_state[2], current_state[3]
        
        # 提取IDM计算的新速度和朝向
        if isinstance(idm_output, torch.Tensor):
            new_yaw = idm_output[2].item()
            new_v = idm_output[3].item()
        else:
            new_yaw = idm_output[2]
            new_v = idm_output[3]
        
        # v26.0关键修复：无路径时，使用当前yaw保持直行，不使用IDM的yaw
        # 因为无路径时IDM只是返回原状态的深拷贝，yaw不变，位置也不变
        # 我们应该让车辆按当前yaw直行而非停在原地
        if not has_path:
            # 无路径：按当前方向匀速直行
            # 使用当前速度和yaw（不是IDM输出的）
            new_a = a - v * np.sin(yaw) * dt
            new_b = b + v * np.cos(yaw) * dt
            new_yaw = yaw  # 保持航向不变
            new_v = v  # 保持速度不变
        else:
            # 有路径：使用平均速度和朝向进行运动学更新
            avg_v = (v + new_v) / 2
            avg_yaw = (yaw + new_yaw) / 2
            
            # HUGSIM运动学: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
            new_a = a - avg_v * np.sin(avg_yaw) * dt
            new_b = b + avg_v * np.cos(avg_yaw) * dt
        
        # 返回校正后的状态
        if isinstance(idm_output, torch.Tensor):
            corrected = idm_output.clone()
            corrected[0] = new_a
            corrected[1] = new_b
            corrected[2] = new_yaw
            corrected[3] = new_v
            return corrected
        else:
            return np.array([new_a, new_b, new_yaw, new_v])
    
    # ===== v6.0: 全局碰撞检查 =====
    
    def _predict_trajectory(self, state, horizon_steps: int = 10, yaw_rate: float = 0.0) -> list:
        """
        v8.9: 预测车辆未来轨迹（支持航向变化）
        
        Args:
            state: [a, b, height, yaw, v] 车辆状态
            horizon_steps: 预测步数
            yaw_rate: 航向变化率 (rad/s)，用于转弯时的轨迹预测
        
        Returns:
            list of (a, b, t) 预测位置序列
        """
        # v8.9: 安全处理状态索引
        if len(state) >= 5:
            a, b, yaw, v = state[0].item(), state[1].item(), state[3].item(), state[4].item()
        else:
            a, b, yaw, v = state[0].item(), state[1].item(), state[2].item(), state[3].item()
        
        trajectory = [(a, b, 0)]  # 当前位置
        
        for step in range(1, horizon_steps + 1):
            t = step * self.dt
            # v8.9: 考虑航向变化
            yaw = yaw + yaw_rate * self.dt
            # HUGSIM运动学: a -= v*sin(yaw)*dt, b += v*cos(yaw)*dt
            a = a - v * np.sin(yaw) * self.dt
            b = b + v * np.cos(yaw) * self.dt
            trajectory.append((a, b, t))
        
        return trajectory
    
    def _trajectories_will_collide(self, traj_i: list, traj_j: list, collision_dist: float = 3.0) -> tuple:
        """
        v8.8: 检查两条轨迹是否会在同一时间交叉
        
        Args:
            traj_i, traj_j: 轨迹序列 [(a, b, t), ...]
            collision_dist: 碰撞距离阈值
        
        Returns:
            (will_collide, collision_time_step, min_distance)
        """
        min_dist = float('inf')
        collision_step = -1
        
        # 检查每个时间步的位置
        for step in range(min(len(traj_i), len(traj_j))):
            ai, bi, ti = traj_i[step]
            aj, bj, tj = traj_j[step]
            
            dist = np.sqrt((ai - aj)**2 + (bi - bj)**2)
            if dist < min_dist:
                min_dist = dist
                collision_step = step
        
        will_collide = min_dist < collision_dist
        return will_collide, collision_step, min_dist
    
    def _get_priority(self, agent_id: str, phase: str) -> int:
        """获取优先级（ENGAGE > APPROACH > FOLLOW）"""
        priority_map = {"engage": 3, "approach": 2, "follow": 1}
        return priority_map.get(phase, 0)
    
    def _resolve_collisions(self, proposals: dict, phases: dict, current_states: dict, behavior_hints: dict = None, timestamp: float = 0.0) -> dict:
        """
        全局碰撞检查（vNext增强版：优先使用GlobalSafetyShield）
        
        proposals: {agent_id: next_state}
        phases: {agent_id: phase_string}
        current_states: {agent_id: current_state}
        behavior_hints: v32.0新增 - {agent_id: behavior_string}，传递给全局HardConstraintGuard
        timestamp: v32.0新增 - 当前时间戳
        """
        # v2.0: 优先使用GlobalSafetyShield
        if self._safety_shield is not None:
            try:
                # 转换为numpy格式
                proposals_np = {}
                current_np = {}
                for k, v in proposals.items():
                    if isinstance(v, torch.Tensor):
                        proposals_np[k] = v.detach().cpu().numpy()
                    else:
                        proposals_np[k] = np.array(v)
                
                for k, v in current_states.items():
                    if isinstance(v, torch.Tensor):
                        current_np[k] = v.detach().cpu().numpy()
                    else:
                        current_np[k] = np.array(v)
                
                # 使用增强版Shield（带地图边界检查）
                if self._lane_graph is not None:
                    resolved_np = self._safety_shield.resolve_with_boundary(
                        proposals=proposals_np,
                        current_states=current_np,
                        phases=phases,
                        lane_graph=self._lane_graph,
                        ego_id='ego',
                        dt=self.dt
                    )
                else:
                    resolved_np = self._safety_shield.resolve(
                        proposals=proposals_np,
                        current_states=current_np,
                        phases=phases,
                        ego_id='ego',
                        dt=self.dt
                    )

                # vNext: 全局硬约束保护（禁止直接改位置，统一用运动学重算）
                # v32.0: 传递behavior_hints，确保对抗NPC在chase/approach阶段使用宽松约束
                if self._hard_guard is not None:
                    resolved_np = self._hard_guard.guard_all(
                        proposals=resolved_np,
                        current_states=current_np,
                        ego_state=proposals_np.get('ego', None),
                        ego_id='ego',
                        dt=self.dt,
                        behavior_hints=behavior_hints,
                        timestamp=timestamp
                    )
                
                # 转回tensor
                return {k: torch.tensor(v, dtype=torch.float32) for k, v in resolved_np.items()}
            except Exception as e:
                # SafetyShield失败，退化到简单方法
                pass
        
        # v8.8: 基于轨迹预测的碰撞检查（而非简单距离）
        agent_ids = list(proposals.keys())
        n = len(agent_ids)
        
        if n < 2:
            return proposals
        
        safe_proposals = {k: v.clone() if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32) 
                         for k, v in proposals.items()}
        
        COLLISION_DIST = 3.5  # 碰撞距离阈值
        PREDICTION_STEPS = 10  # 预测10步
        MIN_SAFE_SPEED = 1.0
        
        # 预测每个agent的轨迹
        # v8.9: 修复状态索引 - proposals格式是[a, b, yaw, v]（4元素）
        def predict_traj(state, steps):
            # proposals中的状态是4元素: [a, b, yaw, v]
            if len(state) >= 5:
                # 5元素状态: [a, b, height, yaw, v]
                a, b, yaw, v = state[0].item(), state[1].item(), state[3].item(), state[4].item()
            else:
                # 4元素状态: [a, b, yaw, v]
                a, b, yaw, v = state[0].item(), state[1].item(), state[2].item(), state[3].item()
            traj = [(a, b)]
            for _ in range(steps):
                a = a - v * np.sin(yaw) * self.dt
                b = b + v * np.cos(yaw) * self.dt
                traj.append((a, b))
            return traj
        
        trajectories = {aid: predict_traj(safe_proposals[aid], PREDICTION_STEPS) for aid in agent_ids}
        
        for i in range(n):
            for j in range(i + 1, n):
                id_i, id_j = agent_ids[i], agent_ids[j]
                traj_i, traj_j = trajectories[id_i], trajectories[id_j]
                
                # 检查轨迹是否会在同一时刻交叉
                min_dist = float('inf')
                collision_step = -1
                for step in range(min(len(traj_i), len(traj_j))):
                    dist = np.sqrt((traj_i[step][0] - traj_j[step][0])**2 + 
                                   (traj_i[step][1] - traj_j[step][1])**2)
                    if dist < min_dist:
                        min_dist = dist
                        collision_step = step
                
                # v8.10: 只有轨迹会交叉时才需要避让
                # 修复: 禁止直接修改位置（会导致平移现象），只通过速度调整
                if min_dist < COLLISION_DIST:
                    pri_i = self._get_priority(id_i, phases.get(id_i, "follow"))
                    pri_j = self._get_priority(id_j, phases.get(id_j, "follow"))
                    
                    if pri_i > pri_j:
                        loser = id_j
                    elif pri_j > pri_i:
                        loser = id_i
                    else:
                        loser = id_i if safe_proposals[id_i][3].item() > safe_proposals[id_j][3].item() else id_j
                    
                    prop = safe_proposals[loser]
                    other = safe_proposals[id_i if loser == id_j else id_j]
                    
                    # 紧迫度：碰撞越近越紧迫
                    urgency = max(0.3, 1.0 - collision_step / PREDICTION_STEPS)
                    
                    # v8.10: 只通过速度调整避免碰撞，禁止横向位置修改
                    # 后车减速是最可靠的避碰策略
                    if prop[1].item() < other[1].item():  # loser在后面
                        speed_factor = max(0.5, 1.0 - urgency * 0.5)
                        safe_proposals[loser][3] = max(MIN_SAFE_SPEED, prop[3].item() * speed_factor)
                    else:
                        # loser在前面，让它保持速度不变，让后车自然拉开距离
                        pass
        
        return safe_proposals

    def plan_traj(self, t, ego_stats):
        # v8.12: 防止重复调用导致状态跳变
        # Gym环境包装器可能多次调用reset()，每次都会触发plan_traj
        # 如果同一时间戳已处理过，直接返回缓存的结果
        if t == self._last_processed_timestamp and hasattr(self, '_last_b2ws'):
            return self._last_b2ws
        self._last_processed_timestamp = t
        
        # v7.0: 初始化边界估计器(使用实际ego状态)
        if self._lane_graph is None and self._boundary_estimator is not None:
            self._update_boundary_estimator(ego_stats)
        
        all_stats = [ego_stats]
        for iid, stat in self.stats.items():
            all_stats.append(stat[[0, 1, 3, 4]])  # a, b, yaw, v
        all_stats = torch.stack(all_stats, dim=0)
        
        # v26.0关键修复：Ego和NPC使用不同的运动学预测！
        # - Ego (索引0): 使用 constant_headaway，运动学 (+sin, +cos)
        # - NPC (索引1+): 使用 constant_headaway_npc，运动学 (-sin, +cos)
        # 
        # 禁止规则（openspec-apply.md）：❌ 使用 constant_headaway 生成NPC轨迹
        ego_future = constant_headaway(all_stats[:1], num_steps=self.PREDICT_STEPS, dt=self.dt)  # [1, T, 4]
        if len(all_stats) > 1:
            npc_future = constant_headaway_npc(all_stats[1:], num_steps=self.PREDICT_STEPS, dt=self.dt)  # [N-1, T, 4]
            future_states = torch.cat([ego_future, npc_future], dim=0)  # [N, T, 4]
        else:
            future_states = ego_future

        # v6.3: 收集所有控制器的proposals和phase（统一全局护盾）
        proposals = {}
        phases = {}
        current_states = {}
        controller_map = {}
        
        # === v19.0: 多车协调 - 分配角色（单NPC也需要角色分配） ===
        # v19.0修复：单NPC场景也需要角色分配，否则行为选择会走默认逻辑
        if len(self.adversarial_agents) >= 1:  # v19.0: 从 >= 2 改为 >= 1
            # 收集所有对抗NPC的状态
            adv_npc_states = {}
            for agent_id in self.adversarial_agents:
                if agent_id in self.stats:
                    stat = self.stats[agent_id]
                    adv_npc_states[agent_id] = stat[[0, 1, 3, 4]].numpy()  # [a, b, yaw, v]
            
            # 使用协调器分配角色
            if adv_npc_states:
                ego_np = ego_stats.numpy() if hasattr(ego_stats, 'numpy') else np.array(ego_stats)
                ego_future_np = future_states[0].numpy() if hasattr(future_states[0], 'numpy') else np.array(future_states[0])
                
                coordination_plan = self._multi_agent_coordinator.coordinate(
                    npc_states=adv_npc_states,
                    ego_state=ego_np,
                    ego_prediction=ego_future_np,
                    lane_graph=self._lane_graph
                )
                
                # 将角色和空间约束分配给各个控制器
                for agent_id, role in coordination_plan.role_assignments.items():
                    if agent_id in self.controller:
                        controller = self.controller[agent_id]
                        if hasattr(controller, 'set_role'):
                            controller.set_role(role)
                            # v16.0: 减少打印（角色分配只在debug时输出）
                            pass
                        
                        # v8.2: 传递空间约束
                        if hasattr(controller, 'set_spatial_constraint'):
                            constraint = self._multi_agent_coordinator.get_spatial_constraint(agent_id)
                            if constraint:
                                controller.set_spatial_constraint(constraint)
        
        b2ws = {}
        for iid, stat in self.stats.items():
            # find closet neighbors
            curr_xy_agents = all_stats[:, :2]
            distance_agents = torch.norm(curr_xy_agents - stat[:2], dim=-1)
            neighbor_idx = torch.argsort(distance_agents)[1:self.NUM_NEIGHBORS + 1]
            neighbors = future_states[neighbor_idx]

            controller = self.controller[iid]
            controller_map[iid] = controller
            if type(controller) is IDM:
                path = self.route[iid]
                next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], path=path, dt=self.dt,
                                              neighbors=neighbors)
                # v8.2: 修复IDM运动学问题 - IDM使用线性插值，需要校正为HUGSIM运动学
                # v26.0: 传入路径是否存在，无路径时使用简单直行逻辑
                has_path = path is not None
                next_xyrv = self._correct_idm_kinematics(stat[[0, 1, 3, 4]], next_xyrv, self.dt, has_path=has_path)
            elif type(controller) is AttackPlanner:
                safe_neighbors = neighbors[1:, ...]
                next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], unified_map=self.unified_map, dt=0.1,
                                              neighbors=safe_neighbors, attacked_states=future_states[0],
                                              new_plan=((t // self.dt) % self.ATTACK_FREQ == 0))
            elif type(controller) is ConstantPlanner:
                next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], dt=self.dt)
            elif type(controller) is UnicyclePlanner:
                next_xyrv = controller.update(dt=self.dt)
            # ===== v8.0: OptimizedAdversarialController 分支 (基于 SplinePlanner) =====
            elif isinstance(controller, OptimizedAdversarialController):
                # v8.0: 使用优化后的控制器 (基于 SplinePlanner 采样)
                # 注意：OptimizedAdversarialController 内部已处理硬约束，
                # 但仍经过全局 SafetyShield 以确保多车协调
                next_xyrv = controller.update(
                    state=stat[[0, 1, 3, 4]],      # [a, b, yaw, v]
                    dt=self.dt,
                    ego_state=ego_stats,           # Ego当前状态
                    ego_future=future_states[0],   # Ego预测轨迹
                    neighbors=neighbors,           # 邻居轨迹
                    timestamp=t,                   # 当前时间戳
                    path=self.route[iid],          # 路径（如果有）
                    unified_map=self.unified_map   # 地图（如果有）
                )
                
                phases[iid] = controller.get_phase()
            
            # ===== v2.0: AdversarialController 分支 (旧版) =====
            elif isinstance(controller, AdversarialController):
                # v2.0: 使用旧的模块化 AdversarialController
                next_xyrv = controller.update(
                    state=stat[[0, 1, 3, 4]],      # [a, b, yaw, v]
                    dt=self.dt,
                    ego_state=ego_stats,           # Ego当前状态
                    ego_future=future_states[0],   # Ego预测轨迹
                    neighbors=neighbors,           # 邻居轨迹
                    timestamp=t,                   # 当前时间戳
                    path=self.route[iid],          # 路径（如果有）
                    unified_map=self.unified_map   # 地图（如果有）
                )
                
                phases[iid] = controller.get_phase()
            else:
                raise NotImplementedError(f"Unknown controller type: {type(controller)}")
            
            proposals[iid] = next_xyrv.float()
            current_states[iid] = stat[[0, 1, 3, 4]].clone()
            if iid not in phases:
                phases[iid] = "follow"
        
        # v8.13: 将Ego状态加入proposals，使SafetyShield能检测NPC-Ego碰撞
        # 之前的bug: Ego不在proposals中，导致NPC与Ego的碰撞检测完全失效
        ego_state = ego_stats[[0, 1, 3, 4]] if len(ego_stats) >= 5 else ego_stats[:4]
        proposals['ego'] = ego_state.float()
        current_states['ego'] = ego_state.clone()
        phases['ego'] = 'ego'  # ego最高优先级
        
        # v32.0: 收集对抗NPC的行为提示，传递给全局HardConstraintGuard
        # 解决问题：全局Guard之前不知道NPC的当前行为，使用默认的严格边界约束，
        # 导致处于chase/approach阶段的对抗NPC被反复减速到min_speed
        behavior_hints = {}
        for iid in controller_map:
            ctrl = controller_map[iid]
            if hasattr(ctrl, 'get_current_behavior'):
                behavior_hints[iid] = ctrl.get_current_behavior()
        
        # Audit: 清空全局 guard 动作，防止 fallback 路径时读到上一步陈旧数据
        if self._hard_guard is not None and hasattr(self._hard_guard, 'clear_all_actions'):
            self._hard_guard.clear_all_actions()

        # v6.3: 全局护盾（所有车辆）
        resolved_proposals = self._resolve_collisions(
            proposals,
            phases,
            current_states,
            behavior_hints=behavior_hints,
            timestamp=t
        )
        
        # v8.13: 移除ego的resolved状态（ego不由此控制）
        if 'ego' in resolved_proposals:
            del resolved_proposals['ego']

        # === vNext: 记录护盾动作日志 ===
        shield_actions = []
        if self._safety_shield is not None and hasattr(self._safety_shield, 'get_actions'):
            shield_actions = self._safety_shield.get_actions()
            for action in shield_actions:
                self._log_shield_action(action, t)

        # Audit: 收集 GlobalHardConstraintGuard 的 per-agent 动作
        global_guard_actions = {}
        if self._hard_guard is not None and hasattr(self._hard_guard, 'get_all_actions'):
            global_guard_actions = self._hard_guard.get_all_actions()

        # Audit: 递增 plan 步数计数器
        self._l4_total_plan_steps += 1

        # 写回状态，并通知护盾动作
        for iid, resolved_xyrv in resolved_proposals.items():
            controller = controller_map.get(iid)

            # UnicyclePlanner 直接使用原始 proposal（日志精确位置），
            # 跳过 safety shield 和所有后处理：
            #   - unicycle 的 yaw 坐标约定与后处理运动学公式不同
            #   - 日志回放轨迹来自真实记录，不需要运动学修正
            if type(controller) is UnicyclePlanner:
                stat = self.stats[iid]
                next_stat = torch.zeros_like(stat)
                next_stat[[0, 1, 3, 4]] = proposals[iid].float()
                next_stat[2] = stat[2]
                self.stats[iid] = next_stat
                continue

            # ---- Audit: L4_shield（仲裁+全局guard） ----
            if iid in self.adversarial_agents:
                proposal_l3 = proposals.get(iid)
                if proposal_l3 is not None and _state_differs(proposal_l3, resolved_xyrv):
                    self._l4_shield_any_steps[iid] = self._l4_shield_any_steps.get(iid, 0) + 1
                    step_types = set()
                    for sa in shield_actions:
                        if sa.agent_id == iid:
                            step_types.add(sa.action_type)
                    if iid in global_guard_actions and global_guard_actions[iid]:
                        step_types.add('global_guard')
                    agent_by_type = self._l4_shield_by_type_steps.setdefault(iid, {})
                    for st in step_types:
                        agent_by_type[st] = agent_by_type.get(st, 0) + 1

            stat = self.stats[iid]
            next_stat = torch.zeros_like(stat)
            next_stat[[0, 1, 3, 4]] = resolved_xyrv.float()
            next_stat[2] = stat[2]
            
            # ---- Audit: 保存后处理前的状态快照（仅对抗 agent）----
            pp_snapshot = next_stat[[0, 1, 3, 4]].clone() if iid in self.adversarial_agents else None
            pp_types_triggered = set()

            # v8.13: 全局速度保护 - 符合需求11，禁止停车阻挡
            MIN_GLOBAL_SPEED = 2.0  # 统一最小速度
            if next_stat[4] < MIN_GLOBAL_SPEED:
                next_stat[4] = MIN_GLOBAL_SPEED
                if pp_snapshot is not None:
                    pp_types_triggered.add('speed_clamp')
            
            # v33.0: 加速度限制 - 与控制器 max_accel 保持一致
            # 对抗NPC使用控制器的加速度限制，非对抗NPC使用保守值
            is_adversarial = iid in self.adversarial_agents
            MAX_ACCELERATION = 8.0 if is_adversarial else 5.0
            current_v = stat[4].item()
            next_v = next_stat[4].item()
            acceleration = (next_v - current_v) / self.dt
            if abs(acceleration) > MAX_ACCELERATION:
                clamped_accel = np.sign(acceleration) * MAX_ACCELERATION
                next_stat[4] = current_v + clamped_accel * self.dt
                next_v = next_stat[4].item()
                if pp_snapshot is not None:
                    pp_types_triggered.add('accel_clamp')
            
            # v8.13: 运动学约束 - 确保位置更新符合HUGSIM运动学
            current_a, current_b = stat[0].item(), stat[1].item()
            next_a, next_b = next_stat[0].item(), next_stat[1].item()
            current_yaw = stat[3].item()
            next_yaw = next_stat[3].item()
            
            da_actual = next_a - current_a
            db_actual = next_b - current_b
            position_jump = np.sqrt(da_actual**2 + db_actual**2)
            
            avg_v = (current_v + next_v) / 2
            avg_yaw = (current_yaw + next_yaw) / 2
            da_theory = -avg_v * np.sin(avg_yaw) * self.dt
            db_theory = avg_v * np.cos(avg_yaw) * self.dt
            
            # v33.0: 对抗NPC允许更大位移（高速追赶需要）
            MAX_POSITION_JUMP = avg_v * self.dt * 1.3 if is_adversarial else 4.0
            
            position_fixed = False
            if position_jump > MAX_POSITION_JUMP:
                next_stat[0] = current_a + da_theory
                next_stat[1] = current_b + db_theory
                position_fixed = True
            elif position_jump > 0.1:
                da_sign_match = (da_actual * da_theory >= 0) if abs(da_theory) > 0.05 else True
                db_sign_match = (db_actual * db_theory >= 0) if abs(db_theory) > 0.05 else True
                
                if not da_sign_match or not db_sign_match:
                    blend_factor = 0.8
                    next_stat[0] = current_a + blend_factor * da_theory + (1 - blend_factor) * da_actual
                    next_stat[1] = current_b + blend_factor * db_theory + (1 - blend_factor) * db_actual
                    position_fixed = True
            
            if position_fixed and pp_snapshot is not None:
                pp_types_triggered.add('position_fix')
            
            # ---- Audit: L4_postprocess 步级二值统计 ----
            if pp_snapshot is not None:
                final_state = next_stat[[0, 1, 3, 4]]
                if _state_differs(pp_snapshot, final_state):
                    self._l4_pp_any_steps[iid] = self._l4_pp_any_steps.get(iid, 0) + 1
                    agent_pp_bt = self._l4_pp_by_type_steps.setdefault(iid, {})
                    for pt in pp_types_triggered:
                        agent_pp_bt[pt] = agent_pp_bt.get(pt, 0) + 1
            
            self.stats[iid] = next_stat

            # 护盾修正提示
            orig = proposals[iid]
            diff = torch.norm((resolved_xyrv - orig)[:2])
            if diff > 1e-3 and hasattr(controller, 'notify_shield_action'):
                action_type = "slow_down"
                for action in shield_actions:
                    if action.agent_id == iid:
                        action_type = action.action_type
                        break
                controller.notify_shield_action(action_type, timestamp=t)
        
        # 计算b2ws用于渲染
        for iid, stat in self.stats.items():
            controller = self.controller[iid]
            next_stat = stat
            
            b2w = np.eye(4)
            raw_h = self.ground_height(next_stat[0].numpy(), next_stat[1].numpy())
            # v33.1: 对每个agent限制单步高度变化，减少视觉抖动（不影响平面运动学）
            prev_h = self._last_render_heights.get(iid)
            if prev_h is None:
                h = raw_h
            else:
                max_height_step = 0.05  # 每帧最多5cm高度变化
                h = prev_h + float(np.clip(raw_h - prev_h, -max_height_step, max_height_step))
            self._last_render_heights[iid] = h
            if type(controller) is UnicyclePlanner:
                b2w[:3, :3] = SCR.from_euler('y', [-stat[3]]).as_matrix()
                b2w[:3, 3] = np.array([next_stat[0], h + stat[2], next_stat[1]])
            else:
                # v8.12: 移除rectify_angle，与状态初始化保持一致
                # 原代码在状态初始化时加了rectify_angle，渲染时又减去，形成双重修正
                # 现在状态初始化不再加rectify_angle，渲染时也不需要减
                b2w[:3, :3] = SCR.from_euler('y', [-stat[3] - np.pi / 2]).as_matrix()
                b2w[:3, 3] = np.array([next_stat[0], h + stat[2], next_stat[1]])
            b2ws[iid] = torch.tensor(b2w).float().cuda()

        # v8.12: 缓存结果，防止重复调用时重新计算
        self._last_b2ws = [b2ws, {}]
        return self._last_b2ws


class CachedUnifiedMap:
    """
    vNext: 从缓存直接加载地图，不需要完整nuScenes数据库
    
    解决问题: UnifiedDataset需要原始nuScenes元数据(v1.0-trainval)，
             但map_cache已包含处理过的地图数据，可以直接使用。
    """
    
    def __init__(self, cache_path, version, scene_name):
        """
        Args:
            cache_path: 地图缓存根目录 (如 assets/map_cache/nusc_map_cache)
            version: 数据集版本名 (如 nusc_trainval)
            scene_name: 场景名称 (如 scene-0167)
        """
        import dill
        import pandas as pd
        
        self.cache_path = cache_path
        self.version = version
        self.scene_name = scene_name
        
        # 从缓存加载场景元数据
        scene_cache_path = os.path.join(cache_path, version, scene_name)
        metadata_path = os.path.join(scene_cache_path, 'scene_metadata_dt0.10.dill')
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Scene metadata not found: {metadata_path}")
        
        with open(metadata_path, 'rb') as f:
            self.scene_meta = dill.load(f)
        
        self.location = self.scene_meta.location
        # v16.0: 减少打印
        
        # 加载agent数据获取ego起始位姿
        agent_data_path = os.path.join(scene_cache_path, 'agent_data_dt0.10.feather')
        if os.path.exists(agent_data_path):
            agent_df = pd.read_feather(agent_data_path)
            # 获取ego在timestep 0的状态
            ego_data = agent_df[(agent_df['agent_id'] == 'ego') & (agent_df['scene_ts'] == 0)]
            if len(ego_data) > 0:
                x_val = ego_data['x'].values[0]
                y_val = ego_data['y'].values[0]
                heading_val = ego_data['heading'].values[0]
            else:
                # 降级: 使用第一个timestep
                ego_data = agent_df[agent_df['agent_id'] == 'ego'].iloc[0]
                x_val = ego_data['x']
                y_val = ego_data['y']
                heading_val = ego_data['heading']
            
            # 确保转换为float类型（feather可能存储为字符串）
            self.ego_start_pos = np.array([float(x_val), float(y_val)], dtype=np.float64)
            self.ego_start_yaw = float(heading_val)
        else:
            raise FileNotFoundError(f"Agent data not found: {agent_data_path}")
        
        # v8.15: 保存原始yaw和修正后yaw
        # 坐标转换应使用修正后的yaw（因为NPC位置是在GUI中基于修正后yaw设置的）
        self.ego_start_yaw_original = float(self.ego_start_yaw)
        
        # 初始化MapAPI（需要Path对象，MapAPI会自动添加version子目录）
        from pathlib import Path
        map_cache_path = Path(cache_path)
        self.map_api = MapAPI(map_cache_path)
        self.vector_map = self.map_api.get_map(f"{version}:{self.location}")
        
        # rectify_angle仅用于渲染坐标转换，不应用于LaneGraph
        self.rectify_angle = 0
        if self.ego_start_yaw < 0:
            self.ego_start_yaw += np.pi
            self.rectify_angle = np.pi
        self.PATH_LENGTH = 100
        
        # v16.0: 减少打印

    def xyzr_local2world(self, stat):
        """将局部坐标转换为世界坐标
        
        v8.18: 使用原始yaw进行坐标转换
        原因: NPC的本地坐标(a,b)是基于原始坐标系定义的
        """
        # 确保输入是numpy数组
        if hasattr(stat, 'numpy'):
            stat = stat.numpy()
        stat = np.asarray(stat, dtype=np.float64)
        
        # v8.18: 使用原始yaw进行坐标转换
        yaw_for_conversion = float(self.ego_start_yaw_original)
        
        alpha = np.arctan2(float(stat[0]), float(stat[1]))  # 使用arctan2避免除零
        beta = yaw_for_conversion - alpha
        dist = np.linalg.norm(stat[:2])
        delta_x = dist * np.cos(beta)
        delta_y = dist * np.sin(beta)

        world_stat = np.zeros(4)
        world_stat[0] = delta_x + float(self.ego_start_pos[0])
        world_stat[1] = delta_y + float(self.ego_start_pos[1])
        world_stat[3] = float(stat[3]) + yaw_for_conversion

        return world_stat

    def batch_xyzr_world2local(self, stat):
        """批量将世界坐标转换为局部坐标
        
        v8.18: 使用原始yaw进行坐标转换
        """
        # 确保输入是numpy数组
        stat = np.asarray(stat, dtype=np.float64)
        ego_pos = np.asarray(self.ego_start_pos, dtype=np.float64)
        # v8.18: 使用原始yaw进行坐标转换
        ego_yaw = float(self.ego_start_yaw_original)
        
        # 处理除零情况
        dx = stat[:, 0] - ego_pos[0]
        dy = stat[:, 1] - ego_pos[1]
        beta = np.arctan2(dy, dx)
        alpha = ego_yaw - beta
        dist = np.linalg.norm(stat[:, :2] - ego_pos, axis=1)
        delta_x = dist * np.sin(alpha)
        delta_y = dist * np.cos(alpha)

        local_stat = np.zeros_like(stat, dtype=np.float64)
        local_stat[:, 0] = delta_x
        local_stat[:, 1] = delta_y
        local_stat[:, 3] = stat[:, 3] - ego_yaw

        return local_stat

    def get_route(self, stat):
        """
        获取从当前位置开始的路径
        
        v8.1: 增强版 - 如果NPC不在任何车道上，尝试找最近的车道
        """
        # stat: a, b, height, yaw, v
        if hasattr(stat, 'numpy'):
            stat_np = stat[:4].numpy()
        else:
            stat_np = stat[:4]
        curr_xyzr = self.xyzr_local2world(stat_np)
        
        lanes = self.vector_map.get_current_lane(curr_xyzr)

        # v8.1: 如果不在车道上，尝试找最近的车道
        if len(lanes) == 0:
            lanes = self._find_nearest_lane(curr_xyzr)

        if len(lanes) > 0:
            curr_lane = lanes[0]
            path = self.batch_xyzr_world2local(curr_lane.center.xyzh)
            total_path_length = np.linalg.norm(curr_lane.center.xy[1:] - curr_lane.center.xy[:-1], axis=1).sum()
            while total_path_length < self.PATH_LENGTH:
                next_lanes = list(curr_lane.next_lanes)
                if len(next_lanes) == 0:
                    break
                next_lane = self.vector_map.get_road_lane(next_lanes[np.random.randint(len(next_lanes))])
                path = np.vstack([path, self.batch_xyzr_world2local(next_lane.center.xyzh)])
                total_path_length += np.linalg.norm(next_lane.center.xy[1:] - next_lane.center.xy[:-1], axis=1).sum()
                curr_lane = next_lane
        else:
            path = None
        return path
    
    def _find_nearest_lane(self, world_pos, max_dist=20.0):
        """
        v8.1: 找到最近的车道（当NPC不在任何车道上时使用）
        
        Args:
            world_pos: [x, y, yaw, v] 世界坐标
            max_dist: 最大搜索距离
        
        Returns:
            最近车道的列表（与get_current_lane格式一致）
        """
        try:
            pos_xy = np.array([world_pos[0], world_pos[1]])
            
            best_lane = None
            best_dist = float('inf')
            
            # 遍历所有车道找最近的
            if hasattr(self.vector_map, 'lanes'):
                lanes_dict = self.vector_map.lanes
                if isinstance(lanes_dict, dict):
                    lanes_iter = lanes_dict.values()
                else:
                    lanes_iter = lanes_dict
                    
                for lane in lanes_iter:
                    if hasattr(lane, 'center') and hasattr(lane.center, 'xy'):
                        center_xy = np.array(lane.center.xy)
                        if len(center_xy) > 0:
                            dists = np.linalg.norm(center_xy - pos_xy, axis=1)
                            min_dist = dists.min()
                            if min_dist < best_dist and min_dist < max_dist:
                                best_dist = min_dist
                                best_lane = lane
            
            if best_lane is not None:
                return [best_lane]
            return []
        except Exception as e:
            pass  # v16.0: silently handle lane search failure
            return []


class UnifiedMap:
    """地图类 - 与原文件相同，需要完整nuScenes数据库"""
    
    def __init__(self, datapath, version, scene_name):
        self.datapath = datapath
        self.version = version

        self.dataset = UnifiedDataset(
            desired_data=[self.version],
            data_dirs={
                self.version: self.datapath,
            },
            cache_location="~/.unified_data_cache",
            only_types=[AgentType.VEHICLE],
            agent_interaction_distances=defaultdict(lambda: 50.0),
            desired_dt=0.1,
            num_workers=4,
            verbose=True,
        )

        self.map_api = MapAPI(self.dataset.cache_path)

        self.scene = None
        for scene in list(self.dataset.scenes()):
            if scene.name == scene_name:
                self.scene = scene
        assert self.scene is not None, f"Can't find scene {scene_name}"
        self.vector_map = self.map_api.get_map(
            f"{self.version}:{self.scene.location}"
        )
        self.ego_start_pos, self.ego_start_yaw = self.get_start_pose()
        # v8.15: 保存原始yaw用于坐标转换
        self.ego_start_yaw_original = float(self.ego_start_yaw)
        self.rectify_angle = 0
        if self.ego_start_yaw < 0:
            self.ego_start_yaw += np.pi
            self.rectify_angle = np.pi
        self.PATH_LENGTH = 100

    def get_start_pose(self):
        sim_scene: SimulationScene = SimulationScene(
            env_name=self.version,
            scene_name=f"sim_scene",
            scene=self.scene,
            dataset=self.dataset,
            init_timestep=0,
            freeze_agents=True,
        )
        obs = sim_scene.reset()
        assert obs.agent_name[0] == 'ego', 'The first agent is not ego'
        ego_start_pos = obs.curr_agent_state.position[0]
        ego_start_yaw = obs.curr_agent_state.heading[0]
        return ego_start_pos.numpy(), ego_start_yaw.item()

    def xyzr_local2world(self, stat):
        """v8.15: 使用原始yaw进行坐标转换"""
        # 使用arctan2避免除零
        alpha = np.arctan2(stat[0], stat[1])
        # v8.15: 使用原始yaw
        yaw_for_conversion = float(self.ego_start_yaw_original)
        beta = yaw_for_conversion - alpha
        dist = np.linalg.norm(stat[:2])
        delta_x = dist * np.cos(beta)
        delta_y = dist * np.sin(beta)

        world_stat = np.zeros(4)
        world_stat[0] = delta_x + self.ego_start_pos[0]
        world_stat[1] = delta_y + self.ego_start_pos[1]
        world_stat[3] = stat[3] + yaw_for_conversion

        return world_stat

    def batch_xyzr_world2local(self, stat):
        """v8.15: 使用原始yaw进行坐标转换"""
        # v8.15: 使用原始yaw
        yaw_for_conversion = float(self.ego_start_yaw_original)
        # 使用arctan2避免除零
        dx = stat[:, 0] - self.ego_start_pos[0]
        dy = stat[:, 1] - self.ego_start_pos[1]
        beta = np.arctan2(dy, dx)
        alpha = yaw_for_conversion - beta
        dist = np.linalg.norm(stat[:, :2] - self.ego_start_pos, axis=1)
        delta_x = dist * np.sin(alpha)
        delta_y = dist * np.cos(alpha)

        local_stat = np.zeros_like(stat)
        local_stat[:, 0] = delta_x
        local_stat[:, 1] = delta_y
        local_stat[:, 3] = stat[:, 3] - yaw_for_conversion

        return local_stat

    def get_route(self, stat):
        # stat: a, b, height, yaw, v
        curr_xyzr = self.xyzr_local2world(stat[:4].numpy())
        
        lanes = self.vector_map.get_current_lane(curr_xyzr)

        if len(lanes) > 0:
            curr_lane = lanes[0]
            path = self.batch_xyzr_world2local(curr_lane.center.xyzh)
            total_path_length = np.linalg.norm(curr_lane.center.xy[1:] - curr_lane.center.xy[:-1], axis=1).sum()
            while total_path_length < self.PATH_LENGTH:
                next_lanes = list(curr_lane.next_lanes)
                if len(next_lanes) == 0:
                    break
                next_lane = self.vector_map.get_road_lane(next_lanes[np.random.randint(len(next_lanes))])
                path = np.vstack([path, self.batch_xyzr_world2local(next_lane.center.xyzh)])
                total_path_length += np.linalg.norm(next_lane.center.xy[1:] - next_lane.center.xy[:-1], axis=1).sum()
                curr_lane = next_lane
        else:
            path = None
        return path
