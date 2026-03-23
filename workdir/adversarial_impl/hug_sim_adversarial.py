# -*- coding: utf-8 -*-
"""
hug_sim_adversarial.py - 优化后的仿真环境模块 (vNext)

基于: sim/hugsim_env/envs/hug_sim.py
核心改进:
    1. 使用 plan_adversarial.planner 替代原始 planner
    2. 传递静态障碍物点云给 GlobalHardConstraintGuard
    3. 支持 OptimizedAdversarialController 的完整闭环仿真

设计原则:
    - 保持与原始 HUGSimEnv 的完全兼容
    - 通过 Gaussian 语义分割获取静态障碍物
    - 所有修改在 workdir 目录下，不影响原始 HUGSIM 代码
"""

import torch
import numpy as np
from copy import deepcopy
import gymnasium
from gymnasium import spaces
from copy import deepcopy
from sim.utils.sim_utils import create_cam, rt2pose, pose2rt, load_camera_cfg, dense_cam_poses
from scipy.spatial.transform import Rotation as SCR
from sim.utils.score_calculator import create_rectangle, bg_collision_det
import os
import pickle

# ===== 修改1: 使用修改后的 planner =====
from workdir.adversarial_impl.plan_adversarial import planner, UnifiedMap

from omegaconf import OmegaConf
import math
from gaussian_renderer import GaussianModel
from scene.obj_model import ObjModel
from gaussian_renderer import render
import open3d as o3d


def fg_collision_det(ego_box, objs):
    """前景碰撞检测 - ego与NPC碰撞"""
    ego_x, ego_y, _, ego_w, ego_l, ego_h, ego_yaw = ego_box
    ego_poly = create_rectangle(ego_x, ego_y, ego_w, ego_l, ego_yaw)
    for obs in objs:
        obs_x, obs_y, _, obs_w, obs_l, _, obs_yaw = obs
        obs_poly = create_rectangle(
            obs_x, obs_y, obs_w, obs_l, obs_yaw)
        if ego_poly.intersects(obs_poly):
            return True
    return False


def npc_npc_collision_det(objs, collision_threshold=2):
    """
    NPC-NPC碰撞检测（vNext新增）
    
    v14.0: 增大碰撞阈值到5.5m，进一步减少穿模现象
    
    v8.3: 使用基于车辆尺寸的碰撞检测
    当两车中心距离小于两车尺寸之和的一半时判定为碰撞
    
    Args:
        objs: List of [x, y, z, w, l, h, yaw] NPC车辆盒子
        collision_threshold: 碰撞距离阈值（v14.0: 5.5m）
    
    Returns:
        (has_collision, collision_pair): 是否碰撞, 碰撞对索引
    """
    import numpy as np
    
    n = len(objs)
    if n < 2:
        return False, None
    
    # v14.0: 增强碰撞检测
    for i in range(n):
        for j in range(i + 1, n):
            # 计算中心点距离
            dx = objs[i][0] - objs[j][0]
            dy = objs[i][1] - objs[j][1]
            dist = np.sqrt(dx**2 + dy**2)
            
            # 计算每个车辆的安全半径（基于车辆尺寸）
            len_i, wid_i = objs[i][4], objs[i][3]  # l, w
            len_j, wid_j = objs[j][4], objs[j][3]
            
            # v14.0: 使用更保守的安全距离计算
            # 安全距离 = 两车长度之和的一半 + 额外安全裕量
            min_safe_dist = (len_i + len_j) / 2 + 0.5
            
            # 使用较大的阈值
            effective_threshold = max(collision_threshold, min_safe_dist)
            
            if dist < effective_threshold:
                return True, (i, j)
    
    return False, None


def all_collision_det(ego_box, objs):
    """
    全局碰撞检测（vNext新增）
    
    检测所有类型的碰撞：ego-NPC, NPC-NPC
    
    Args:
        ego_box: ego车辆盒子 [x, y, z, w, l, h, yaw]
        objs: NPC车辆盒子列表
    
    Returns:
        dict: {
            'ego_collision': bool,      # ego与NPC碰撞
            'npc_collision': bool,      # NPC之间碰撞
            'collision_type': str,      # 碰撞类型
            'collision_pair': tuple     # 碰撞对
        }
    """
    result = {
        'ego_collision': False,
        'npc_collision': False,
        'collision_type': None,
        'collision_pair': None
    }
    
    # 检测 ego-NPC 碰撞
    if fg_collision_det(ego_box, objs):
        result['ego_collision'] = True
        result['collision_type'] = 'ego_npc'
        return result
    
    # 检测 NPC-NPC 碰撞
    has_npc_collision, pair = npc_npc_collision_det(objs)
    if has_npc_collision:
        result['npc_collision'] = True
        result['collision_type'] = 'npc_npc'
        result['collision_pair'] = pair
        return result
    
    return result


class HUGSimEnv(gymnasium.Env):
    """
    HUGSIM 仿真环境 - 对抗测试版本
    
    与原版本的主要区别：使用修改后的 planner 支持 AdversarialCoach 控制器
    """
    
    def __init__(self, cfg, output):
        super().__init__()
        
        plan_list = cfg.scenario.plan_list
        for control_param in plan_list:
            control_param[5] = os.path.join(cfg.base.realcar_path, control_param[5])

        # read ground infos
        with open(os.path.join(cfg.model_path, 'ground_param.pkl'), 'rb') as f:
            cam_poses, cam_heights, commands = pickle.load(f)
            cam_poses = self._sanitize_cam_poses(cam_poses)
            cam_poses, commands = dense_cam_poses(cam_poses, commands)
            self.ground_model = (cam_poses, cam_heights, commands)

        unified_map = None
        if cfg.scenario.load_HD_map:
            # 优先尝试使用CachedUnifiedMap（不需要完整nuScenes数据库）
            try:
                from workdir.adversarial_impl.plan_adversarial import CachedUnifiedMap
                # 使用map_cache路径而非原始数据集路径
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                map_cache_path = os.path.join(project_root, 'assets', 'map_cache', 'nusc_map_cache')
                unified_map = CachedUnifiedMap(
                    map_cache_path, 
                    cfg.base.HD_map.version, 
                    cfg.scenario.scene_name
                )
                pass  # v16.0: HD map loaded silently
            except Exception as e:
                try:
                    unified_map = UnifiedMap(cfg.base.HD_map.path, cfg.base.HD_map.version, cfg.scenario.scene_name)
                except Exception as e2:
                    print(f"[WARN] HD map failed: {e2}")
                    unified_map = None
        
        self.kinematic = OmegaConf.to_container(cfg.kinematic)
        self.kinematic['min_steer'] = -math.radians(cfg.kinematic.min_steer)
        self.kinematic['max_steer'] = math.radians(cfg.kinematic.max_steer)
        self.kinematic['start_vr']= np.array(cfg.scenario.start_euler) / 180 * np.pi
        self.kinematic['start_vab'] = np.array(cfg.scenario.start_ab)
        self.kinematic['start_velo'] = cfg.scenario.start_velo
        self.kinematic['start_steer'] = cfg.scenario.start_steer

        self.gaussians = GaussianModel(cfg.model.sh_degree, affine=cfg.affine)

        """
        plan_list: a, b, height, yaw, v, model_path, controller, params
        Yaw is based on ego car's orientation. 0 means same direction as ego. 
        Right is positive and left is negative.
        """
        # ===== 使用修改后的 planner（已支持 AdversarialCoach）=====
        self.planner = planner(plan_list, scene_path=cfg.model_path, unified_map=unified_map, ground=self.ground_model, dt=cfg.kinematic.dt)
        
        (model_params, iteration) = torch.load(os.path.join(cfg.model_path, "scene.pth"), weights_only=False)
        self.gaussians.restore(model_params, None)
        
        dynamic_gaussians = {}
        for plan_id in self.planner.ckpts.keys():
            dynamic_gaussians[plan_id] = ObjModel(cfg.model.sh_degree, feat_mutable=False)
            (model_params, iteration) = torch.load(self.planner.ckpts[plan_id], weights_only=False)
            model_params = list(model_params)
            dynamic_gaussians[plan_id].restore(model_params, None)
            
        semantic_idx = torch.argmax(self.gaussians.get_full_3D_features, dim=-1, keepdim=True)
        ground_xyz = self.gaussians.get_full_xyz[(semantic_idx == 0)[:, 0]].detach().cpu().numpy()
        scene_xyz = self.gaussians.get_full_xyz[((semantic_idx > 1) & (semantic_idx != 10))[:, 0]].detach().cpu().numpy()
        ground_pcd = o3d.geometry.PointCloud()
        ground_pcd.points = o3d.utility.Vector3dVector(ground_xyz.astype(float))
        o3d.io.write_point_cloud(os.path.join(output, 'ground.ply'), ground_pcd)
        scene_pcd = o3d.geometry.PointCloud()
        scene_pcd.points = o3d.utility.Vector3dVector(scene_xyz.astype(float))
        o3d.io.write_point_cloud(os.path.join(output, 'scene.ply'), scene_pcd)

        if cfg.scenario.load_HD_map and self.planner.unified_map is not None:
            self.planner.update_agent_route()
        
        self.cam_params, cam_align, self.cam_rect = load_camera_cfg(cfg.camera)
        
        self.ego_verts = np.array([[0.5, 0, 0.5], [0.5, 0, -0.5], [0.5, 1.0,  0.5], [0.5, 1.0, -0.5],
                    [-0.5, 0, -0.5], [-0.5, 0, 0.5], [-0.5, 1.0, -0.5], [-0.5, 1.0, 0.5]])
        self.whl = np.array([1.6, 1.5, 3.0])
        self.ego_verts *= self.whl
        self.data_type = cfg.data_type

        self.action_space = spaces.Dict(
            {
                "steer_rate": spaces.Box(self.kinematic['min_steer'], self.kinematic['max_steer'], dtype=float),
                "acc": spaces.Box(self.kinematic['min_acc'], self.kinematic['max_acc'], dtype=float)
            }
        )
        self.observation_space = spaces.Dict(
            {
                'rgb': spaces.Dict({
                    cam_name: spaces.Box(
                        low=0, high=255, 
                        shape=(params['intrinsic']['H'], params['intrinsic']['W'], 3), dtype=np.uint8
                    ) for cam_name, params in self.cam_params.items()
                }),
                'semantic': spaces.Dict({
                    cam_name: spaces.Box(
                        low=0, high=50, 
                        shape=(params['intrinsic']['H'], params['intrinsic']['W']), dtype=np.uint8
                    ) for cam_name, params in self.cam_params.items()
                }),
                'depth': spaces.Dict({
                    cam_name: spaces.Box(
                        low=0, high=1000, 
                        shape=(params['intrinsic']['H'], params['intrinsic']['W']), dtype=np.float32
                    ) for cam_name, params in self.cam_params.items()
                }),
            }
        )
        self.fric = self.kinematic['fric']

        self.start_vr = self.kinematic['start_vr']
        self.start_vab = self.kinematic['start_vab']
        self.start_velo = self.kinematic['start_velo']
        self.vr = deepcopy(self.kinematic['start_vr'])
        self.vab = deepcopy(self.kinematic['start_vab'])
        self.velo = deepcopy(self.kinematic['start_velo'])
        self.steer = deepcopy(self.kinematic['start_steer'])
        self.dt = self.kinematic['dt']

        bg_color = [1, 1, 1] if cfg.model.white_background else [0, 0, 0]
        self.render_fn = render
        self.render_kwargs = {
            "pc": self.gaussians,
            "bg_color": torch.tensor(bg_color, dtype=torch.float32, device="cuda"),
            "dynamic_gaussians": dynamic_gaussians,
            "unicycles": {} # dummy input, unicycle planner is used for unicycle models
        }
        gaussians = self.gaussians
        semantic_idx = torch.argmax(gaussians.get_3D_features, dim=-1, keepdim=True)
        opacities = gaussians.get_opacity[:, 0]
        mask = ((semantic_idx > 1) & (semantic_idx != 10))[:, 0] & (opacities > 0.8)
        self.points = gaussians.get_xyz[mask]

        # vNext: 将静态点云传递给 planner 用于 NPC 静态碰撞检测
        if self.planner is not None and hasattr(self.planner, 'set_static_points'):
            self.planner.set_static_points(self.points)

        self.last_accel = 0
        self.last_steer_rate = 0

        self.timestamp = 0
    
    @staticmethod
    def _sanitize_cam_poses(cam_poses, jump_threshold=0.8):
        """Filter outlier cam_poses caused by COLMAP BA without rig constraints.

        Detects frames whose 3D position deviates significantly from the
        linear interpolation of their two neighbours (indicating a sudden
        jump rather than smooth vehicle motion).  Replaces them with
        interpolated values.
        """
        n = len(cam_poses)
        if n < 3:
            return cam_poses

        cam_poses = cam_poses.copy()
        pos = cam_poses[:, :3, 3]
        outlier = np.zeros(n, dtype=bool)

        for _ in range(3):
            interp = (pos[:-2] + pos[2:]) / 2
            dev = np.linalg.norm(pos[1:-1] - interp, axis=1)
            new_bad = np.zeros(n, dtype=bool)
            new_bad[1:-1] = dev > jump_threshold
            if not new_bad.any():
                break
            outlier |= new_bad

            good = np.where(~outlier)[0]
            for idx in np.where(outlier)[0]:
                left = good[good < idx]
                right = good[good > idx]
                if len(left) > 0 and len(right) > 0:
                    li, ri = left[-1], right[0]
                    a = (idx - li) / (ri - li)
                    cam_poses[idx, :3, 3] = (1 - a) * cam_poses[li, :3, 3] + a * cam_poses[ri, :3, 3]
                    cam_poses[idx, :3, :3] = cam_poses[li, :3, :3]
                elif len(left) > 0:
                    cam_poses[idx] = cam_poses[left[-1]]
                elif len(right) > 0:
                    cam_poses[idx] = cam_poses[right[0]]
            pos = cam_poses[:, :3, 3]

        n_bad = int(outlier.sum())
        if n_bad > 0:
            print(f"[ground] Sanitized {n_bad}/{n} outlier cam_poses (jump > {jump_threshold}m)")
        return cam_poses

    def ground_height(self, u, v):
        cam_poses, cam_height, _ = self.ground_model
        cam_dist = np.sqrt(
            (cam_poses[:, 0, 3] - u)**2 + (cam_poses[:, 2, 3] - v)**2
        )
        nearest_cam_idx = np.argmin(cam_dist, axis=0)
        nearest_c2w = cam_poses[nearest_cam_idx]

        nearest_w2c = np.linalg.inv(nearest_c2w)
        uhv_local = nearest_w2c[:3, :3] @ np.array([u, 0, v]) + nearest_w2c[:3, 3]
        uhv_local[1] = 0
        uhv_world = nearest_c2w[:3, :3] @ uhv_local + nearest_c2w[:3, 3]
        
        return uhv_world[1]
    
    @property
    def route_completion(self):
        cam_poses, _, _ = self.ground_model
        cam_dist = np.sqrt(
            (cam_poses[:, 0, 3] - self.vab[0])**2 + (cam_poses[:, 2, 3] - self.vab[1])**2
        )
        nearest_cam_idx = np.argmin(cam_dist, axis=0)
        return (nearest_cam_idx + 1) / (cam_poses.shape[0] * 0.9), cam_dist[nearest_cam_idx]
        

    @property
    def vt(self):
        vt = np.zeros(3)
        vt[[0, 2]] = self.vab
        vt[1] = self.ground_height(self.vab[0], self.vab[1])
        return vt
    
    @property
    def ego(self):
        return rt2pose(self.vr, self.vt)
    
    @property
    def ego_state(self):
        return torch.tensor([self.vab[0], self.vab[1], self.vr[1], self.velo])
    
    @property
    def ego_box(self):
        return [self.vt[2], -self.vt[0], -self.vt[1], self.whl[0], self.whl[2], self.whl[1], -self.vr[1]]

    @property
    def objs_list(self):
        obj_boxes = []
        objs = self.render_kwargs['planning'][0]
        for obj_id, obj_b2w in objs.items():
            yaw = SCR.from_matrix(obj_b2w[:3, :3].detach().cpu().numpy()).as_euler('YXZ')[0]
            # X, Y, Z in IMU, w, l, h
            wlh = self.planner.wlhs[obj_id]
            obj_boxes.append([obj_b2w[2, 3].item(), -obj_b2w[0, 3].item(), -obj_b2w[1, 3].item(), wlh[0], wlh[1], wlh[2], -yaw-0.5*np.pi])
        return obj_boxes

    def _get_obs(self):
        rgbs, semantics, depths = {}, {}, {}
        v2front = self.cam_params['CAM_FRONT']["v2c"]
        for cam_name, params in self.cam_params.items():
            intrinsic, v2c = params['intrinsic'], params['v2c']
            c2front = v2front @ np.linalg.inv(v2c) @ self.cam_rect
            c2w = self.ego @ c2front
            viewpoint = create_cam(intrinsic, c2w)
            with torch.no_grad():
                render_pkg = self.render_fn(viewpoint=viewpoint, prev_viewpoint=None, **self.render_kwargs)
            rgb = (torch.permute(render_pkg['render'].clamp(0, 1), (1,2,0)).detach().cpu().numpy() * 255).astype(np.uint8)
            smt = torch.argmax(render_pkg['feats'], dim=0).detach().cpu().numpy().astype(np.uint8)
            depth = render_pkg['depth'][0].detach().cpu().numpy()
            if (self.data_type == 'waymo' or self.data_type == 'kitti360') and 'BACK' in cam_name:
                rgbs[cam_name] = np.zeros_like(rgb)
                semantics[cam_name] = np.zeros_like(smt)
                depths[cam_name] = np.zeros_like(depth)
            else:
                rgbs[cam_name] = rgb
                semantics[cam_name] = smt
                depths[cam_name] = depth

        return {
                'rgb': rgbs, 
                'semantic': semantics,
                'depth': depths,
                }
    
    def _get_info(self):
        wego_r, wego_t = pose2rt(self.ego)
        cam_poses, _, commands = self.ground_model
        dist = np.sum((cam_poses[:, :3, 3] - self.vt) ** 2, axis=-1)
        nearest_cam_idx = np.argmin(dist)
        command = commands[nearest_cam_idx]
        return {
            'ego_pos'  : wego_t.tolist(),
            'ego_rot'  : wego_r.tolist(),
            'ego_velo' : self.velo,
            'ego_steer': self.steer,
            'accelerate': self.last_accel,
            'steer_rate': self.last_steer_rate,
            'timestamp': self.timestamp,
            'command': command,
            'ego_box': self.ego_box,
            'obj_boxes': self.objs_list,
            'cam_params': self.cam_params,
            # 'ego_verts': verts,
        }
    
    def reset(self, seed=None, options=None):
        self.vr = deepcopy(self.start_vr)
        self.vab = deepcopy(self.start_vab)
        self.velo = deepcopy(self.start_velo)
        self.timestamp = 0

        if self.planner is not None:
            self.render_kwargs['planning'] = self.planner.plan_traj(self.timestamp, self.ego_state)

        observation = self._get_obs()
        info = self._get_info()

        return observation, info
    
    def step(self, action):
        self.timestamp += self.dt
        if self.planner is not None:
            self.render_kwargs['planning'] = self.planner.plan_traj(self.timestamp, self.ego_state)
        steer_rate, acc = action['steer_rate'], action['acc']
        self.last_steer_rate, self.last_accel = steer_rate, acc
        L = self.kinematic['Lr'] + self.kinematic['Lf']
        self.velo += acc * self.dt
        self.steer += steer_rate * self.dt
        theta = self.vr[1]
        # print(theta / np.pi * 180, self.steer / np.pi * 180)
        self.vab[0] = self.vab[0] + self.velo * np.sin(theta) * self.dt
        self.vab[1] = self.vab[1] + self.velo * np.cos(theta) * self.dt
        self.vr[1] = theta + self.velo * np.tan(self.steer) / L * self.dt

        terminated = False
        reward = 0
        verts = (self.ego[:3, :3] @ self.ego_verts.T).T + self.ego[:3, 3]
        verts = torch.from_numpy(verts.astype(np.float32)).cuda()
        
        # 背景碰撞检测
        bg_collision = bg_collision_det(self.points, verts)
        if bg_collision:
            terminated = True
            print('[EVENT] Collision with background')
            reward = -100

        # === vNext: 全局碰撞检测（ego-NPC + NPC-NPC）===
        collision_result = all_collision_det(self.ego_box, self.objs_list)
        
        fg_collision = collision_result['ego_collision']
        npc_collision = collision_result['npc_collision']
        
        if fg_collision:
            terminated = True
            print('[EVENT] Collision ego-NPC')
            reward = -100

        # vNext新增：NPC-NPC碰撞也终止仿真
        if npc_collision:
            terminated = True
            pair = collision_result['collision_pair']
            print(f'[EVENT] NPC collision: {pair[0]}<->{pair[1]}')
            reward = -50  # NPC-NPC碰撞惩罚稍小

        rc, dist = self.route_completion
        if dist > 10:
            terminated=True
            print('[EVENT] Far from trajectory')
            reward = -50
            
        if rc >= 1:
            terminated = True
            print('[EVENT] Complete')
            reward = 1000

        observation = self._get_obs()
        info = self._get_info()
        info['rc'] = rc
        info['collision'] = bg_collision or fg_collision or npc_collision
        info['collision_type'] = collision_result['collision_type']  # vNext: 碰撞类型
        
        return observation, reward, terminated, False, info

