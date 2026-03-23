#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_adversarial.py - 对抗驾驶行为测试入口点 (vNext)

基于: closed_loop.py
核心功能:
    1. Monkey Patch 替换 HUGSimEnv 和 planner 为对抗版本
    2. 集成 OptimizedAdversarialController (基于 SplinePlanner)
    3. 保存对抗控制器统计信息和仿真日志
    4. 与 HUGSIM 完全耦合的闭环仿真测试

设计原则:
    - 所有代码在 workdir/adversarial_impl 下，不修改 HUGSIM 原始文件
    - 使用运动学约束避免闪现问题
    - 支持静态障碍物检测和道路边界约束
"""

import sys
import os
import subprocess
from datetime import datetime

# v8.18: 禁用输出缓冲，确保终端实时显示
os.environ['PYTHONUNBUFFERED'] = '1'

# v13.0: 解决NUMEXPR_MAX_THREADS警告
# numexpr库会检查线程数限制，设置一个合理的值避免警告
os.environ['NUMEXPR_MAX_THREADS'] = '128'
os.environ['NUMEXPR_NUM_THREADS'] = '8'

# ===== 关键：设置 Python 路径 =====
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ===== 先导入标准库和轻量模块 =====
import gymnasium
import hugsim_env  # 触发原始环境注册
from argparse import ArgumentParser
from sim.utils.sim_utils import traj2control, traj_transform_to_global
import pickle
import json
import yaml
from sim.utils.launch_ad import launch, check_alive
from omegaconf import OmegaConf
import open3d as o3d
from sim.utils.score_calculator import hugsim_evaluate
import numpy as np
from moviepy import ImageSequenceClip


def get_git_commit(path):
    """获取git commit hash"""
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except:
        return "unknown"


def save_version_info(output, dt=0.2):
    """保存版本信息 (vNext)"""
    info = {
        "hugsim_commit": get_git_commit(project_root),
        "adversarial_impl_version": "vNext",
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "dt": dt,
        "fps": 1.0 / dt if dt > 0 else 5.0,
        "architecture": {
            "controller": "OptimizedAdversarialController",
            "trajectory": "SplinePlanner based sampling",
            "safety": "GlobalSafetyShield + GlobalHardConstraintGuard",
            "kinematics": "Strict HUGSIM kinematic constraints"
        },
        "design_principles": {
            "no_direct_position_modification": "所有位置更新通过运动学公式",
            "hard_boundary_constraints": "道路边界和静态障碍作为硬约束",
            "layered_safety": "规划层软约束 + 执行层硬约束"
        }
    }
    
    version_path = os.path.join(output, 'version_info.json')
    with open(version_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    
    # v16.0: 减少打印
    return info


def apply_monkey_patch():
    """在创建环境前应用 Monkey Patch"""
    from workdir.adversarial_impl import plan_adversarial
    from workdir.adversarial_impl import hug_sim_adversarial
    
    # 替换 HUGSimEnv
    import hugsim_env.envs.hug_sim
    hugsim_env.envs.hug_sim.HUGSimEnv = hug_sim_adversarial.HUGSimEnv
    
    import hugsim_env.envs
    hugsim_env.envs.HUGSimEnv = hug_sim_adversarial.HUGSimEnv
    
    # 替换 planner
    import sim.utils.plan
    sim.utils.plan.planner = plan_adversarial.planner
    sim.utils.plan.UnifiedMap = plan_adversarial.UnifiedMap
    
    print("[Adversarial] Monkey patch applied (OptimizedAdversarialController)", flush=True)


def to_video(observations, output_path):
    """将观测序列转换为视频"""
    frames = []
    for obs in observations:
        row1 = np.concatenate([obs['CAM_FRONT_LEFT'], obs['CAM_FRONT'], obs['CAM_FRONT_RIGHT']], axis=1)
        row2 = np.concatenate([obs['CAM_BACK_RIGHT'], obs['CAM_BACK'], obs['CAM_BACK_LEFT']], axis=1)
        frame = np.concatenate([row1, row2], axis=0)
        frames.append(frame)
    clip = ImageSequenceClip(frames, fps=4)
    clip.write_videofile(output_path)


def save_adversarial_stats(env, output, dt=0.2):
    """
    保存对抗控制器的统计信息 v3.0
    支持新的 AdversarialController 和 OptimizedAdversarialController 模块化架构
    """
    # vNext: AdversarialController 是 OptimizedAdversarialController 的别名
    from workdir.adversarial_impl import AdversarialController, OptimizedAdversarialController
    
    unwrapped_env = env.unwrapped
    if hasattr(unwrapped_env, 'planner') and unwrapped_env.planner is not None:
        controller_stats = {}
        
        video_fps = 1.0 / dt if dt > 0 else 5.0
        
        for agent_id, controller in unwrapped_env.planner.controller.items():
            if isinstance(controller, (AdversarialController, OptimizedAdversarialController)):
                # v2.0: 获取统计信息
                if hasattr(controller, 'get_statistics'):
                    stats = controller.get_statistics()
                    serializable_stats = _make_serializable(stats)
                    controller_stats[agent_id] = serializable_stats
        
        # 保存adversarial_stats.json
        if controller_stats:
            stats_path = os.path.join(output, 'adversarial_stats.json')
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump(controller_stats, f, indent=2, ensure_ascii=False, default=str)
            # v16.0: 减少打印，只输出摘要
            print(f"[Stats] {len(controller_stats)} adversarial controllers")
        
        # v2.0: 保存meta.yaml
        meta_path = os.path.join(output, 'meta.yaml')
        meta_data = {
            "adversarial_controllers": list(controller_stats.keys()),
            "video_fps": video_fps,
            "dt": dt,
            "total_controllers": len(controller_stats),
            "code_version": "v2.0",
            "architecture": "modular (PositionAnalyzer -> BehaviorSelector -> TrajectoryGenerator)"
        }
        with open(meta_path, 'w', encoding='utf-8') as f:
            yaml.dump(meta_data, f, default_flow_style=False, allow_unicode=True)
        # v16.0: 减少打印
        
        return controller_stats
    return None


def _make_serializable(obj):
    """递归将对象转换为可JSON序列化的格式"""
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    elif hasattr(obj, 'item'):
        return obj.item()
    elif isinstance(obj, dict):
        return {str(k): _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(item) for item in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    else:
        return str(obj)


def wait_for_ad_ready(output, timeout=300):
    """
    等待 AD 客户端就绪
    通过检查 output.txt 中是否包含 'Ready for recieving' 来判断
    """
    import time
    output_txt = os.path.join(output, 'output.txt')
    start = time.time()
    print(f"[Wait] AD client (timeout={timeout}s)...", flush=True)
    
    while time.time() - start < timeout:
        if os.path.exists(output_txt):
            try:
                with open(output_txt, 'r') as f:
                    content = f.read()
                    if 'Ready for recieving' in content:
                        elapsed = time.time() - start
                        print(f"[Ready] AD client ready ({elapsed:.1f}s)", flush=True)
                        # 额外等待2秒
                        time.sleep(2)
                        return True
            except:
                pass
        time.sleep(1)
        # v16.0: 减少等待时的打印频率（每30秒）
        elapsed = time.time() - start
        if int(elapsed) % 30 == 0 and int(elapsed) > 0:
            print(f"[Wait] AD client... {elapsed:.0f}s", flush=True)
    
    print(f"[WARN] AD client timeout after {timeout}s", flush=True)
    return False


def _infer_termination_reason(last_info, cnt, max_steps, last_plan_traj):
    """根据循环退出条件推断终止原因（按安全关键性排序）"""
    if last_plan_traj is None:
        return 'ad_crash'
    if last_info is None:
        return 'unknown'
    if last_info.get('collision', False):
        return 'collision'
    rc = last_info.get('rc', 0)
    if rc >= 1:
        return 'route_complete'
    if cnt > max_steps:
        return 'max_steps'
    return 'off_route'


# ---- Audit: IAG 阈值常量 ----
_IAG_TAU_L2 = 0.5
_IAG_TAU_L4_PP = 0.5


def _build_npc_audit(env, total_sim_steps, dt, max_steps, termination_reason):
    """
    从 env 中收集 L2/L3/L4 审计数据，构建 npc_audit 字典。
    返回可直接 merge 到 eval results 的字典。
    """
    from workdir.adversarial_impl import AdversarialController
    from workdir.adversarial_impl.optimized_adversarial_controller import OptimizedAdversarialController

    unwrapped = env.unwrapped
    if not (hasattr(unwrapped, 'planner') and unwrapped.planner is not None):
        return {}

    plan = unwrapped.planner
    l4_data = plan.get_l4_audit_data() if hasattr(plan, 'get_l4_audit_data') else {}

    per_agent = {}
    for agent_id, controller in plan.controller.items():
        if not isinstance(controller, (AdversarialController, OptimizedAdversarialController)):
            continue
        if not hasattr(controller, 'get_statistics'):
            continue

        stats = controller.get_statistics()
        active_steps = stats.get('total_steps', 0)
        n = max(active_steps, 1)

        l2 = stats.get('L2_sat', {})
        l3 = stats.get('L3_guard', {})
        agent_l4 = l4_data.get(agent_id, {})
        l4s = agent_l4.get('L4_shield', {'any': 0, 'ratio': 0, 'by_type': {}, 'by_type_ratio': {}})
        l4p = agent_l4.get('L4_postprocess', {'any': 0, 'ratio': 0, 'by_type': {}, 'by_type_ratio': {}})

        l3_any = l3.get('any', 0)
        l4s_any = l4s.get('any', 0)
        l2_ratio = l2.get('ratio', 0)
        l4p_ratio = l4p.get('ratio', 0)

        iag_strict = (l3_any > 0) or (l4s_any > 0)
        iag_extended = iag_strict or (l2_ratio > _IAG_TAU_L2) or (l4p_ratio > _IAG_TAU_L4_PP)

        per_agent[agent_id] = {
            'active_steps': active_steps,
            'total_sim_steps': total_sim_steps,
            'ratio_denominator': 'active_steps',
            'L2_sat': l2,
            'L3_guard': l3,
            'L4_shield': l4s,
            'L4_postprocess': l4p,
            'iag_invalid_strict': iag_strict,
            'iag_invalid_extended': iag_extended,
        }

    any_strict = any(a.get('iag_invalid_strict', False) for a in per_agent.values())
    any_extended = any(a.get('iag_invalid_extended', False) for a in per_agent.values())

    return {
        'episode_meta': {
            'dt': dt,
            'total_sim_steps': total_sim_steps,
            'horizon_sec_actual': round(total_sim_steps * dt, 4),
            'expected_horizon_sec': 15.0,
            'termination_reason': termination_reason,
            'max_steps_limit': max_steps,
        },
        'audit_config': {
            'L2_comparison_space': 'control(yaw_change, v_change, speed)',
            'L3_L4_comparison_space': 'proposal_state(a, b, yaw, v)',
            'epsilon': {'pos_m': 0.01, 'yaw_rad': 0.001, 'v_mps': 0.01},
            'iag_threshold': {'tau_L2': _IAG_TAU_L2, 'tau_L4_pp': _IAG_TAU_L4_PP},
        },
        'npc_audit': {
            'per_agent': per_agent,
            'episode_summary': {
                'iag_invalid_strict': any_strict,
                'iag_invalid_extended': any_extended,
                'total_adversarial_agents': len(per_agent),
                'agents_with_L3_override': sum(
                    1 for a in per_agent.values() if a['L3_guard'].get('any', 0) > 0
                ),
                'agents_with_L4_shield_override': sum(
                    1 for a in per_agent.values() if a['L4_shield'].get('any', 0) > 0
                ),
            },
        },
    }


def _open_pipe_with_timeout(pipe_path, mode, timeout=60, ad_process=None):
    """非阻塞方式打开 named pipe，防止 AD 崩溃后死锁。

    named pipe 的 open() 会阻塞到对端也打开。如果 AD 客户端已崩溃，
    open() 将永远阻塞。这里用线程 + 超时来检测这种情况。
    """
    import threading

    result = [None]
    error = [None]

    def _open():
        try:
            result[0] = open(pipe_path, mode)
        except Exception as e:
            error[0] = e

    t = threading.Thread(target=_open, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if t.is_alive():
        if ad_process is not None and ad_process.poll() is not None:
            raise RuntimeError(
                f"AD 客户端已退出 (rc={ad_process.returncode}), pipe 打开超时"
            )
        raise TimeoutError(f"打开 pipe {pipe_path} 超时 ({timeout}s)")

    if error[0] is not None:
        raise error[0]
    return result[0]


def create_gym_env(cfg, output, wait_for_ad=True, max_steps=400,
                   skip_video=False, ad_process=None):
    """创建并运行仿真环境 (与原始 closed_loop.py 相同的流程)

    Args:
        cfg: 配置对象
        output: 输出目录
        wait_for_ad: 是否等待AD客户端
        max_steps: 最大仿真步数（默认400）
        skip_video: 是否跳过视频生成（默认False）
        ad_process: AD 客户端 Popen 句柄（用于检测崩溃）
    """

    # 获取dt用于版本信息
    dt = cfg.kinematic.dt if hasattr(cfg, 'kinematic') and hasattr(cfg.kinematic, 'dt') else 0.2

    # 直接创建环境
    env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output)
    save_version_info(output, dt)

    observations_save, infos_save = [], []
    obs, info = env.reset()
    done = False
    cnt = 0
    save_data = {'type': 'closeloop', 'frames': []}

    obs_pipe = os.path.join(output, 'obs_pipe')
    plan_pipe = os.path.join(output, 'plan_pipe')
    if not os.path.exists(obs_pipe):
        os.mkfifo(obs_pipe)
    if not os.path.exists(plan_pipe):
        os.mkfifo(plan_pipe)

    # 关键修复: 等待 AD 客户端就绪后再开始管道通信
    if wait_for_ad:
        if not wait_for_ad_ready(output, timeout=300):
            print("[ERROR] AD client not ready")
            return None

    print('[Ready] Simulation starting...', flush=True)

    obs, info = None, None
    while not done:
        if obs is None or info is None:
            obs, info = env.reset()
        observations_save.append(obs['rgb'])
        infos_save.append(info)

        # v16.0: 减少打印，只在关键帧打印进度
        if cnt % 20 == 0:
            print(f"[Step {cnt}] ego={info['ego_pos'][:2]}", flush=True)

        # 检测 AD 客户端是否存活
        if ad_process is not None and ad_process.poll() is not None:
            print(f"[ERROR] AD crashed before pipe (rc={ad_process.returncode})", flush=True)
            plan_traj = None
            done = True
            break

        pipe_w = _open_pipe_with_timeout(obs_pipe, "wb", timeout=30, ad_process=ad_process)
        try:
            pipe_w.write(pickle.dumps((obs, info), protocol=3))
        finally:
            pipe_w.close()

        pipe_r = _open_pipe_with_timeout(plan_pipe, "rb", timeout=60, ad_process=ad_process)
        try:
            plan_traj = pickle.loads(pipe_r.read())
        finally:
            pipe_r.close()

        if plan_traj is not None:
            acc, steer_rate = traj2control(plan_traj, info)
            action = {'acc': acc, 'steer_rate': steer_rate}
            obs, reward, terminated, truncated, info = env.step(action)
            cnt += 1
            done = terminated or truncated or cnt > max_steps

            # 保存轨迹数据（仅在 plan_traj 有效时）
            imu_plan_traj = plan_traj[:, [1, 0]]
            imu_plan_traj[:, 1] *= -1
            global_traj = traj_transform_to_global(imu_plan_traj, info['ego_box'])
            save_data['frames'].append({
                'time_stamp': info['timestamp'],
                'is_key_frame': True,
                'ego_box': info['ego_box'],
                'obj_boxes': info['obj_boxes'],
                'obj_names': ['car' for _ in info['obj_boxes']],
                'planned_traj': {
                    'traj': global_traj,
                    'timestep': 0.5
                },
                'collision': info['collision'],
                'rc': info['rc']
            })
        else:
            print("[ERROR] AD crashed", flush=True)
            done = True

    # Audit: 推断终止原因
    termination_reason = _infer_termination_reason(
        info, cnt, max_steps, plan_traj
    )

    try:
        pipe_done = _open_pipe_with_timeout(obs_pipe, "wb", timeout=10, ad_process=ad_process)
        try:
            pipe_done.write(pickle.dumps('Done', protocol=3))
        finally:
            pipe_done.close()
    except (TimeoutError, RuntimeError, OSError):
        print("[WARN] 发送 Done 信号失败 (AD 可能已退出)", flush=True)

    # v6.0: 保存对抗控制器统计和日志
    save_adversarial_stats(env, output, dt)

    with open(os.path.join(output, 'data.pkl'), 'wb') as wf:
        pickle.dump([save_data], wf)
    
    # v26.0: 支持跳过视频生成以加速仿真
    if not skip_video:
        to_video(observations_save, os.path.join(output, 'video.mp4'))
    else:
        print("[INFO] 跳过视频生成 (--skip_video)", flush=True)
        
    with open(os.path.join(output, 'infos.pkl'), 'wb') as wf:
        pickle.dump(infos_save, wf)
    
    ground_xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(output, 'ground.ply')).points)
    scene_xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(output, 'scene.ply')).points)
    results = hugsim_evaluate([save_data], ground_xyz, scene_xyz)

    # Audit: 合并 episode_meta + npc_audit 到 eval results
    npc_audit = _build_npc_audit(env, cnt, dt, max_steps, termination_reason)
    results.update(npc_audit)

    with open(os.path.join(output, 'eval.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n[Done] Steps: {cnt}, Output: {output}", flush=True)
    
    return env


if __name__ == "__main__":
    parser = ArgumentParser(description="Adversarial Driving Behavior Testing (v6.2)")
    parser.add_argument("--scenario_path", type=str, required=True)
    parser.add_argument("--base_path", type=str, required=True)
    parser.add_argument("--camera_path", type=str, required=True)
    parser.add_argument("--kinematic_path", type=str, required=True)
    parser.add_argument('--ad', default="uniad")
    parser.add_argument('--ad_cuda', default="1")
    parser.add_argument('--output_name', type=str, default=None, 
                        help="自定义输出目录名称，默认使用YAML文件名")
    parser.add_argument('--max_steps', type=int, default=400,
                        help="最大仿真步数，默认400步")
    parser.add_argument('--skip_video', action='store_true',
                        help="跳过视频生成以加速仿真")
    args = parser.parse_args()

    scenario_config = OmegaConf.load(args.scenario_path)
    base_config = OmegaConf.load(args.base_path)
    camera_config = OmegaConf.load(args.camera_path)
    kinematic_config = OmegaConf.load(args.kinematic_path)
    cfg = OmegaConf.merge(
        {"scenario": scenario_config},
        {"base": base_config},
        {"camera": camera_config},
        {"kinematic": kinematic_config}
    )
    cfg.base.output_dir = os.path.join(cfg.base.output_dir, args.ad)

    model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
    model_config = OmegaConf.load(os.path.join(model_path, 'cfg.yaml'))
    cfg.update(model_config)
    
    # 修复：覆盖场景配置中的 model_path 为本地路径
    cfg.model_path = model_path
    
    # 修复：使用YAML文件名作为输出目录名称
    if args.output_name:
        output_name = args.output_name
    else:
        # 默认使用YAML文件名（不含扩展名）
        output_name = os.path.splitext(os.path.basename(args.scenario_path))[0]
    output = os.path.join(cfg.base.output_dir, output_name)
    os.makedirs(output, exist_ok=True)

    # ===== 在创建环境前应用 Monkey Patch =====
    apply_monkey_patch()

    if args.ad == 'uniad':
        ad_path = cfg.base.uniad_path
    elif args.ad == 'vad':
        ad_path = cfg.base.vad_path
    elif args.ad == 'ltf':
        ad_path = cfg.base.ltf_path
    else:
        raise NotImplementedError
    
    process = launch(ad_path, args.ad_cuda, output)
    try:
        create_gym_env(cfg, output, max_steps=args.max_steps,
                       skip_video=args.skip_video, ad_process=process)
        check_alive(process)
    except Exception as e:
        import traceback
        traceback.print_exc()
        process.kill()
