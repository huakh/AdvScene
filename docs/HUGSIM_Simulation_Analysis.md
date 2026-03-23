# HUGSIM 仿真系统分析文档

> 生成日期: 2026-01-29
> 分析目标: 了解仿真输出数据结构、地图接口、控制接口

---

## 一、仿真输出文件结构

以 `outputs/simulation/ltf/adversarial_config_nc167_singlecarback_v313` 为例：

| 文件 | 大小 | 说明 |
|------|------|------|
| `data.pkl` | ~30KB | 仿真轨迹数据（主要数据源） |
| `infos.pkl` | ~22KB | 每帧详细信息（ego状态、相机参数等） |
| `eval.json` | ~3.6KB | 评估指标（碰撞、舒适度、TTC等） |
| `adversarial_stats.json` | ~200B | 对抗控制器统计 |
| `meta.yaml` | ~183B | 仿真元信息 |
| `video.mp4` | ~3.8MB | 仿真视频 |
| `ground.ply` / `scene.ply` | ~11MB/15MB | 点云数据 |
| `obs_pipe` / `plan_pipe` | - | AD模型通信管道 |

---

## 二、数据日志详细结构

### 2.1 data.pkl 结构

```python
# 顶层结构
data = [
    {
        'type': 'closeloop',
        'frames': [...]  # 每帧数据列表
    }
]

# 每帧数据
frame = {
    'time_stamp': float,        # 时间戳（秒）
    'is_key_frame': bool,       # 是否关键帧
    'ego_box': [x, y, z, w, l, h, yaw],  # Ego 7维状态
    'obj_boxes': [[x, y, z, w, l, h, yaw], ...],  # 邻车列表
    'obj_names': ['car', ...],  # 邻车类型
    'planned_traj': {
        'traj': [(x, y, yaw), ...],  # 规划轨迹点
        'timestep': 0.5              # 轨迹时间步长
    },
    'collision': bool,          # 碰撞标志
    'rc': float                 # 路线完成度
}
```

### 2.2 infos.pkl 结构

```python
# 每帧信息
info = {
    'ego_pos': [x, y, z],       # Ego位置
    'ego_rot': [roll, pitch, yaw],  # Ego姿态
    'ego_velo': float,          # 速度
    'ego_steer': float,         # 转向角
    'accelerate': float,        # 加速度
    'steer_rate': float,        # 转向速率
    'timestamp': float,         # 时间戳
    'command': int,             # 导航命令 (0=直行, 1=左转, 2=右转, ...)
    'ego_box': [x, y, z, w, l, h, yaw],
    'obj_boxes': [[x, y, z, w, l, h, yaw], ...],
    'cam_params': {             # 相机参数
        'CAM_FRONT': {...},
        'CAM_BACK': {...},
        ...
    }
}
```

### 2.3 eval.json 结构

```python
{
    'nc': float,    # No Collision (无碰撞率)
    'dac': float,   # Drivable Area Compliance (可行驶区域合规)
    'ttc': float,   # Time-to-Collision
    'c': float,     # Comfort (舒适度)
    'pdms': float,  # 综合驾驶评分
    'rc': float,    # Route Completion (路线完成度)
    'hdscore': float,
    'details': {    # 按时间步的详细指标
        '0.25': {'nc': 1.0, 'dac': 1.0, 'ttc': 1.0, ...},
        '0.5': {...},
        ...
    }
}
```

---

## 三、问题解答

### Q1: 对抗数据日志里是否有邻车历史轨迹、ego状态、碰撞/越界判定？

**✅ 全部都有**

| 数据项 | 位置 | 格式 |
|--------|------|------|
| 邻车历史轨迹 | `data.pkl` / `infos.pkl` 的 `obj_boxes` | `[x, y, z, w, l, h, yaw]` 每帧 |
| Ego 状态 | `infos.pkl` | `ego_pos`, `ego_rot`, `ego_velo`, `ego_steer`, `ego_box` |
| 碰撞判定 | `data.pkl` 的 `collision` | `bool` |
| 越界判定 | `data.pkl` 的 `rc` + `eval.json` 的 `dac` | `float` |

**碰撞检测实现**（`sim/hugsim_env/envs/hug_sim.py`）：
- 背景碰撞: `bg_collision_det()` - 基于3D点云的OBB检测
- 前景碰撞: `fg_collision_det()` - 基于2D多边形交集检测

---

### Q2: 是否能拿到 lane polyline + route lane polyline？

**✅ 可以通过 UnifiedMap API 获取（运行时）**

#### Lane Polyline 获取方式

```python
# sim/utils/plan.py - UnifiedMap 类
from sim.utils.plan import UnifiedMap

# 初始化
unified_map = UnifiedMap(datapath, version, scene_name)

# 获取当前车道
lanes = unified_map.vector_map.get_current_lane(curr_xyzr)
lane = lanes[0]

# 获取中心线
centerline = lane.center.xyzh  # shape: [N, 4] = [x, y, z, heading]
centerline_xy = lane.center.xy  # shape: [N, 2]

# 获取后继车道
next_lanes = list(lane.next_lanes)
```

#### Route Polyline 获取方式

```python
# workdir/adversarial_impl/lane_graph.py - LaneGraph 类
from workdir.adversarial_impl.lane_graph import LaneGraph

lane_graph = LaneGraph(unified_map)

# 最短路径规划
route = lane_graph.shortest_path(start_lane_id, goal_lane_id)

# 获取路径点
waypoints = route.waypoints      # shape: [M, 2]
lane_sequence = route.lane_sequence  # ['lane_1', 'lane_2', ...]
total_length = route.total_length
```

#### 核心数据结构

```python
@dataclass
class LaneNode:
    lane_id: str
    center_xy: np.ndarray       # [N, 2] 中心线点
    length: float
    speed_limit: float
    next_lanes: List[str]       # 后继车道
    prev_lanes: List[str]       # 前驱车道
    left_lane: Optional[str]    # 左侧相邻
    right_lane: Optional[str]   # 右侧相邻

@dataclass
class RoutePlan:
    lane_sequence: List[str]    # 车道ID序列
    waypoints: np.ndarray       # [M, 2] 路径点
    total_length: float
    estimated_time: float
    is_reachable: bool
```

**注意**: 输出文件中不直接保存 lane polyline，需通过 `UnifiedMap` 运行时获取。需要在配置中设置 `cfg.scenario.load_HD_map = True`。

---

### Q3: 控制接口是"轨迹跟踪"还是"直接控制"？

**✅ 轨迹跟踪 → ILQR转换 → 直接控制**

#### Ego 控制流程

```
AD模型 → plan_traj (轨迹点) → ILQR求解器 → (acc, steer_rate) → 自行车模型积分
```

**Step 1: AD模型输出轨迹**
```python
# closed_loop.py
with open(plan_pipe, "rb") as pipe:
    plan_traj = pickle.loads(pipe.read())  # shape: [T, 2] = [x, y]
```

**Step 2: ILQR轨迹跟踪**
```python
# sim/ilqr/lqr.py
def plan2control(plan_traj, init_state):
    solutions = lqr.solve(current_state, plan_traj)
    accel_cmd = solutions[-1].input_trajectory[0, 0]
    steering_rate_cmd = solutions[-1].input_trajectory[0, 1]
    return accel_cmd, steering_rate_cmd
```

**Step 3: 运动学积分**
```python
# sim/hugsim_env/envs/hug_sim.py - step()
self.velo += acc * self.dt
self.steer += steer_rate * self.dt
self.vab[0] = self.vab[0] + self.velo * np.sin(theta) * self.dt
self.vab[1] = self.vab[1] + self.velo * np.cos(theta) * self.dt
self.vr[1] = theta + self.velo * np.tan(self.steer) / L * self.dt
```

#### NPC 控制器类型

| 控制器 | 控制方式 | 说明 |
|--------|----------|------|
| `IDM` | 路径跟踪 + 跟车模型 | 返回 `[x, y, yaw, v]` |
| `AttackPlanner` | SplinePlanner 轨迹采样 | 对抗行为生成 |
| `ConstantPlanner` | 恒速直行 | 运动学积分 |
| `UnicyclePlanner` | 预录轨迹回放 | 从 `.pth` 加载 |

**NPC控制接口**: 状态级别（直接输出 `[x, y, yaw, v]`），由 `planner.plan_traj()` 统一调度。

---

## 四、关键代码文件

| 文件 | 功能 |
|------|------|
| `closed_loop.py` | 仿真主循环、数据保存 |
| `sim/hugsim_env/envs/hug_sim.py` | 仿真环境、运动学、碰撞检测 |
| `sim/utils/plan.py` | NPC调度、UnifiedMap |
| `sim/utils/agent_controller.py` | NPC控制器实现 |
| `sim/ilqr/lqr.py` | ILQR轨迹跟踪器 |
| `sim/utils/score_calculator.py` | 评估指标计算 |
| `workdir/adversarial_impl/lane_graph.py` | 车道图导航 |

---

## 五、总结表

| 问题 | 答案 | 数据来源 |
|------|------|----------|
| 邻车历史轨迹 | ✅ 有 | `data.pkl`, `infos.pkl` 的 `obj_boxes` |
| Ego 状态 | ✅ 有 | `infos.pkl` 的 `ego_pos/rot/velo/steer/box` |
| 碰撞/越界判定 | ✅ 有 | `data.pkl` 的 `collision`, `rc`; `eval.json` |
| Lane Polyline | ✅ 运行时可获取 | `UnifiedMap.vector_map.get_current_lane()` |
| Route Polyline | ✅ 运行时可获取 | `LaneGraph.shortest_path()` |
| 控制接口 | 轨迹跟踪 + ILQR→直控 | Ego: ILQR; NPC: 状态级控制 |

---

## 六、坐标系约定

### HUGSIM 本地坐标系 (a, b)
- **a**: 横向（lateral），右为正
- **b**: 纵向（longitudinal），前为正
- **yaw**: 航向角，从 b 轴逆时针为正

### 运动学更新
```python
a -= v * sin(yaw) * dt
b += v * cos(yaw) * dt
```

### 坐标转换
```python
# 本地 → 世界
alpha = arctan2(a, b)
beta = ego_start_yaw - alpha
dist = sqrt(a² + b²)
world_x = dist * cos(beta) + ego_start_pos[0]
world_y = dist * sin(beta) + ego_start_pos[1]
```
