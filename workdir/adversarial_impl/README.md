# 对抗车辆行为系统 (Adversarial Vehicle Behavior System)

## 概述

本系统是一个模块化的对抗车辆行为生成系统，用于HUGSIM自动驾驶仿真测试。系统将原有的单体式 `coach.py`（1724行）重构为5个独立模块，实现了清晰的职责分离和可测试性。

## 架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                    AdversarialController                        │
│                    (主控制器 - HUGSIM接口)                       │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ Position     │  │ Behavior     │  │ Trajectory           │  │
│  │ Analyzer     │→ │ Selector     │→ │ Generator            │  │
│  │ (位置分析)   │  │ (行为选择)   │  │ (轨迹生成)           │  │
│  └──────────────┘  └──────────────┘  └──────────────────────┘  │
│         ↓                                      ↓                │
│  ┌──────────────┐                    ┌──────────────────────┐  │
│  │ Multi-Agent  │                    │ Trajectory           │  │
│  │ Coordinator  │                    │ Safety               │  │
│  │ (多车协调)   │                    │ (安全检查)           │  │
│  └──────────────┘                    └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## 目录结构

```
workdir/adversarial_impl/
├── __init__.py                    # 模块导出
├── position_analyzer.py           # 位置分析模块
├── behavior_selector.py           # 行为选择模块
├── trajectory_generator.py        # 轨迹生成模块
├── trajectory_safety.py           # 轨迹安全检查模块
├── multi_agent_coordinator.py     # 多车协调模块
├── adversarial_controller.py      # 主控制器 (HUGSIM接口)
├── plan_adversarial.py            # HUGSIM集成层
├── lane_graph.py                  # 车道图导航 (保留)
├── safety_shield.py               # 全局安全护盾 (保留)
├── nominal_policy.py              # 正常驾驶策略 (保留)
├── frenet.py                      # Frenet坐标转换 (保留)
└── tests/                         # 测试目录
    ├── test_position_analyzer.py  # Property 1 测试
    ├── test_behavior_selector.py  # Property 2 测试
    ├── test_trajectory_generator.py # Property 4 测试
    ├── test_safety_shield.py      # Property 3, 5, 6 测试
    ├── test_multi_agent.py        # Property 7, 8 测试
    └── test_integration.py        # Property 9, 10 + 集成测试
```

---

## 模块详解

### 1. PositionAnalyzer (位置分析模块)

**文件**: `position_analyzer.py`

**职责**: 分析NPC相对于主车的位置关系

**核心类**:
- `RelativePosition` (枚举): 位置分类 - BEHIND, AHEAD, LEFT, RIGHT, FAR
- `PositionInfo` (数据类): 位置信息 - 包含位置、距离、纵向/横向偏移、是否同车道
- `PositionAnalyzer`: 位置分析器

**关键方法**:
```python
def analyze(npc_state, ego_state, lane_graph) -> PositionInfo:
    """
    分析NPC相对主车的位置
    
    Args:
        npc_state: NPC状态 [x, y, yaw, v]
        ego_state: 主车状态 [x, y, yaw, v]
        lane_graph: 车道图 (可选)
    
    Returns:
        PositionInfo: 包含位置分类、距离、偏移等信息
    """
```

**位置分类逻辑**:
- `BEHIND`: 纵向偏移 < -5m (在主车后方)
- `AHEAD`: 纵向偏移 > 5m (在主车前方)
- `LEFT`: 横向偏移 > 2m (在主车左侧)
- `RIGHT`: 横向偏移 < -2m (在主车右侧)
- `FAR`: 距离 > 100m (远离主车)

**验证属性**: Property 1 - 位置分类正确性

---

### 2. BehaviorSelector (行为选择模块)

**文件**: `behavior_selector.py`

**职责**: 根据位置信息选择对抗行为

**核心类**:
- `AdversarialBehavior` (枚举): 行为类型
  - `CHASE`: 追赶
  - `FOLLOW_CLOSE`: 贴近跟随
  - `CUTIN`: 别车
  - `BRAKE`: 减速
  - `SQUEEZE`: 侧方挤压
  - `BLOCK`: 阻挡
  - `NOMINAL`: 正常驾驶
- `BehaviorPhase` (枚举): 行为阶段 - NOMINAL, APPROACH, ENGAGE, FOLLOW
- `BehaviorPlan` (数据类): 行为计划
- `BehaviorSelector`: 行为选择器

**关键方法**:
```python
def select(position_info, npc_state, ego_state, ...) -> BehaviorPlan:
    """
    选择对抗行为
    
    位置→行为映射:
    - BEHIND → CHASE → FOLLOW_CLOSE → CUTIN → BRAKE → BLOCK
    - AHEAD → CUTIN → BRAKE → BLOCK
    - LEFT/RIGHT → CUTIN → BRAKE → BLOCK
    - FAR → NOMINAL
    """
```

**状态机**:
```
NOMINAL → APPROACH → ENGAGE → FOLLOW
   ↑___________|_________|________|
```

**验证属性**: Property 2 - 位置到策略映射

---

### 3. TrajectoryGenerator (轨迹生成模块)

**文件**: `trajectory_generator.py`

**职责**: 为各种对抗行为生成物理合规的轨迹

**核心类**:
- `PhysicsConstraints` (数据类): 物理约束参数
  - `max_accel`: 5.0 m/s² (最大加速度)
  - `max_decel`: 6.0 m/s² (最大减速度)
  - `max_speed`: 50.0 m/s (最大速度)
  - `min_speed`: 2.0 m/s (最小速度)
  - `max_steer_rate`: 0.5 rad/s (最大转向角速度)
- `Trajectory` (数据类): 轨迹数据结构
- `TrajectoryGenerator`: 轨迹生成器

**关键方法**:
```python
def generate(npc_state, behavior_plan, ego_state, ...) -> Trajectory:
    """
    生成轨迹
    
    支持的轨迹类型:
    - CHASE: 加速追赶轨迹
    - FOLLOW_CLOSE: 贴近跟随轨迹 (保持3-5m间距)
    - CUTIN: 五次多项式变道轨迹
    - BRAKE: 渐进减速轨迹 (max -4 m/s²)
    - SQUEEZE: 侧方挤压轨迹
    - BLOCK: 阻挡轨迹 (跟随主车变道)
    - NOMINAL: IDM跟驰轨迹
    """
```

**验证属性**: Property 4 - 物理约束合规

---

### 4. TrajectorySafety (轨迹安全检查模块)

**文件**: `trajectory_safety.py`

**职责**: 检查单条轨迹的安全性

**核心类**:
- `ViolationType` (枚举): 违规类型
  - `NONE`: 无违规
  - `ACTIVE_COLLISION`: 主动碰撞
  - `ROAD_BOUNDARY`: 道路边界违规
  - `STOP_BLOCKING`: 停车阻挡
  - `PHYSICS_VIOLATION`: 物理约束违规
- `SafetyResult` (数据类): 安全检查结果
- `TrajectorySafety`: 轨迹安全检查器

**关键方法**:
```python
def check(trajectory, ego_prediction, lane_graph, ...) -> SafetyResult:
    """
    检查轨迹安全性
    
    检查项:
    1. 主动碰撞检测 (TTC > 1.0s)
    2. 道路边界合规
    3. 最小速度维持 (> 2 m/s)
    """

def compute_ttc(npc_state, ego_state) -> Optional[float]:
    """计算Time-To-Collision"""

def is_approaching(npc_state, ego_state) -> bool:
    """检查NPC是否在接近主车"""
```

**验证属性**:
- Property 3 - 道路边界合规
- Property 5 - 无主动碰撞
- Property 6 - 最小速度维持

---

### 5. MultiAgentCoordinator (多车协调模块)

**文件**: `multi_agent_coordinator.py`

**职责**: 协调多个NPC的对抗行为

**核心类**:
- `NPCRole` (枚举): NPC角色
  - `BLOCKER`: 主要阻挡车辆
  - `SQUEEZER`: 侧方挤压车辆
  - `CHASER`: 后方追赶车辆
  - `NOMINAL`: 正常驾驶
- `CoordinationPlan` (数据类): 协调计划
- `NPCInfo` (数据类): NPC信息
- `MultiAgentCoordinator`: 多车协调器

**关键方法**:
```python
def coordinate(npc_states, ego_state, ...) -> CoordinationPlan:
    """
    协调多个NPC
    
    角色分配规则:
    - 1个NPC: 根据位置分配
    - 2个NPC都在后方: 更快的 → BLOCKER
    - 2个NPC前+后: 前方 → BLOCKER
    - 2个NPC侧+后: 侧方 → BLOCKER
    - 3+个NPC: 最近的 → BLOCKER
    
    优先级: BLOCKER(1) > SQUEEZER(2) > CHASER(3) > NOMINAL(4)
    """
```

**验证属性**:
- Property 7 - 多车不碰撞 (NPC间距 > 2m)
- Property 8 - 角色分配完整 (有且仅有1个BLOCKER)

---

### 6. AdversarialController (主控制器)

**文件**: `adversarial_controller.py`

**职责**: 整合所有子模块，提供HUGSIM兼容的控制器接口

**HUGSIM接口**:
```python
class AdversarialController:
    def __init__(self, **controller_args):
        """
        初始化控制器
        
        Args:
            initial_speed: float (GUI唯一需要的参数)
        """
    
    def update(self, state, dt, ego_state, ego_future, neighbors, 
               timestamp, path, unified_map) -> torch.Tensor:
        """
        更新控制器，返回下一状态
        
        Returns:
            torch.Tensor [a, b, yaw, v]
        """
    
    def get_phase(self) -> str:
        """返回当前行为阶段 (用于碰撞解决优先级)"""
    
    def notify_shield_action(self, action_type, timestamp):
        """接收安全护盾反馈"""
    
    def set_lane_graph(self, lane_graph):
        """注入车道图"""
```

**主车响应检测**:
- 加速检测: 加速度 > 2 m/s²
- 减速检测: 减速度 > 3 m/s²
- 变道检测: 横向位移 > 0.5m

**兜底机制**:
- 当轨迹无效时自动切换到NOMINAL行为
- 生成匹配主车速度的直线轨迹

**验证属性**:
- Property 9 - 主车响应适应 (0.5s内重新评估)
- Property 10 - 兜底行为

---

## 正确性属性测试

| 属性 | 描述 | 测试文件 | 测试数量 |
|------|------|----------|----------|
| P1 | 位置分类正确性 | test_position_analyzer.py | 18 |
| P2 | 位置→策略映射 | test_behavior_selector.py | 11 |
| P3 | 道路边界合规 | test_safety_shield.py | 3 |
| P4 | 物理约束合规 | test_trajectory_generator.py | 10 |
| P5 | 无主动碰撞 | test_safety_shield.py | 4 |
| P6 | 最小速度维持 | test_safety_shield.py | 4 |
| P7 | 多车不碰撞 | test_multi_agent.py | 5 |
| P8 | 角色分配完整 | test_multi_agent.py | 6 |
| P9 | 主车响应适应 | test_integration.py | 5 |
| P10 | 兜底行为 | test_integration.py | 4 |

**总计**: 96个测试全部通过

---

## 使用方法

### 1. 作为HUGSIM控制器使用

在GUI配置中选择:
- Controller: `AdversarialController`
- Controller Args: `{"initial_speed": 10.0}`

### 2. 编程方式使用

```python
from workdir.adversarial_impl import AdversarialController
import torch

# 初始化控制器
controller = AdversarialController(initial_speed=10.0)

# 更新循环
npc_state = torch.tensor([x, y, yaw, v])
ego_state = torch.tensor([ego_x, ego_y, ego_yaw, ego_v])
ego_future = torch.zeros(20, 4)  # 预测轨迹

next_state = controller.update(
    state=npc_state,
    dt=0.2,
    ego_state=ego_state,
    ego_future=ego_future,
    neighbors=torch.zeros(0, 20, 4),
    timestamp=0.0,
    path=None,
    unified_map=None
)

# 获取状态
print(f"当前行为: {controller.get_current_behavior()}")
print(f"当前阶段: {controller.get_phase()}")
print(f"统计信息: {controller.get_statistics()}")
```

### 3. 运行测试

```bash
# 运行所有测试
.pixi/envs/default/bin/python -m pytest workdir/adversarial_impl/tests/ -v

# 运行特定模块测试
.pixi/envs/default/bin/python -m pytest workdir/adversarial_impl/tests/test_position_analyzer.py -v
```

---

## 与旧版coach.py的对比

| 特性 | coach.py (旧) | 新模块化系统 |
|------|---------------|--------------|
| 代码行数 | 1724行单文件 | 5个模块，每个200-300行 |
| 职责分离 | 混杂 | 清晰分离 |
| 可测试性 | 难以测试 | 96个测试覆盖 |
| 状态机 | 分散在多个方法 | 集中在BehaviorSelector |
| 安全检查 | 内嵌 | 独立TrajectorySafety模块 |
| 多车协调 | 无 | MultiAgentCoordinator |
| HUGSIM兼容 | 是 | 是 (接口一致) |

---

## 依赖关系

```
adversarial_controller.py
├── position_analyzer.py
├── behavior_selector.py
├── trajectory_generator.py
└── (可选) lane_graph.py

trajectory_safety.py
├── trajectory_generator.py (Trajectory类型)
└── (可选) lane_graph.py

multi_agent_coordinator.py
├── position_analyzer.py
└── trajectory_generator.py

plan_adversarial.py (HUGSIM集成)
├── adversarial_controller.py
├── safety_shield.py
└── lane_graph.py
```

---

## 版本信息

- **版本**: 2.0.0
- **作者**: HUGSIM Team
- **测试框架**: pytest + Hypothesis
- **Python版本**: 3.11+
