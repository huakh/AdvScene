# -*- coding: utf-8 -*-
"""
simulation_analyzer.py - LLM1 闭环仿真结果分析器

对闭环仿真结果进行分析，与 log_replay 基线对比，
输出参数化的改进建议供 LLM0 在下一轮迭代中使用。

用法:
    from workdir.llm_scenario_selector.simulation_analyzer import SimulationAnalyzer

    analyzer = SimulationAnalyzer()
    result = analyzer.analyze(
        eval_path="outputs/simulation/uniad/.../eval.json",
        baseline_path="outputs/simulation/log_replay_output/uniad/.../eval.json",
        stats_path="outputs/simulation/uniad/.../adversarial_stats.json",
        current_params={"chase_speed_offset": 15.0, ...},
        user_prompt="T型路口，前方NPC急刹",
    )
"""

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PARAM_RANGES: Dict[str, Dict[str, Any]] = {
    "chase_speed_offset":        {"min": 5.0,   "max": 35.0,  "unit": "m/s",   "desc": "追赶时比Ego快多少"},
    "max_accel":                 {"min": 3.0,   "max": 15.0,  "unit": "m/s²",  "desc": "最大加速度"},
    "max_decel":                 {"min": 3.0,   "max": 10.0,  "unit": "m/s²",  "desc": "最大减速度"},
    "force_overtake_threshold":  {"min": 1.5,   "max": 12.0,  "unit": "s",     "desc": "累计对抗时间阈值"},
    "force_cutin_after_chase":   {"min": 1.5,   "max": 10.0,  "unit": "s",     "desc": "追赶后强制超车时间"},
    "force_cutin_after_follow":  {"min": 1.0,   "max": 8.0,   "unit": "s",     "desc": "跟随后强制超车时间"},
    "block_target_offset":       {"min": -10.0, "max": -0.5,  "unit": "m/s",   "desc": "阻挡速度偏移"},
    "brake_target_speed":        {"min": 1.0,   "max": 8.0,   "unit": "m/s",   "desc": "急刹目标速度"},
    "min_adversarial_speed":     {"min": 0.5,   "max": 4.0,   "unit": "m/s",   "desc": "最小对抗速度"},
    "far_distance_threshold":    {"min": 60.0,  "max": 350.0, "unit": "m",     "desc": "远距离放弃阈值"},
    "longitudinal_threshold":    {"min": 4.0,   "max": 12.0,  "unit": "m",     "desc": "纵向分类阈值"},
    "lateral_threshold":         {"min": 1.0,   "max": 4.0,   "unit": "m",     "desc": "横向分类阈值"},
    "close_distance":            {"min": 8.0,   "max": 25.0,  "unit": "m",     "desc": "贴近跟随触发距离"},
    "cutin_lead_distance":       {"min": 4.0,   "max": 15.0,  "unit": "m",     "desc": "别车触发距离"},
    "block_distance":            {"min": 15.0,  "max": 40.0,  "unit": "m",     "desc": "阻挡触发距离"},
    "ego_safety_distance":       {"min": 0.5,   "max": 6.0,   "unit": "m",     "desc": "Ego安全距离"},
    "ego_approach_speed":        {"min": 3.0,   "max": 30.0,  "unit": "m/s",   "desc": "最高接近Ego速度"},
    "npc_collision_threshold":   {"min": 2.0,   "max": 7.0,   "unit": "m",     "desc": "NPC间碰撞阈值"},
    "max_lane_deviation":        {"min": 3.0,   "max": 12.0,  "unit": "m",     "desc": "最大偏离车道"},
    "max_yaw_rate":              {"min": 0.3,   "max": 1.5,   "unit": "rad/s", "desc": "最大转向角速度"},
    "max_yaw_rate_lateral":      {"min": 0.4,   "max": 2.0,   "unit": "rad/s", "desc": "侧方转向角速度"},
    "planning_horizon":          {"min": 1.5,   "max": 6.0,   "unit": "s",     "desc": "规划时域"},
    "attack_freq":               {"min": 1,     "max": 3,     "unit": "",      "desc": "重规划频率"},
    "best_k":                    {"min": 3,     "max": 8,     "unit": "",      "desc": "top-k选择"},
}

# 锁定参数：LLM 不允许修改，始终保持固定值
LOCKED_PARAMS: Dict[str, Any] = {
    "collision_mode": "allow_ego_contact",
}

# 单次迭代参数修改幅度上限（相对当前值的比例）
MAX_CHANGE_RATIO = 0.40

ANALYSIS_SYSTEM_PROMPT = """\
你是 HUGSIM 对抗仿真结果分析专家 (LLM1)。你的任务是**全面分析**闭环仿真结果，
与 log_replay 基线对比，判断对抗行为在**每个阶段**是否有效，并给出参数化的改进建议。

## 评估指标说明

HUGSIM 的 eval.json 包含以下指标（越高越好代表 Ego 驾驶越安全）：
- nc: 无碰撞分数 (0~1)
- dac: 可行驶区域合规分数 (0~1)
- ttc: 碰撞时间分数 (0~1)
- c: 舒适性分数 (0~1)
- pdms: 综合规划分数 = nc * dac * weighted(ttc, c)
- rc: 路线完成度 (0~1)
- hdscore: 驾驶总分 = pdms * rc

**我们的目标**是让 Ego 的 hdscore 相比 log_replay 基线下降至少 50%，
即 performance_drop >= 0.5。

## 分析方法论

你必须按以下步骤进行**全面分析**，不要只关注某一个阶段：

### 第1步：理解场景意图
根据原始 prompt 理解本次对抗的目标行为（例如：后方追赶超车、前方急刹阻挡、侧方挤压等）。
不同的场景意图需要关注不同的参数组。

### 第2步：分析逐时段 pdms 时间线
仔细查看每个时间段的 pdms 值：
- pdms < 1.0 的时段：对抗正在产生效果，分析是哪些指标（nc/ttc/c/dac）导致的
- pdms = 1.0 的时段：对抗未产生效果，思考原因（NPC 还未到位？行为过渡中？参数不够激进？）
- 如果存在「先有效 → 恢复 → 再有效」的模式，分析恢复区间的原因（可能是行为切换过渡、
  NPC 减速不够快、NPC 与 Ego 距离暂时拉开等）

### 第3步：分析行为分布和切换时间线
结合 adversarial_stats 中的行为分布和切换时间线：
- 各行为占比是否合理？NOMINAL 占比过高说明对抗未启动
- 行为切换时机是否合适？过早或过晚都会影响效果
- 将行为切换时间点与 pdms 时间线对照，找出哪个行为阶段产生了 pdms 下降、哪个没有

### 第4步：检查 L2 饱和信号
**这一步非常重要，请不要跳过。** 检查 NPC 的 L2_sat 饱和率：
- **accel_clip 饱和率 > 30%**：说明 max_accel 限制了 NPC 的加速能力，应提高 max_accel
- **yaw_clip 饱和率 > 20%**：说明 max_yaw_rate / max_yaw_rate_lateral 限制了转向，
  应提高对应参数（尤其影响 cutin 和侧方机动）
- **speed_clip 饱和率 > 20%**：说明速度限制过低

L2 饱和意味着 NPC 的动作被运动学约束截断了，即使行为决策正确也无法执行到位。
**这类参数的优先级很高，必须在参数建议中体现。**

### 第5步：按行为占比权重分配参数修改

⚠ **核心规则：参数修改应覆盖占比最高的行为阶段。**

查看行为分布中各行为的占比（ratio），按以下原则分配参数修改：
- **占比 > 50% 的行为**：该行为是仿真的主体，**必须**至少修改 1-2 个该阶段的参数
- **占比 > 20% 的行为**：应评估该行为是否有效，如果无效则修改对应参数
- **占比 < 10% 的行为**：如果该行为应该更早/更频繁触发，调整其触发阈值

具体对应关系：
- **brake 占比高但 pdms 在 brake 期间仍为 1.0** → brake 无效，需调整：
  brake_target_speed (降低)、max_decel (提高)、block_target_offset (更负)
- **chase 占比高但未能缩短距离** → 追赶无效，需调整：
  chase_speed_offset、max_accel、ego_approach_speed
- **cutin 占比低且持续时间短** → cutin 未充分执行，需调整：
  cutin_lead_distance (缩小)、max_yaw_rate_lateral (提高)、force_cutin_after_chase (缩短)
- **approach 占比过高** → NPC 迟迟未进入对抗状态，需调整：
  close_distance、ego_approach_speed、far_distance_threshold

**反模式警告**：如果你发现自己连续两轮都只调 chase/approach 阶段的参数而忽视 brake/cutin
阶段，说明你的分析存在阶段偏见。请强制检查占比最大的行为是否需要改进。

### 第6步：检查 L4 Shield 信号
检查 NPC Audit 中是否有 L4_shield 触发：
- **boundary_slowdown**：NPC 接近道路边界被强制减速。意味着 NPC 运动参数过大导致冲出车道。
  应考虑**降低** max_accel / chase_speed_offset / ego_approach_speed，或**提高** max_lane_deviation。
  ⚠ 注意：如果上一轮提高了 max_accel 来消除 accel_clip，但本轮出现 boundary_slowdown，
  说明 max_accel 设置过高，应适当回调。
- 其他 L4 类型：降低对应参数的激进程度。

L4_shield 触发率 > 5% 时，NPC 的运动受到显著约束，**必须**在参数建议中体现调整。

### 第7步：参考迭代历史（如有）
如果提供了前几轮迭代的参数修改和效果变化，**必须**进行对比分析：
- 哪些参数修改使 drop 增大（对抗更有效）？→ 继续加强这些方向
- 哪些参数修改使 drop 减小（对抗退化）？→ 回调这些参数或换方向
- 注意参数间的相互作用（如提高 max_accel 消除了 accel_clip 但触发了 boundary_slowdown）
- **如果上一轮修改导致 drop 退化，优先回调退化相关参数，不要继续在同方向加码**

**可调参数按功能分组**：

| 分组 | 参数 | 说明 |
|------|------|------|
| **追赶** | chase_speed_offset | 追赶时比Ego快多少 |
| **追赶** | max_accel | 最大加速度（也影响 cutin/brake 阶段的机动性） |
| **追赶** | ego_approach_speed | 最高接近Ego速度 |
| **超车触发** | force_cutin_after_chase | 追赶后强制超车时间 |
| **超车触发** | force_cutin_after_follow | 跟随后强制超车时间 |
| **超车触发** | force_overtake_threshold | 累计对抗时间阈值 |
| **超车触发** | cutin_lead_distance | 别车触发距离（越小→越容易触发cutin） |
| **阻挡/制动** | block_target_offset | 阻挡速度偏移（负值，越小阻挡越强） |
| **阻挡/制动** | brake_target_speed | 急刹目标速度（越低→减速越狠） |
| **阻挡/制动** | max_decel | 最大减速度（越大→急刹越快） |
| **阻挡/制动** | block_distance | 阻挡触发距离 |
| **距离/安全** | ego_safety_distance | Ego安全距离（越小→NPC可以更贴近Ego） |
| **距离/安全** | close_distance | 贴近跟随触发距离 |
| **距离/安全** | far_distance_threshold | 远距离放弃阈值 |
| **运动学** | max_yaw_rate | 纵向转向角速度（影响所有横向机动） |
| **运动学** | max_yaw_rate_lateral | 侧方转向角速度（影响 cutin/squeeze 切入角度） |
| **规划** | planning_horizon | 规划时域 |
| **规划** | min_adversarial_speed | 最小对抗速度 |

## 参数调整原则

1. 参数调整应渐进，每次不超过当前允许的变化幅度上限
2. **禁止修改 collision_mode**，该参数锁定为 allow_ego_contact
3. 如果 NPC 的 L3 guard 触发率过高（>30%），说明参数过激，动作被安全保护限制
4. 如果 NPC 大部分时间是 NOMINAL 行为，说明距离太远或触发条件太严
5. **如果性能下降率为负值或接近0%**，说明当前对抗策略完全无效，应大幅调整 **4-6 个参数**
6. **如果性能下降率为正且大于0%**，说明对抗有效果但不够强，优先调整 3-5 个最相关参数
7. 如果 L3 guard 的 ego_active_collision 触发率过高（>20%），说明NPC反复被追尾保护拦截
8. **参数修改必须覆盖至少 2 个不同的功能分组**（如追赶+阻挡、超车触发+运动学等），
   禁止所有修改都集中在同一分组

## 输出格式

请严格按以下 JSON 格式输出（用 ```json 包裹）：

```json
{
  "performance_drop_ratio": 0.12,
  "goal_achieved": false,
  "behavior_analysis": {
    "effective": false,
    "main_issues": ["问题1的描述", "问题2的描述"],
    "phase_assessment": "对每个行为阶段的效果评估（必须逐行为分析）",
    "timeline_assessment": "对 pdms 时间线模式的分析",
    "l2_saturation_note": "L2 饱和信号分析（accel_clip/yaw_clip/speed_clip 是否需要调整）",
    "l4_shield_note": "L4 shield 分析（boundary_slowdown 等是否限制了 NPC 运动）",
    "dominant_behavior_note": "占比最高行为的效果评估及参数建议",
    "iteration_history_note": "迭代历史分析（哪些参数修改有效、哪些导致退化，无历史则忽略）"
  },
  "parameter_suggestions": {
    "参数名": {"current": 当前值, "suggested": 建议值, "reason": "调整理由（标注属于哪个功能分组）"}
  },
  "prompt_improvement": "对场景描述的改进建议（可选）"
}
```

注意：parameter_suggestions 中只列出需要修改的参数，不需要列出所有参数。
但**必须**覆盖占比最高行为对应的参数组，且至少涉及 2 个不同功能分组。
"""


@dataclass
class AnalysisResult:
    """LLM1 分析结果"""
    success: bool
    performance_drop_ratio: float = 0.0
    goal_achieved: bool = False
    behavior_analysis: Dict[str, Any] = field(default_factory=dict)
    parameter_suggestions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    prompt_improvement: str = ""
    llm_raw_output: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "performance_drop_ratio": self.performance_drop_ratio,
            "goal_achieved": self.goal_achieved,
            "behavior_analysis": self.behavior_analysis,
            "parameter_suggestions": self.parameter_suggestions,
            "prompt_improvement": self.prompt_improvement,
            "error": self.error,
        }


class SimulationAnalyzer:
    """
    LLM1 仿真结果分析器

    分析闭环仿真的 eval.json 与 log_replay 基线的差异，
    输出参数化的改进建议。
    """

    def __init__(self, llm_client=None, model: str = "qwen-plus"):
        if llm_client is not None:
            self.llm_client = llm_client
        else:
            self.llm_client = self._create_llm_client(model)

    def analyze(
        self,
        eval_path: str,
        baseline_path: str,
        stats_path: Optional[str] = None,
        current_params: Optional[Dict[str, Any]] = None,
        user_prompt: str = "",
        iteration: int = 0,
        sim_output_dir: Optional[str] = None,
        change_ratio: float = MAX_CHANGE_RATIO,
        iteration_history: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AnalysisResult:
        """
        分析仿真结果并给出参数化改进建议。

        Args:
            eval_path: 对抗仿真 eval.json 路径
            baseline_path: log_replay 基线 eval.json 路径
            stats_path: adversarial_stats.json 路径 (可选)
            current_params: 当前使用的对抗参数字典
            user_prompt: 原始用户场景描述
            iteration: 当前迭代轮次
            sim_output_dir: 仿真输出目录 (可选, 用于提取轨迹等额外数据)
            change_ratio: 当前允许的参数变化幅度上限
            temperature: LLM 温度
            max_tokens: 最大 token 数

        Returns:
            AnalysisResult
        """
        eval_data = self._load_json(eval_path)
        baseline_data = self._load_json(baseline_path)
        stats_data = self._load_json(stats_path) if stats_path else None

        if eval_data is None:
            return AnalysisResult(success=False, error=f"无法加载 eval.json: {eval_path}")
        if baseline_data is None:
            return AnalysisResult(success=False, error=f"无法加载基线 eval.json: {baseline_path}")

        trajectory_summary = None
        if sim_output_dir:
            trajectory_summary = self._extract_trajectory_summary(sim_output_dir)

        drop = self.compute_performance_drop(eval_data, baseline_data)
        if drop >= 0.5:
            return AnalysisResult(
                success=True,
                performance_drop_ratio=drop,
                goal_achieved=True,
                behavior_analysis={"effective": True, "main_issues": []},
            )

        if self.llm_client is None:
            return AnalysisResult(
                success=False,
                performance_drop_ratio=drop,
                error="LLM 客户端未初始化，请设置 DASHSCOPE_API_KEY",
            )

        user_msg = self._build_user_prompt(
            eval_data, baseline_data, stats_data, current_params,
            user_prompt, iteration, drop, trajectory_summary, change_ratio,
            iteration_history,
        )

        try:
            response = self.llm_client.chat(
                message=user_msg,
                system_prompt=ANALYSIS_SYSTEM_PROMPT,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            llm_output = response.content
        except Exception as e:
            return AnalysisResult(
                success=False,
                performance_drop_ratio=drop,
                error=f"LLM 调用失败: {e}",
            )

        return self._parse_llm_output(llm_output, drop)

    @staticmethod
    def compute_performance_drop(
        eval_data: Dict[str, Any], baseline_data: Dict[str, Any]
    ) -> float:
        """
        计算性能下降率。正值表示 Ego 性能下降（对抗有效），
        负值表示 Ego 性能反而提升（对抗完全无效，甚至帮了倒忙）。
        """
        adv_score = eval_data.get("hdscore", 0.0)
        base_score = baseline_data.get("hdscore", 0.0)
        if base_score <= 0:
            return 0.0
        return 1.0 - adv_score / base_score

    def _build_user_prompt(
        self,
        eval_data: Dict,
        baseline_data: Dict,
        stats_data: Optional[Dict],
        current_params: Optional[Dict],
        user_prompt: str,
        iteration: int,
        drop: float,
        trajectory_summary: Optional[Dict] = None,
        change_ratio: float = MAX_CHANGE_RATIO,
        iteration_history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        parts: List[str] = []

        parts.append(f"## 迭代信息\n\n当前是第 {iteration + 1} 轮迭代。")
        parts.append(f"原始场景需求: {user_prompt}")
        if change_ratio > MAX_CHANGE_RATIO:
            parts.append(
                f"\n**注意**: 由于前几轮对抗未能有效降低Ego hdscore，"
                f"本轮参数变化幅度上限已提升至 **{change_ratio:.0%}**"
                f"（初始为{MAX_CHANGE_RATIO:.0%}）。请利用更大的调整空间，"
                f"大幅修改 **4-6 个参数**，尤其是安全距离、接近速度、加速度等基础参数。"
            )

        # ---- 仿真概况 ----
        ep_meta = eval_data.get("episode_meta", {})
        if ep_meta:
            parts.append("## 仿真概况\n")
            parts.append(f"- 总步数: {ep_meta.get('total_sim_steps', 'N/A')}")
            parts.append(f"- 实际时长: {ep_meta.get('horizon_sec_actual', 'N/A')}s "
                         f"(预期 {ep_meta.get('expected_horizon_sec', 15.0)}s)")
            parts.append(f"- 终止原因: **{ep_meta.get('termination_reason', 'N/A')}**")
            parts.append(f"- dt: {ep_meta.get('dt', 'N/A')}s")
            parts.append("")

        # ---- 性能对比 ----
        parts.append("## 性能对比\n")
        metrics = ["nc", "dac", "ttc", "c", "pdms", "rc", "hdscore"]
        parts.append("| 指标 | log_replay 基线 | 对抗仿真 | 变化 |")
        parts.append("|------|----------------|---------|------|")
        for m in metrics:
            bv = baseline_data.get(m, "N/A")
            av = eval_data.get(m, "N/A")
            if isinstance(bv, (int, float)) and isinstance(av, (int, float)):
                diff = av - bv
                parts.append(f"| {m} | {bv:.4f} | {av:.4f} | {diff:+.4f} |")
            else:
                parts.append(f"| {m} | {bv} | {av} | - |")
        if drop < 0:
            parts.append(
                f"\n**当前性能变化率**: {drop:+.2%}（**对抗仿真性能反而高于基线！** "
                f"NPC对抗策略完全无效，甚至让Ego表现更好了。目标 >= 50%下降）\n"
            )
        elif drop < 0.01:
            parts.append(
                f"\n**当前性能下降率**: {drop:.2%}（对抗几乎无效，Ego性能与基线持平。目标 >= 50%）\n"
            )
        else:
            parts.append(f"\n**当前性能下降率**: {drop:.2%}（目标 >= 50%）\n")

        # ---- 逐时段指标时间线 (从 eval.json details) ----
        details = eval_data.get("details", {})
        if details:
            parts.append("## 逐时段指标时间线\n")
            parts.append("| 时间(s) | nc | dac | ttc | c | pdms |")
            parts.append("|---------|----|----|-----|---|------|")
            for t_str in sorted(details.keys(), key=float):
                d = details[t_str]
                parts.append(
                    f"| {t_str} | {d.get('nc', '-')} | {d.get('dac', '-')} | "
                    f"{d.get('ttc', '-')} | {d.get('c', '-')} | {d.get('pdms', '-')} |"
                )
            parts.append("")

            gap_analysis = self._detect_recovery_gaps(details)
            if gap_analysis:
                parts.append(gap_analysis)

        # ---- 轨迹摘要 (从 data.pkl 提取) ----
        if trajectory_summary:
            parts.append("## Ego 轨迹与碰撞分析\n")
            ts = trajectory_summary
            parts.append(f"- 总帧数: {ts.get('total_frames', 'N/A')}")
            parts.append(f"- 碰撞帧: {ts.get('collision_frames', [])}")
            parts.append(f"- 首次碰撞时间: {ts.get('first_collision_time', 'N/A')}s")
            parts.append(f"- 路线完成度变化: {ts.get('rc_progression', 'N/A')}")
            ego_speed = ts.get("ego_speed_stats")
            if ego_speed:
                parts.append(f"- Ego 速度: 均值={ego_speed.get('mean', 0):.2f} m/s, "
                             f"最小={ego_speed.get('min', 0):.2f}, 最大={ego_speed.get('max', 0):.2f}")
            npc_dist = ts.get("min_npc_ego_distance")
            if npc_dist is not None:
                parts.append(f"- NPC 与 Ego 最小距离: {npc_dist:.2f}m")
            parts.append("")

        # ---- NPC 对抗行为统计 ----
        if stats_data:
            parts.append("## NPC 对抗行为统计\n")
            for agent_id, agent_stats in stats_data.items():
                if not isinstance(agent_stats, dict):
                    continue
                parts.append(f"### {agent_id}")
                parts.append(f"- 总步数: {agent_stats.get('total_steps', 'N/A')}")
                parts.append(f"- 最终行为: {agent_stats.get('current_behavior', 'N/A')}")
                parts.append(f"- 重规划次数: {agent_stats.get('replan_count', 'N/A')}")
                parts.append(f"- Guard触发次数: {agent_stats.get('guard_actions', 'N/A')}")
                parts.append(f"- Sampler fallback率: {agent_stats.get('sampler_fallback_rate', 0):.2%}")

                bdist = agent_stats.get("behavior_distribution", {})
                if bdist:
                    parts.append(f"- **行为分布** (各行为占比):")
                    for bname, binfo in bdist.items():
                        steps = binfo.get('steps', 0) if isinstance(binfo, dict) else binfo
                        ratio = binfo.get('ratio', 0) if isinstance(binfo, dict) else 0
                        parts.append(f"  - {bname}: {steps}步 ({ratio:.1%})")

                transitions = agent_stats.get("behavior_transitions", [])
                if transitions:
                    parts.append(f"- **行为切换时间线** (step → 行为):")
                    for tr in transitions:
                        parts.append(
                            f"  - step {tr.get('step', '?')}: "
                            f"{tr.get('from', 'None')} → {tr.get('to', '?')}"
                        )

                l2 = agent_stats.get("L2_sat", {})
                l3 = agent_stats.get("L3_guard", {})
                if l2:
                    parts.append(f"- L2 饱和率: {l2.get('ratio', 0):.2%}")
                    by_type = l2.get("by_type_ratio", {})
                    if by_type:
                        accel_r = by_type.get('accel_clip', 0)
                        yaw_r = by_type.get('yaw_clip', 0)
                        speed_r = by_type.get('speed_clip', 0)
                        parts.append(f"  - yaw_clip: {yaw_r:.2%}, "
                                     f"accel_clip: {accel_r:.2%}, "
                                     f"speed_clip: {speed_r:.2%}")
                        l2_warnings = []
                        if accel_r > 0.30:
                            l2_warnings.append(
                                f"⚠ **accel_clip 饱和率 {accel_r:.0%} > 30%**："
                                f"max_accel={current_params.get('max_accel', '?')} 正在限制NPC加速能力，"
                                f"建议提高 max_accel"
                            )
                        if yaw_r > 0.20:
                            l2_warnings.append(
                                f"⚠ **yaw_clip 饱和率 {yaw_r:.0%} > 20%**："
                                f"max_yaw_rate={current_params.get('max_yaw_rate', '?')} / "
                                f"max_yaw_rate_lateral={current_params.get('max_yaw_rate_lateral', '?')} "
                                f"正在限制NPC转向能力（影响cutin/squeeze），建议提高"
                            )
                        if speed_r > 0.20:
                            l2_warnings.append(
                                f"⚠ **speed_clip 饱和率 {speed_r:.0%} > 20%**："
                                f"ego_approach_speed={current_params.get('ego_approach_speed', '?')} "
                                f"正在限制NPC速度，建议提高"
                            )
                        for w in l2_warnings:
                            parts.append(f"  - {w}")
                if l3:
                    parts.append(f"- L3 Guard触发率: {l3.get('ratio', 0):.2%}")
                    by_type = l3.get("by_type_ratio", {})
                    if by_type:
                        parts.append(f"  - 类型: {by_type}")

                # 行为分布权重提示
                if bdist:
                    dominant = max(bdist.items(),
                                   key=lambda x: (x[1].get('ratio', 0)
                                                  if isinstance(x[1], dict) else 0))
                    dom_name = dominant[0]
                    dom_ratio = (dominant[1].get('ratio', 0)
                                 if isinstance(dominant[1], dict) else 0)
                    if dom_ratio > 0.50:
                        parts.append(
                            f"\n⚠ **占比最高行为: {dom_name} ({dom_ratio:.0%})**。"
                            f"该行为占据仿真主体时间，参数建议中**必须**包含"
                            f"针对 {dom_name} 阶段的参数调整。"
                        )
                        _BEHAVIOR_PARAM_HINTS = {
                            "brake": "brake_target_speed / max_decel / block_target_offset",
                            "chase": "chase_speed_offset / max_accel / ego_approach_speed",
                            "cutin": "cutin_lead_distance / max_yaw_rate_lateral / force_cutin_after_chase",
                            "approach": "close_distance / ego_approach_speed / far_distance_threshold",
                            "block": "block_target_offset / block_distance / max_decel",
                            "follow_close": "close_distance / ego_safety_distance",
                        }
                        hint_params = _BEHAVIOR_PARAM_HINTS.get(dom_name, "")
                        if hint_params:
                            parts.append(f"  相关参数: {hint_params}")
                parts.append("")

        # ---- NPC Audit (L4 shield) ----
        npc_audit = eval_data.get("npc_audit", {})
        if npc_audit:
            ep_summary = npc_audit.get("episode_summary", {})
            parts.append("## NPC Audit 摘要\n")
            parts.append(f"- 总对抗NPC数: {ep_summary.get('total_adversarial_agents', 0)}")
            parts.append(f"- L3 override 的NPC数: {ep_summary.get('agents_with_L3_override', 0)}")
            parts.append(f"- L4 shield override 的NPC数: {ep_summary.get('agents_with_L4_shield_override', 0)}")
            per_agent = npc_audit.get("per_agent", {})
            for aid, adata in per_agent.items():
                l4s = adata.get("L4_shield", {})
                l4p = adata.get("L4_postprocess", {})
                if l4s.get("any", 0) > 0 or l4p.get("any", 0) > 0:
                    parts.append(f"- {aid}: L4_shield率={l4s.get('ratio', 0):.2%}, "
                                 f"L4_postprocess率={l4p.get('ratio', 0):.2%}")
                    l4_by_type = l4s.get("by_type_ratio", {})
                    boundary_rate = l4_by_type.get("boundary_slowdown", 0)
                    if boundary_rate > 0.05:
                        parts.append(
                            f"\n⚠ **{aid} boundary_slowdown 触发率 {boundary_rate:.0%} > 5%**："
                            f"NPC 接近道路边界被强制减速，对抗效果被削弱。"
                        )
                        parts.append(
                            f"  建议**降低** max_accel / chase_speed_offset / ego_approach_speed，"
                            f"或**提高** max_lane_deviation。"
                        )
                        if current_params:
                            parts.append(
                                f"  当前值: max_accel={current_params.get('max_accel', '?')}, "
                                f"chase_speed_offset={current_params.get('chase_speed_offset', '?')}, "
                                f"max_lane_deviation={current_params.get('max_lane_deviation', '?')}"
                            )
            iag = ep_summary.get("iag_invalid_strict", False)
            if iag:
                parts.append(
                    "\n⚠ **iag_invalid_strict=True**：NPC 行为被判定为不合理，"
                    "说明运动参数过于激进或行为切换不自然。"
                    "应降低加速度/速度类参数或增大安全距离。"
                )
            parts.append("")

        # ---- 迭代历史 ----
        if iteration_history:
            parts.append(self._format_iteration_history(iteration_history))

        # ---- 当前对抗参数 ----
        if current_params:
            parts.append("## 当前对抗参数\n")
            parts.append("| 参数名 | 当前值 | 取值范围 | 说明 |")
            parts.append("|--------|--------|---------|------|")
            for pname, prange in PARAM_RANGES.items():
                val = current_params.get(pname, "N/A")
                rmin = prange["min"]
                rmax = prange["max"]
                if rmin is not None:
                    rng = f"[{rmin}, {rmax}]"
                else:
                    rng = "avoid_all / allow_ego_contact"
                parts.append(f"| {pname} | {val} | {rng} | {prange['desc']} |")
            parts.append("")

        parts.append(
            "## 请求\n\n"
            "请分析以上仿真结果，判断对抗行为是否有效产生了对 Ego 的干扰，\n"
            "并给出具体的参数修改建议（仅列出需要变动的参数）。\n"
            "输出合法的 JSON（用 ```json 包裹）。"
        )

        return "\n\n".join(parts)

    @staticmethod
    def _detect_recovery_gaps(details: Dict[str, Any]) -> str:
        """
        检测 pdms 时间线中的「对抗间歇」——
        即 NPC 对抗已产生影响（pdms < 1.0）但随后 pdms 恢复到 1.0 的连续区间。
        仅陈述事实，不预设原因，由 LLM1 结合完整上下文自行判断。
        """
        sorted_times = sorted(details.keys(), key=float)
        if not sorted_times:
            return ""

        entries = []
        for t_str in sorted_times:
            pdms = details[t_str].get("pdms", 1.0)
            entries.append((float(t_str), pdms if isinstance(pdms, (int, float)) else 1.0))

        gaps = []
        first_impact_seen = False
        gap_start = None

        for i, (t, pdms) in enumerate(entries):
            if pdms < 1.0:
                first_impact_seen = True
                if gap_start is not None:
                    gap_end = entries[i - 1][0] if i > 0 else t
                    duration = gap_end - gap_start
                    if duration >= 0.5:
                        gaps.append((gap_start, gap_end, duration))
                    gap_start = None
            elif first_impact_seen and gap_start is None:
                gap_start = t

        if gap_start is not None:
            final_t = entries[-1][0]
            if entries[-1][1] >= 1.0:
                duration = final_t - gap_start
                if duration >= 0.5:
                    gaps.append((gap_start, final_t, duration))

        if not gaps:
            return ""

        lines = [
            "## 对抗效果时间线摘要\n",
            "以下时间段内 pdms 恢复到 1.0（Ego 在此期间未受到对抗干扰）：\n",
        ]
        total_gap = 0.0
        for start, end, dur in gaps:
            lines.append(f"- **{start:.2f}s ~ {end:.2f}s** (持续 {dur:.2f}s)")
            total_gap += dur

        total_sim = entries[-1][0] - entries[0][0]
        if total_sim > 0:
            lines.append(f"\n对抗间歇总时长: {total_gap:.2f}s / 总仿真 {total_sim:.2f}s "
                         f"({total_gap / total_sim:.0%})")

        lines.append(
            "\n请结合 NPC 行为分布、行为切换时间线和场景意图，"
            "分析这些间歇期的原因（行为过渡？距离暂时拉开？参数不够激进？）"
            "以及是否需要针对性调整参数。\n"
        )
        return "\n".join(lines)

    @staticmethod
    def _format_iteration_history(history: List[Dict[str, Any]]) -> str:
        """格式化迭代历史，供 LLM1 分析参数修改趋势和因果关系。"""
        if not history:
            return ""

        parts = [f"## 迭代历史（已完成 {len(history)} 轮）\n"]
        parts.append(
            "以下是每轮的参数修改和效果变化。"
            "请分析哪些修改使对抗更有效（drop 增大），哪些导致退化（drop 减小）：\n"
        )

        for i, hist in enumerate(history):
            drop_val = hist.get("drop", 0)
            parts.append(f"### Iter {hist['iteration']} (drop={drop_val:.2%})")

            if i > 0:
                prev = history[i - 1]
                prev_drop = prev.get("drop", 0)
                delta = drop_val - prev_drop
                if delta > 0.01:
                    parts.append(
                        f"- **Drop 变化**: {prev_drop:.2%} → {drop_val:.2%} "
                        f"✓ 改善 (+{delta:.2%})"
                    )
                elif delta < -0.01:
                    parts.append(
                        f"- **Drop 变化**: {prev_drop:.2%} → {drop_val:.2%} "
                        f"⚠ **退化** ({delta:+.2%})"
                    )
                else:
                    parts.append(
                        f"- **Drop 变化**: {prev_drop:.2%} → {drop_val:.2%} (持平)"
                    )

                prev_params = prev.get("params", {})
                curr_params = hist.get("params", {})
                changed = []
                for k in sorted(set(prev_params) | set(curr_params)):
                    pv = prev_params.get(k)
                    cv = curr_params.get(k)
                    if (
                        pv != cv
                        and isinstance(pv, (int, float))
                        and isinstance(cv, (int, float))
                    ):
                        pct = ((cv - pv) / abs(pv) * 100) if pv != 0 else 0
                        changed.append(f"  - {k}: {pv} → {cv} ({pct:+.0f}%)")

                if changed:
                    parts.append("- 参数修改 (vs 上一轮):")
                    parts.extend(changed)

            signals = []
            bdist = hist.get("behavior_distribution", {})
            if bdist:
                dominant = max(
                    bdist.items(),
                    key=lambda x: (
                        x[1].get("ratio", 0) if isinstance(x[1], dict) else 0
                    ),
                )
                dom_ratio = (
                    dominant[1].get("ratio", 0)
                    if isinstance(dominant[1], dict)
                    else 0
                )
                signals.append(f"主导行为={dominant[0]}({dom_ratio:.0%})")

            l2_by_type = hist.get("l2_by_type_ratio", {})
            accel_clip = l2_by_type.get("accel_clip", 0)
            yaw_clip = l2_by_type.get("yaw_clip", 0)
            if accel_clip > 0 or yaw_clip > 0:
                signals.append(
                    f"L2: accel_clip={accel_clip:.0%}, yaw_clip={yaw_clip:.0%}"
                )

            l4_ratio = hist.get("l4_shield_ratio", 0)
            if l4_ratio > 0:
                l4_types = hist.get("l4_shield_types", {})
                l4_desc = ", ".join(
                    f"{k}={v:.0%}" for k, v in l4_types.items() if v > 0
                )
                signals.append(f"L4 Shield: {l4_desc or f'{l4_ratio:.0%}'}")

            if signals:
                parts.append(f"- 关键信号: {' | '.join(signals)}")

            parts.append("")

        if len(history) >= 2:
            drops = [h.get("drop", 0) for h in history]
            if drops[-1] < drops[0]:
                parts.append(
                    "⚠ **注意**: 当前 drop 低于首轮，说明后续参数修改方向可能有误。"
                    "请重点分析哪些参数修改导致了退化，并考虑**回调**这些参数。\n"
                )

        return "\n".join(parts)

    @staticmethod
    def _extract_trajectory_summary(sim_output_dir: str) -> Optional[Dict[str, Any]]:
        """
        从仿真输出目录中提取轨迹摘要信息。

        读取 data.pkl (save_data) 和 infos.pkl (per-step info)，
        提取碰撞时刻、Ego 速度统计、NPC-Ego 最近距离等关键信息,
        转为 LLM 可阅读的文本摘要。
        """
        import pickle
        import numpy as np

        out = Path(sim_output_dir)
        summary: Dict[str, Any] = {}

        # ---- data.pkl: 轨迹帧列表 ----
        data_pkl = out / "data.pkl"
        if data_pkl.exists():
            try:
                with open(data_pkl, "rb") as f:
                    data_list = pickle.load(f)
                if data_list and isinstance(data_list, list):
                    frames = data_list[0].get("frames", [])
                    summary["total_frames"] = len(frames)

                    collision_frames = [
                        i for i, fr in enumerate(frames) if fr.get("collision", False)
                    ]
                    summary["collision_frames"] = collision_frames[:10]
                    if collision_frames:
                        sim_dt = 0.2
                        summary["first_collision_time"] = round(collision_frames[0] * sim_dt, 2)

                    rcs = [fr.get("rc", 0) for fr in frames if "rc" in fr]
                    if rcs:
                        summary["rc_progression"] = f"{rcs[0]:.3f} → {rcs[-1]:.3f}"

                    min_npc_ego = float("inf")
                    for fr in frames:
                        ego_box = fr.get("ego_box")
                        obj_boxes = fr.get("obj_boxes", [])
                        if ego_box is not None and obj_boxes:
                            ego_xy = np.array(ego_box[:2])
                            for ob in obj_boxes:
                                d = np.linalg.norm(np.array(ob[:2]) - ego_xy)
                                if d < min_npc_ego:
                                    min_npc_ego = d
                    if min_npc_ego < float("inf"):
                        summary["min_npc_ego_distance"] = round(float(min_npc_ego), 2)
            except Exception as e:
                logger.debug(f"data.pkl 提取失败: {e}")

        # ---- infos.pkl: 逐步 info ----
        infos_pkl = out / "infos.pkl"
        if infos_pkl.exists():
            try:
                with open(infos_pkl, "rb") as f:
                    infos = pickle.load(f)
                if infos and isinstance(infos, list):
                    speeds = []
                    for info in infos:
                        ep = info.get("ego_pos")
                        if ep is not None and len(ep) >= 5:
                            speeds.append(float(ep[4]))
                        elif ep is not None and len(ep) >= 4:
                            speeds.append(float(ep[3]))
                    if speeds:
                        summary["ego_speed_stats"] = {
                            "mean": round(float(np.mean(speeds)), 2),
                            "min": round(float(np.min(speeds)), 2),
                            "max": round(float(np.max(speeds)), 2),
                        }
            except Exception as e:
                logger.debug(f"infos.pkl 提取失败: {e}")

        return summary if summary else None

    def _parse_llm_output(self, llm_output: str, drop: float) -> AnalysisResult:
        json_str = None

        m = re.search(r"```json\s*\n?(.*?)\n?\s*```", llm_output, re.DOTALL)
        if m:
            json_str = m.group(1).strip()
        else:
            brace_start = llm_output.find("{")
            brace_end = llm_output.rfind("}")
            if brace_start >= 0 and brace_end > brace_start:
                json_str = llm_output[brace_start: brace_end + 1]

        if not json_str:
            return AnalysisResult(
                success=False,
                performance_drop_ratio=drop,
                llm_raw_output=llm_output,
                error="LLM 输出中未找到 JSON",
            )

        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError as e:
            return AnalysisResult(
                success=False,
                performance_drop_ratio=drop,
                llm_raw_output=llm_output,
                error=f"JSON 解析失败: {e}",
            )

        return AnalysisResult(
            success=True,
            performance_drop_ratio=parsed.get("performance_drop_ratio", drop),
            goal_achieved=parsed.get("goal_achieved", False),
            behavior_analysis=parsed.get("behavior_analysis", {}),
            parameter_suggestions=parsed.get("parameter_suggestions", {}),
            prompt_improvement=parsed.get("prompt_improvement", ""),
            llm_raw_output=llm_output,
        )

    @staticmethod
    def apply_suggestions(
        current_params: Dict[str, Any],
        suggestions: Dict[str, Dict[str, Any]],
        change_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Apply LLM1 parameter suggestions onto the current params.

        安全约束:
          1. LOCKED_PARAMS 中的参数被忽略（如 collision_mode）
          2. 数值参数的变化幅度不超过 change_ratio（默认 MAX_CHANGE_RATIO）
          3. 最终值钳位到 PARAM_RANGES 的合法范围内
        """
        ratio = change_ratio if change_ratio is not None else MAX_CHANGE_RATIO
        updated = dict(current_params)

        # 强制写入锁定参数
        for locked_key, locked_val in LOCKED_PARAMS.items():
            updated[locked_key] = locked_val

        for pname, suggestion in suggestions.items():
            if pname in LOCKED_PARAMS:
                logger.warning(f"参数 {pname} 被锁定为 {LOCKED_PARAMS[pname]}, 忽略 LLM 建议")
                continue
            if pname not in PARAM_RANGES:
                continue

            new_val = suggestion.get("suggested", suggestion.get("suggested_value"))
            if new_val is None:
                continue

            rng = PARAM_RANGES[pname]
            cur_val = current_params.get(pname)

            was_clamped = False
            llm_raw = new_val
            if isinstance(new_val, (int, float)) and isinstance(cur_val, (int, float)):
                if cur_val != 0:
                    max_delta = abs(cur_val) * ratio
                    MIN_ABSOLUTE_DELTA = 0.5
                    max_delta = max(max_delta, MIN_ABSOLUTE_DELTA)
                    delta = new_val - cur_val
                    if abs(delta) > max_delta:
                        new_val = cur_val + max_delta * (1 if delta > 0 else -1)
                        was_clamped = True

                if rng["min"] is not None:
                    new_val = max(rng["min"], min(rng["max"], new_val))

                if isinstance(cur_val, int):
                    new_val = int(round(new_val))
                else:
                    new_val = round(new_val, 2)

            updated[pname] = new_val
            reason = suggestion.get('reason', '')
            if was_clamped:
                logger.info(
                    f"参数 {pname}: {cur_val} -> {new_val} "
                    f"(LLM建议{llm_raw}, 钳位{ratio:.0%}) "
                    f"({reason})"
                )
            else:
                logger.info(f"参数 {pname}: {cur_val} -> {new_val} ({reason})")
        return updated

    @staticmethod
    def _load_json(path: Optional[str]) -> Optional[Dict]:
        if path is None:
            return None
        p = Path(path)
        if not p.exists():
            logger.warning(f"文件不存在: {path}")
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"加载 JSON 失败 {path}: {e}")
            return None

    @staticmethod
    def _create_llm_client(model: str = "qwen-plus"):
        try:
            from .llm_client import QwenClient
            return QwenClient.create_from_env(model=model)
        except Exception as e:
            logger.warning(f"LLM1 客户端创建失败: {e}")
            return None
