# -*- coding: utf-8 -*-
"""
iterative_optimizer.py - 迭代闭环对抗场景优化编排器

核心循环:
    LLM0 生成参数化对抗配置 → 闭环仿真 → LLM1 分析结果
    → 对比 log_replay 基线 → 反馈优化建议 → LLM0 修正参数
    → 重新仿真 …… 直到满足退出条件

退出条件 (满足任一即停止):
    1. Ego hdscore 相比 log_replay 下降 >= 50%
    2. 已达最大迭代次数 (默认 5)

输出目录结构 (所有迭代产物统一在一个 session 文件夹下):
    outputs/simulation/{ad_model}/iteropt_{scene}_{timestamp}/
      ├─ iter_00/                  # 第0轮完整仿真输出
      │   ├─ eval.json
      │   ├─ adversarial_stats.json
      │   ├─ video.mp4
      │   ├─ data.pkl
      │   ├─ infos.pkl
      │   ├─ {ad_model}/          # 逐帧图像 (BEV/cam/combine)
      │   └─ ...
      ├─ iter_01/
      ├─ yaml/
      │   ├─ iter_00.yaml
      │   └─ iter_01.yaml
      ├─ logs/
      │   ├─ iter_00.json
      │   └─ iter_01.json
      ├─ params/
      │   ├─ iter_00_params.json
      │   └─ iter_01_params.json
      └─ final_report.json

用法:
    python -m workdir.llm_scenario_selector.iterative_optimizer \\
        "T型路口，前后两辆NPC，前方急刹，后方追赶" \\
        --scene scene-0167 --ad uniad --max_iter 5 --target_drop 0.5
"""

import copy
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class IterationRecord:
    """单轮迭代记录"""
    iteration: int
    params: Dict[str, Any]
    yaml_path: Optional[str] = None
    sim_output_dir: Optional[str] = None
    eval_data: Optional[Dict[str, Any]] = None
    baseline_data: Optional[Dict[str, Any]] = None
    stats_data: Optional[Dict[str, Any]] = None
    performance_drop: float = 0.0
    analysis_summary: str = ""
    parameter_suggestions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    duration_seconds: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "params": self.params,
            "yaml_path": self.yaml_path,
            "sim_output_dir": self.sim_output_dir,
            "performance_drop": self.performance_drop,
            "analysis_summary": self.analysis_summary,
            "parameter_suggestions": self.parameter_suggestions,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
            "eval_data": self.eval_data,
        }


@dataclass
class OptimizationResult:
    """优化最终结果"""
    success: bool
    total_iterations: int
    best_iteration: int = 0
    best_drop: float = 0.0
    best_yaml_path: Optional[str] = None
    best_sim_output_dir: Optional[str] = None
    best_params: Dict[str, Any] = field(default_factory=dict)
    iterations: List[IterationRecord] = field(default_factory=list)
    session_dir: str = ""
    total_duration_seconds: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "total_iterations": self.total_iterations,
            "best_iteration": self.best_iteration,
            "best_drop": self.best_drop,
            "best_yaml_path": self.best_yaml_path,
            "best_sim_output_dir": self.best_sim_output_dir,
            "best_params": self.best_params,
            "session_dir": self.session_dir,
            "total_duration_seconds": self.total_duration_seconds,
            "error": self.error,
            "iterations": [it.to_dict() for it in self.iterations],
        }


# ============================================================================
# 迭代编排器
# ============================================================================

class IterativeAdversarialOptimizer:
    """
    迭代闭环对抗场景优化编排器 (Orchestrator)

    编排 LLM0 (场景生成) → 仿真 → LLM1 (结果分析) 的迭代循环。
    所有迭代的仿真产物（视频、图像、eval、stats、YAML）统一存放在
    同一个 session 目录下，按 iter_XX 子目录分开。
    """

    DEFAULT_MAX_ITERATIONS = 5
    DEFAULT_PERFORMANCE_DROP_TARGET = 0.50

    def __init__(
        self,
        project_root: Optional[str] = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        target_drop: float = DEFAULT_PERFORMANCE_DROP_TARGET,
        ad_system: str = "uniad",
        ad_cuda: str = "0",
        sim_cuda: str = "0",
        llm0_model: Optional[str] = None,
        llm1_model: Optional[str] = None,
        auto_save: bool = True,
    ):
        self.project_root = Path(project_root or PROJECT_ROOT)
        self.max_iterations = max_iterations
        self.target_drop = target_drop
        self.ad_system = ad_system
        self.ad_cuda = ad_cuda
        self.sim_cuda = sim_cuda
        default_model = os.getenv("QWEN_MODEL", "qwen-plus")
        self.llm0_model = llm0_model or os.getenv("LLM0_MODEL", default_model)
        self.llm1_model = llm1_model or os.getenv("LLM1_MODEL", default_model)
        self.auto_save = auto_save

        self._router = None
        self._analyzer = None
        self._sim_runner = None

        self._session_name: Optional[str] = None

    # ------------------------------------------------------------------
    # 懒初始化
    # ------------------------------------------------------------------

    @property
    def router(self):
        if self._router is None:
            from .smart_router import SmartScenarioRouter
            self._router = SmartScenarioRouter(
                auto_save=self.auto_save,
                project_root=str(self.project_root),
                model=self.llm0_model,
            )
        return self._router

    @property
    def analyzer(self):
        if self._analyzer is None:
            from .simulation_analyzer import SimulationAnalyzer
            self._analyzer = SimulationAnalyzer(model=self.llm1_model)
        return self._analyzer

    @property
    def sim_runner(self):
        if self._sim_runner is None:
            from .simulation_runner import SimulationRunner
            self._sim_runner = SimulationRunner(
                project_root=str(self.project_root),
            )
        return self._sim_runner

    # ------------------------------------------------------------------
    # Session 目录管理
    # ------------------------------------------------------------------

    def _init_session(self, scene_id: str) -> str:
        """
        创建 session 目录。所有迭代产物统一在此目录下。

        结构:  outputs/simulation/{ad}/iteropt_{scene}_{timestamp}/
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._session_name = f"iteropt_{scene_id}_{ts}"

        session_dir = (
            self.project_root / "outputs" / "simulation"
            / self.ad_system / self._session_name
        )
        (session_dir / "yaml").mkdir(parents=True, exist_ok=True)
        (session_dir / "logs").mkdir(parents=True, exist_ok=True)
        (session_dir / "params").mkdir(parents=True, exist_ok=True)
        return str(session_dir)

    def _iter_output_name(self, iteration: int) -> str:
        """返回 run_adversarial.py 的 --output_name 值。"""
        return f"{self._session_name}/iter_{iteration:02d}"

    # ------------------------------------------------------------------
    # 核心循环
    # ------------------------------------------------------------------

    def run(
        self,
        user_prompt: str,
        scene_id: Optional[str] = None,
    ) -> OptimizationResult:
        """
        执行迭代闭环优化。

        Args:
            user_prompt: 用户自然语言场景描述
            scene_id: 可选，强制使用的 scene_id
        """
        overall_start = time.time()
        iterations: List[IterationRecord] = []
        best_drop = float('-inf')
        best_idx = 0

        # 0. 获取 log_replay 基线
        resolved_scene = scene_id or "scene-0167"
        baseline = self._load_baseline(resolved_scene, self.ad_system)
        if baseline is None:
            return OptimizationResult(
                success=False, total_iterations=0,
                error=(
                    f"log_replay 基线不存在: scene={resolved_scene}, ad={self.ad_system}。"
                    f"请先运行: bash workdir/replay/run_logreplay.sh {resolved_scene} {self.ad_system}"
                ),
            )

        # 1. LLM0 首轮生成
        initial_level = "standard"
        logger.info(f"[Iter 0] LLM0 初始生成 | prompt={user_prompt} | level={initial_level}")
        initial_params = self._get_initial_params(initial_level)
        route_result = self.router.generate_with_params(
            query=user_prompt,
            adversarial_params=initial_params,
            scene_id=scene_id,
            difficulty_level=initial_level,
        )
        if not route_result.success:
            return OptimizationResult(
                success=False, total_iterations=0,
                error=f"LLM0 初始生成失败: {route_result.error}",
            )

        current_params = dict(initial_params)
        current_spec = route_result.scenario_spec

        if scene_id is None and current_spec and current_spec.scene_id:
            resolved_scene = current_spec.scene_id
            baseline_retry = self._load_baseline(resolved_scene, self.ad_system)
            if baseline_retry is not None:
                baseline = baseline_retry

        # 2. 初始化 session 目录
        session_dir = self._init_session(resolved_scene)
        logger.info(f"Session 目录: {session_dir}")

        from .simulation_analyzer import SimulationAnalyzer, MAX_CHANGE_RATIO
        current_change_ratio = MAX_CHANGE_RATIO
        baseline_path = self._baseline_path(resolved_scene, self.ad_system)

        for iteration in range(self.max_iterations):
            iter_start = time.time()
            record = IterationRecord(
                iteration=iteration,
                params=dict(current_params),
            )

            # 2a. 编译/保存本轮 YAML (命名含迭代轮次)
            yaml_path = self._save_iteration_yaml(
                current_spec, current_params, iteration, session_dir, resolved_scene,
            )
            if not yaml_path:
                record.error = "ScenarioSpec 为空，无法编译 YAML"
                record.duration_seconds = time.time() - iter_start
                iterations.append(record)
                logger.error(f"[Iter {iteration}] {record.error}")
                break

            record.yaml_path = yaml_path
            logger.info(f"[Iter {iteration}] YAML: {yaml_path}")

            # 2b. 保存本轮参数快照
            self._save_params_snapshot(current_params, iteration, session_dir)

            # 3. 闭环仿真（完整保存视频/图像/数据到 session/iter_XX/）
            logger.info(f"[Iter {iteration}] 运行闭环仿真 ...")
            sim_result = self._run_simulation(yaml_path, iteration)
            if not sim_result.get("success"):
                record.error = sim_result.get("error", "仿真失败")
                record.duration_seconds = time.time() - iter_start
                iterations.append(record)
                logger.error(f"[Iter {iteration}] 仿真失败: {record.error}")
                break

            sim_output_dir = sim_result.get("output_dir", "")
            record.sim_output_dir = sim_output_dir
            eval_data = sim_result.get("eval", {})
            stats_data = sim_result.get("stats")
            record.eval_data = eval_data
            record.baseline_data = baseline
            record.stats_data = stats_data

            # 4. 计算性能下降
            drop = SimulationAnalyzer.compute_performance_drop(eval_data, baseline)
            record.performance_drop = drop
            drop_label = f"{drop:+.2%}" if drop < 0 else f"{drop:.2%}"
            logger.info(
                f"[Iter {iteration}] drop={drop_label} "
                f"(target={self.target_drop:.0%}, change_ratio={current_change_ratio:.0%})"
            )

            if drop > best_drop:
                best_drop = drop
                best_idx = iteration

            # 4b. 动态基线更新：对抗 hdscore > baseline 时，将更高的成绩
            #     覆盖到 baseline，确保 baseline 始终是最高 hdscore
            adv_hdscore = eval_data.get("hdscore", 0.0)
            base_hdscore = baseline.get("hdscore", 0.0)
            if adv_hdscore > base_hdscore:
                logger.info(
                    f"[Iter {iteration}] 对抗 hdscore({adv_hdscore:.4f}) > "
                    f"baseline({base_hdscore:.4f}), 更新 baseline"
                )
                baseline = dict(eval_data)
                self._update_baseline(baseline_path, eval_data)

            # 4c. 自适应 change_ratio：如果本轮未造成 hdscore 下降则提升 10%
            if drop <= 0:
                current_change_ratio = min(current_change_ratio + 0.10, 1.0)
                logger.info(
                    f"[Iter {iteration}] hdscore 未下降, "
                    f"change_ratio 提升至 {current_change_ratio:.0%}"
                )

            # 5. 退出判断
            if drop >= self.target_drop:
                record.duration_seconds = time.time() - iter_start
                record.analysis_summary = "目标已达成"
                iterations.append(record)
                self._save_iteration_log(record, session_dir)
                logger.info(f"[Iter {iteration}] 目标达成! drop={drop:.2%}")
                break

            # 6. LLM1 分析（传入 change_ratio 以告知允许的调整幅度）
            logger.info(f"[Iter {iteration}] LLM1 分析 (change_ratio={current_change_ratio:.0%}) ...")
            iter_history = self._build_iteration_history(iterations)
            analysis = self.analyzer.analyze(
                eval_path=sim_result.get("eval_path", ""),
                baseline_path=baseline_path,
                stats_path=sim_result.get("stats_path"),
                current_params=current_params,
                user_prompt=user_prompt,
                iteration=iteration,
                sim_output_dir=sim_output_dir,
                change_ratio=current_change_ratio,
                iteration_history=iter_history,
            )

            if not analysis.success:
                record.error = f"LLM1 分析失败: {analysis.error}"
                record.duration_seconds = time.time() - iter_start
                iterations.append(record)
                self._save_iteration_log(record, session_dir)
                logger.warning(f"[Iter {iteration}] LLM1 失败: {analysis.error}")
                _ESCALATE_KEYS = {
                    "chase_speed_offset": 1.1,
                    "max_accel": 1.1,
                    "force_overtake_threshold": 0.85,
                    "force_cutin_after_chase": 0.85,
                    "ego_safety_distance": 0.9,
                }
                for k, factor in _ESCALATE_KEYS.items():
                    if k in current_params and isinstance(current_params[k], (int, float)):
                        current_params[k] = round(current_params[k] * factor, 2)
                logger.info(f"[Iter {iteration}] LLM1 失败回退: 自动升级 {len(_ESCALATE_KEYS)} 个参数")
                continue

            record.analysis_summary = json.dumps(
                analysis.behavior_analysis, ensure_ascii=False,
            )
            record.parameter_suggestions = analysis.parameter_suggestions

            # 7. 应用参数建议（使用当前 change_ratio）
            updated_params = SimulationAnalyzer.apply_suggestions(
                current_params, analysis.parameter_suggestions,
                change_ratio=current_change_ratio,
            )

            # 8. 重新编译 YAML（下一轮使用）
            if current_spec is not None:
                refine_result = self.router.refine(
                    previous_spec=current_spec,
                    updated_params=updated_params,
                    feedback_summary=analysis.prompt_improvement,
                )
                if refine_result.success:
                    current_spec = refine_result.scenario_spec
                else:
                    record.error = f"YAML 重编译失败: {refine_result.error}"
            else:
                record.error = "无 ScenarioSpec，无法 refine"

            current_params = updated_params
            record.duration_seconds = time.time() - iter_start
            iterations.append(record)
            self._save_iteration_log(record, session_dir)

        total_duration = time.time() - overall_start
        goal_met = best_drop >= self.target_drop
        report_best_drop = best_drop if best_drop > float('-inf') else 0.0

        result = OptimizationResult(
            success=goal_met,
            total_iterations=len(iterations),
            best_iteration=best_idx,
            best_drop=report_best_drop,
            best_yaml_path=iterations[best_idx].yaml_path if iterations else None,
            best_sim_output_dir=iterations[best_idx].sim_output_dir if iterations else None,
            best_params=iterations[best_idx].params if iterations else {},
            iterations=iterations,
            session_dir=session_dir,
            total_duration_seconds=total_duration,
        )

        self._save_final_report(result, user_prompt, session_dir)
        return result

    # ------------------------------------------------------------------
    # 基线管理
    # ------------------------------------------------------------------

    def _baseline_path(self, scene_id: str, ad_model: str) -> str:
        return str(
            self.project_root
            / "outputs" / "simulation" / "log_replay_output"
            / ad_model / f"{scene_id}_logreplay_{ad_model}" / "eval.json"
        )

    def _load_baseline(self, scene_id: str, ad_model: str) -> Optional[Dict]:
        path = self._baseline_path(scene_id, ad_model)
        p = Path(path)
        if not p.exists():
            logger.warning(f"基线不存在: {path}")
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"基线加载失败: {e}")
            return None

    @staticmethod
    def _update_baseline(baseline_path: str, eval_data: Dict[str, Any]):
        """将更高 hdscore 的 eval 数据覆盖写入 baseline eval.json。"""
        p = Path(baseline_path)
        try:
            backup = p.with_suffix(".json.bak")
            if p.exists() and not backup.exists():
                shutil.copy2(str(p), str(backup))
            with open(p, "w", encoding="utf-8") as f:
                json.dump(eval_data, f, indent=2, ensure_ascii=False)
            logger.info(f"baseline 已更新: {p} (hdscore={eval_data.get('hdscore', '?')})")
        except Exception as e:
            logger.error(f"baseline 更新失败: {e}")

    # ------------------------------------------------------------------
    # 仿真运行
    # ------------------------------------------------------------------

    def _run_simulation(self, yaml_path: str, iteration: int) -> Dict[str, Any]:
        """
        运行闭环仿真并收集全部输出。

        通过 --output_name 将输出定向到 session/iter_XX/ 子目录，
        视频、图像、pkl 等全部保存。
        """
        output_name = self._iter_output_name(iteration)
        try:
            sim_result = self.sim_runner.run_scenario(
                scenario_path=yaml_path,
                ad_system=self.ad_system,
                ad_cuda=self.ad_cuda,
                sim_cuda=self.sim_cuda,
                skip_video=False,
                output_name=output_name,
            )
        except Exception as e:
            return {"success": False, "error": str(e)}

        if not sim_result.success:
            return {"success": False, "error": sim_result.error_message or "未知错误"}

        result: Dict[str, Any] = {"success": True}
        result["output_dir"] = sim_result.output_path
        result["eval_path"] = sim_result.eval_path
        result["stats_path"] = sim_result.stats_path

        if sim_result.eval_path and Path(sim_result.eval_path).exists():
            with open(sim_result.eval_path, "r") as f:
                result["eval"] = json.load(f)

        if sim_result.stats_path and Path(sim_result.stats_path).exists():
            with open(sim_result.stats_path, "r") as f:
                result["stats"] = json.load(f)

        return result

    # ------------------------------------------------------------------
    # YAML 管理（命名含迭代轮次）
    # ------------------------------------------------------------------

    def _save_iteration_yaml(
        self,
        spec,
        params: Dict[str, Any],
        iteration: int,
        session_dir: str,
        scene_id: str,
    ) -> str:
        """
        编译并保存本轮 YAML，文件名含迭代轮次:
          yaml/iter_00.yaml, yaml/iter_01.yaml, ...

        首次编译时会将 plan_list 回写到 spec.metadata["raw_plan_list"]，
        后续迭代编译器走 _patch_raw_plan_list 路径，仅更新 controller_args，
        保持 NPC 位置/速度/车型跨迭代一致。
        """
        if spec is None:
            return ""

        import copy as _copy
        spec_copy = _copy.deepcopy(spec)
        for npc in spec_copy.npcs:
            npc.adversarial_params = params

        from .spec2yaml_compiler import Spec2YamlCompiler
        compiler = Spec2YamlCompiler(
            configs_dir=str(self.project_root / "workdir" / "configs" / "raw"),
        )
        compile_result = compiler.compile(spec_copy)

        compiled_plan_list = compile_result.yaml_config.get("plan_list")
        if compiled_plan_list and not (spec.metadata or {}).get("raw_plan_list"):
            if spec.metadata is None:
                spec.metadata = {}
            spec.metadata["raw_plan_list"] = compiled_plan_list
            logger.debug(
                f"[Iter {iteration}] 已将 plan_list ({len(compiled_plan_list)} NPC) "
                f"存入 spec.metadata['raw_plan_list']，后续迭代将复用此位置"
            )

        yaml_filename = f"iter_{iteration:02d}.yaml"
        yaml_dir = Path(session_dir) / "yaml"
        yaml_path = yaml_dir / yaml_filename
        compile_result.save(str(yaml_path))

        return str(yaml_path)

    # ------------------------------------------------------------------
    # 初始参数
    # ------------------------------------------------------------------

    @staticmethod
    def _get_initial_params(level: str = "standard") -> Dict[str, Any]:
        """获取指定等级的完整参数字典（去掉元信息字段）"""
        try:
            from workdir.adversarial_impl.adversarial_config import get_adversarial_config
            params = get_adversarial_config(level)
            d = params.to_dict()
            for k in ("level_name", "level_description", "planning_dt"):
                d.pop(k, None)
            return d
        except ImportError:
            logger.error(
                "adversarial_config 导入失败，返回 standard 等级硬编码默认参数。"
                "请确认 workdir/adversarial_impl/adversarial_config.py 存在。"
            )
            return {
                "chase_speed_offset": 15.0,
                "max_accel": 6.0,
                "max_decel": 6.0,
                "force_overtake_threshold": 6.0,
                "force_cutin_after_chase": 5.0,
                "force_cutin_after_follow": 4.0,
                "block_target_offset": -2.0,
                "brake_target_speed": 5.0,
                "min_adversarial_speed": 2.0,
                "far_distance_threshold": 120.0,
                "longitudinal_threshold": 8.0,
                "lateral_threshold": 2.5,
                "close_distance": 15.0,
                "cutin_lead_distance": 8.0,
                "block_distance": 25.0,
                "ego_safety_distance": 3.0,
                "ego_approach_speed": 8.0,
                "npc_collision_threshold": 5.0,
                "max_lane_deviation": 5.0,
                "max_yaw_rate": 0.6,
                "max_yaw_rate_lateral": 0.8,
                "planning_horizon": 3.0,
                "attack_freq": 1,
                "best_k": 5,
                "collision_mode": "allow_ego_contact",
            }

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------

    def _save_params_snapshot(self, params: Dict, iteration: int, session_dir: str):
        path = Path(session_dir) / "params" / f"iter_{iteration:02d}_params.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _build_iteration_history(
        iterations: List[IterationRecord],
    ) -> List[Dict[str, Any]]:
        """构建迭代历史数据，供 LLM1 分析参数修改的效果趋势。"""
        history: List[Dict[str, Any]] = []
        for rec in iterations:
            entry: Dict[str, Any] = {
                "iteration": rec.iteration,
                "drop": rec.performance_drop,
                "params": rec.params,
                "suggestions": rec.parameter_suggestions,
            }
            if rec.stats_data:
                for _aid, astats in rec.stats_data.items():
                    if isinstance(astats, dict):
                        entry["behavior_distribution"] = astats.get(
                            "behavior_distribution", {}
                        )
                        l2 = astats.get("L2_sat", {})
                        entry["l2_by_type_ratio"] = l2.get("by_type_ratio", {})
                        break
            if rec.eval_data:
                npc_audit = rec.eval_data.get("npc_audit", {})
                for _aid, adata in npc_audit.get("per_agent", {}).items():
                    l4s = adata.get("L4_shield", {})
                    entry["l4_shield_ratio"] = l4s.get("ratio", 0)
                    entry["l4_shield_types"] = l4s.get("by_type_ratio", {})
                    break
            history.append(entry)
        return history

    def _save_iteration_log(self, record: IterationRecord, session_dir: str):
        path = Path(session_dir) / "logs" / f"iter_{record.iteration:02d}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record.to_dict(), f, indent=2, ensure_ascii=False)

    def _save_final_report(self, result: OptimizationResult, prompt: str, session_dir: str):
        report = {
            "user_prompt": prompt,
            "ad_system": self.ad_system,
            "target_drop": self.target_drop,
            "max_iterations": self.max_iterations,
            **result.to_dict(),
        }
        path = Path(session_dir) / "final_report.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info(f"最终报告已保存: {path}")


# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="迭代闭环对抗场景优化器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  python -m workdir.llm_scenario_selector.iterative_optimizer \\
      "T型路口，前后两辆NPC，前方急刹，后方追赶" \\
      --ad uniad --max_iter 5 --target_drop 0.5

  python -m workdir.llm_scenario_selector.iterative_optimizer \\
      "左转路口，侧方车辆别车" \\
      --scene scene-0001 --ad vad --max_iter 3
        """,
    )
    parser.add_argument("prompt", help="自然语言场景描述")
    parser.add_argument("--scene", default=None, help="强制 scene_id")
    parser.add_argument("--ad", default="uniad", help="AD 系统 (uniad/vad/ltf)")
    parser.add_argument("--ad_cuda", default="0", help="AD CUDA 设备")
    parser.add_argument("--sim_cuda", default="0", help="仿真 CUDA 设备")
    parser.add_argument("--max_iter", type=int, default=5, help="最大迭代次数")
    parser.add_argument("--target_drop", type=float, default=0.5, help="目标性能下降比例")
    parser.add_argument("--llm0_model", default=None, help="LLM0 模型 (默认读 LLM0_MODEL 环境变量)")
    parser.add_argument("--llm1_model", default=None, help="LLM1 模型 (默认读 LLM1_MODEL 环境变量)")
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    optimizer = IterativeAdversarialOptimizer(
        max_iterations=args.max_iter,
        target_drop=args.target_drop,
        ad_system=args.ad,
        ad_cuda=args.ad_cuda,
        sim_cuda=args.sim_cuda,
        llm0_model=args.llm0_model,
        llm1_model=args.llm1_model,
    )

    print("=" * 60)
    print(f"迭代闭环对抗优化")
    print(f"  Prompt: {args.prompt}")
    print(f"  Scene:  {args.scene or '(auto)'}")
    print(f"  AD:     {args.ad}")
    print(f"  Target: hdscore drop >= {args.target_drop:.0%}")
    print(f"  Max iterations: {args.max_iter}")
    print("=" * 60)

    result = optimizer.run(user_prompt=args.prompt, scene_id=args.scene)

    print("\n" + "=" * 60)
    if result.success:
        print(f"优化成功!")
    else:
        print(f"优化未达目标")
        if result.error:
            print(f"  错误: {result.error}")
    print(f"  总迭代: {result.total_iterations}")
    bd = result.best_drop
    bd_str = f"{bd:+.2%}" if bd < 0 else f"{bd:.2%}"
    print(f"  最佳迭代: #{result.best_iteration} (drop={bd_str})")
    print(f"  最佳 YAML: {result.best_yaml_path}")
    print(f"  Session 目录: {result.session_dir}")
    print(f"  总耗时: {result.total_duration_seconds:.1f}s")
    print("=" * 60)

    for it in result.iterations:
        status = "OK" if it.error is None else f"ERR({it.error[:40]})"
        d = it.performance_drop
        d_str = f"{d:+.2%}" if d < 0 else f"{d:.2%}"
        print(f"  Iter {it.iteration}: drop={d_str} "
              f"[{status}] {it.duration_seconds:.1f}s")
        print(f"    sim: {it.sim_output_dir}")


if __name__ == "__main__":
    main()
