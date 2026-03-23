# -*- coding: utf-8 -*-
"""
baseline_iterative_optimizer.py - 从已有 baseline YAML 出发的迭代闭环优化器

核心循环 (最多 4 轮, drop >= 35% 提前退出):
    原始 YAML → 闭环仿真 → 与 IDM run1 baseline 对比
    → LLM1 分析 (或规则引擎兜底) → 参数更新 → 新 YAML → 重新仿真 ...

与 IterativeAdversarialOptimizer 的关键差异:
  - 无需 LLM0, 直接使用已有 baseline YAML
  - 对比 baseline 为同场景同位置同AD的 IDM run1 eval.json
  - Session-local baseline snapshot, 不写回共享文件
  - 三级容错: LLM API → 规则引擎 → 预设升级表

输出目录:
    outputs/simulation/{ad}/iteropt_baseline/{scene_id}/{yaml_stem}/
      ├─ idm_baseline_snapshot.json
      ├─ iter_00/ ~ iter_03/
      ├─ yaml/iter_00.yaml ~ iter_03.yaml
      ├─ logs/iter_00.json ~ iter_03.json
      ├─ params/iter_00_params.json ~ iter_03_params.json
      └─ final_report.json

用法:
    python -m workdir.llm_scenario_selector.baseline_iterative_optimizer \\
        --yaml_path workdir/configs/baseline/scene-0001/scene-0001_1npc_frontleft_standard.yaml \\
        --ad uniad --num_iter 4 --sim_cuda 0 --ad_cuda 1
"""

import copy
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_MAX_ITERATIONS = 4
TARGET_DROP = 0.35


# ============================================================================
# API 可用性追踪
# ============================================================================

class ApiTracker:
    """追踪 LLM API 可用性状态，区分限流与额度耗尽。"""

    QUOTA_KEYWORDS = [
        "insufficient_quota", "quota_exceeded", "billing",
        "balance", "402", "insufficient", "payment",
    ]
    RATE_KEYWORDS = ["429", "rate_limit", "rate limit", "throttl"]

    def __init__(self):
        self.available = True
        self.exhausted_at_iter: Optional[int] = None
        self.methods: List[Optional[str]] = []

    def record(self, method: Optional[str]):
        self.methods.append(method)

    def mark_exhausted(self, iteration: int):
        if self.available:
            self.available = False
            self.exhausted_at_iter = iteration
            logger.warning(f"API 额度耗尽 (iter {iteration})，后续使用规则引擎兜底")

    def is_quota_error(self, error_msg: str) -> bool:
        lower = (error_msg or "").lower()
        return any(kw in lower for kw in self.QUOTA_KEYWORDS)

    def is_rate_limit(self, error_msg: str) -> bool:
        lower = (error_msg or "").lower()
        return any(kw in lower for kw in self.RATE_KEYWORDS)

    @property
    def api_status(self) -> str:
        analysis_methods = [m for m in self.methods if m is not None]
        if not analysis_methods:
            return "no_analysis"
        if all(m == "llm_api" for m in analysis_methods):
            return "full_api"
        if analysis_methods[0] == "llm_api":
            return "partial_api"
        return "no_api"


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class IterationRecord:
    iteration: int
    params: Dict[str, Any]
    yaml_path: Optional[str] = None
    sim_output_dir: Optional[str] = None
    eval_data: Optional[Dict[str, Any]] = None
    stats_data: Optional[Dict[str, Any]] = None
    performance_drop: float = 0.0
    analysis_method: Optional[str] = None
    analysis_summary: str = ""
    parameter_suggestions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    duration_seconds: float = 0.0
    error: Optional[str] = None
    exit_note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "hdscore": (self.eval_data or {}).get("hdscore"),
            "performance_drop": self.performance_drop,
            "analysis_method": self.analysis_method,
            "params_changed": {
                k: [v.get("current"), v.get("suggested")]
                for k, v in self.parameter_suggestions.items()
            } if self.parameter_suggestions else {},
            "duration_seconds": self.duration_seconds,
            "error": self.error,
            "exit_note": self.exit_note,
        }


@dataclass
class OptimizationResult:
    success: bool
    total_iterations: int
    exit_reason: str = "max_iterations"
    best_iteration: int = 0
    best_drop: float = 0.0
    best_yaml_path: Optional[str] = None
    iterations: List[IterationRecord] = field(default_factory=list)
    session_dir: str = ""
    api_status: str = "no_analysis"
    api_exhausted_at_iter: Optional[int] = None
    total_duration_seconds: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "total_iterations": self.total_iterations,
            "actual_iterations": self.total_iterations,
            "exit_reason": self.exit_reason,
            "best_iteration": self.best_iteration,
            "best_drop": self.best_drop,
            "best_yaml_path": self.best_yaml_path,
            "session_dir": self.session_dir,
            "api_status": self.api_status,
            "api_exhausted_at_iter": self.api_exhausted_at_iter,
            "total_duration_seconds": self.total_duration_seconds,
            "error": self.error,
            "iterations": [it.to_dict() for it in self.iterations],
        }


# ============================================================================
# 核心迭代器
# ============================================================================

class BaselineIterativeOptimizer:
    """
    从已有 baseline YAML 出发的固定轮次迭代闭环优化器。

    与 IterativeAdversarialOptimizer 的关键差异:
      - 无需 LLM0，直接使用已有 YAML
      - 对比 IDM run1 baseline
      - 最多 4 轮，drop >= 35% 提前退出
      - Session-local baseline snapshot，不写回共享 baseline
      - 三级容错: LLM API → 规则引擎 → 预设升级表
    """

    def __init__(
        self,
        project_root: Optional[str] = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        target_drop: float = TARGET_DROP,
        ad_system: str = "uniad",
        ad_cuda: str = "0",
        sim_cuda: str = "0",
        llm1_model: Optional[str] = None,
        skip_video: bool = True,
        api_retry_max: int = 5,
        api_retry_backoff: float = 2.0,
    ):
        self.project_root = Path(project_root or PROJECT_ROOT)
        self.max_iterations = max_iterations
        self.target_drop = target_drop
        self.ad_system = ad_system
        self.ad_cuda = ad_cuda
        self.sim_cuda = sim_cuda
        self.skip_video = skip_video
        self.api_retry_max = api_retry_max
        self.api_retry_backoff = api_retry_backoff

        default_model = os.getenv("QWEN_MODEL", "qwen-plus")
        self.llm1_model = llm1_model or os.getenv("LLM1_MODEL", default_model)

        self._analyzer = None
        self._sim_runner = None
        self._rule_fallback = None

    # ------------------------------------------------------------------
    # 懒初始化
    # ------------------------------------------------------------------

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

    @property
    def rule_fallback(self):
        if self._rule_fallback is None:
            from .rule_fallback_analyzer import RuleFallbackAnalyzer
            self._rule_fallback = RuleFallbackAnalyzer()
        return self._rule_fallback

    # ------------------------------------------------------------------
    # 核心入口
    # ------------------------------------------------------------------

    def run(self, baseline_yaml_path: str) -> OptimizationResult:
        overall_start = time.time()
        iterations: List[IterationRecord] = []
        best_drop = float("-inf")
        best_idx = 0
        api_tracker = ApiTracker()

        # 1. 解析 YAML
        yaml_path = self._resolve_path(baseline_yaml_path)
        if not yaml_path.exists():
            return OptimizationResult(
                success=False, total_iterations=0, exit_reason="no_yaml",
                error=f"YAML 不存在: {yaml_path}",
            )

        yaml_data = self._load_yaml(str(yaml_path))
        if yaml_data is None:
            return OptimizationResult(
                success=False, total_iterations=0, exit_reason="parse_error",
                error=f"YAML 解析失败: {yaml_path}",
            )

        scene_id = yaml_data.get("scene_name", "unknown")
        yaml_stem = yaml_path.stem

        # 2. 加载 IDM run1 baseline → session-local snapshot
        idm_baseline = self._load_idm_baseline(yaml_stem)
        if idm_baseline is None:
            return OptimizationResult(
                success=False, total_iterations=0, exit_reason="no_baseline",
                error=f"IDM run1 baseline 不存在: {self._idm_baseline_path(yaml_stem)}",
            )

        # 3. 扩展初始参数
        plan_list = yaml_data.get("plan_list", [])
        if not plan_list:
            return OptimizationResult(
                success=False, total_iterations=0, exit_reason="no_plan_list",
                error="YAML 中 plan_list 为空",
            )
        initial_controller_args = plan_list[0][-1] if isinstance(plan_list[0][-1], dict) else {}
        current_params = self._expand_initial_params(initial_controller_args)

        # 4. 创建 session 目录 & 保存 baseline snapshot
        session_dir = self._init_session(scene_id, yaml_stem)
        snapshot_path = self._save_baseline_snapshot(idm_baseline, session_dir)
        baseline_snapshot = dict(idm_baseline)

        logger.info(
            f"Session: {session_dir}\n"
            f"  source: {yaml_path}\n"
            f"  IDM baseline hdscore: {idm_baseline.get('hdscore', '?')}\n"
            f"  target_drop: {self.target_drop:.0%}"
        )

        from .simulation_analyzer import SimulationAnalyzer, MAX_CHANGE_RATIO
        current_change_ratio = MAX_CHANGE_RATIO

        exit_reason = "max_iterations"

        for iteration in range(self.max_iterations):
            iter_start = time.time()
            record = IterationRecord(
                iteration=iteration,
                params=dict(current_params),
            )

            # 4a. 生成本轮 YAML
            iter_yaml_path = self._generate_iter_yaml(
                yaml_data, current_params, iteration, session_dir,
            )
            record.yaml_path = iter_yaml_path
            self._save_params_snapshot(current_params, iteration, session_dir)

            # 4b. 闭环仿真
            logger.info(f"[Iter {iteration}] 运行闭环仿真...")
            sim_result = self._run_simulation(iter_yaml_path, iteration, session_dir)
            if not sim_result.get("success"):
                record.error = sim_result.get("error", "仿真失败")
                record.duration_seconds = time.time() - iter_start
                api_tracker.record(None)
                iterations.append(record)
                self._save_iteration_log(record, session_dir)
                logger.error(f"[Iter {iteration}] 仿真失败: {record.error}")
                exit_reason = "sim_error"
                break

            # 4c. 收集结果 & 计算 drop
            eval_data = sim_result.get("eval", {})
            stats_data = sim_result.get("stats")
            record.sim_output_dir = sim_result.get("output_dir", "")
            record.eval_data = eval_data
            record.stats_data = stats_data

            drop = SimulationAnalyzer.compute_performance_drop(eval_data, baseline_snapshot)
            record.performance_drop = drop
            logger.info(
                f"[Iter {iteration}] drop={drop:.2%} "
                f"(target={self.target_drop:.0%}, change_ratio={current_change_ratio:.0%})"
            )

            if drop > best_drop:
                best_drop = drop
                best_idx = iteration

            # 4d. 动态更新本地快照 (不触碰共享文件)
            adv_hdscore = eval_data.get("hdscore", 0.0)
            snap_hdscore = baseline_snapshot.get("hdscore", 0.0)
            if adv_hdscore > snap_hdscore:
                logger.info(
                    f"[Iter {iteration}] adv hdscore({adv_hdscore:.4f}) > "
                    f"snapshot({snap_hdscore:.4f}), 更新本地快照"
                )
                baseline_snapshot = dict(eval_data)
                self._update_local_snapshot(snapshot_path, eval_data)

            # 4e. 自适应 change_ratio
            if drop <= 0:
                current_change_ratio = min(current_change_ratio + 0.10, 1.0)

            # 4f. 提前退出判断
            if drop >= self.target_drop:
                record.exit_note = f"drop {drop:.2%} >= {self.target_drop:.0%}, 提前退出"
                record.duration_seconds = time.time() - iter_start
                api_tracker.record(None)
                iterations.append(record)
                self._save_iteration_log(record, session_dir)
                logger.info(f"[Iter {iteration}] 目标达成! {record.exit_note}")
                exit_reason = "target_achieved"
                break

            # 4g. 最后一轮不做分析
            if iteration == self.max_iterations - 1:
                record.duration_seconds = time.time() - iter_start
                api_tracker.record(None)
                iterations.append(record)
                self._save_iteration_log(record, session_dir)
                break

            # 4h. 三级容错获取参数建议
            suggestions, method = self._get_parameter_suggestions(
                api_tracker=api_tracker,
                iteration=iteration,
                eval_data=eval_data,
                baseline_snapshot=baseline_snapshot,
                stats_data=stats_data,
                current_params=current_params,
                sim_result=sim_result,
                snapshot_path=snapshot_path,
                yaml_stem=yaml_stem,
                change_ratio=current_change_ratio,
                iteration_history=self._build_iteration_history(iterations),
            )
            api_tracker.record(method)
            record.analysis_method = method
            record.parameter_suggestions = suggestions

            # 4i. 应用参数建议
            if suggestions:
                updated_params = SimulationAnalyzer.apply_suggestions(
                    current_params, suggestions,
                    change_ratio=current_change_ratio,
                )
                current_params = updated_params

            record.duration_seconds = time.time() - iter_start
            iterations.append(record)
            self._save_iteration_log(record, session_dir)

        total_duration = time.time() - overall_start
        report_best_drop = best_drop if best_drop > float("-inf") else 0.0

        result = OptimizationResult(
            success=exit_reason == "target_achieved",
            total_iterations=len(iterations),
            exit_reason=exit_reason,
            best_iteration=best_idx,
            best_drop=report_best_drop,
            best_yaml_path=iterations[best_idx].yaml_path if iterations else None,
            iterations=iterations,
            session_dir=session_dir,
            api_status=api_tracker.api_status,
            api_exhausted_at_iter=api_tracker.exhausted_at_iter,
            total_duration_seconds=total_duration,
        )

        has_any_successful_iter = any(
            it.error is None for it in iterations
        )
        if has_any_successful_iter:
            self._save_final_report(result, baseline_yaml_path, idm_baseline, session_dir)
        else:
            logger.warning("所有迭代均失败，不写 final_report.json (允许重试)")

        return result

    # ------------------------------------------------------------------
    # IDM Baseline 管理 (Session-local)
    # ------------------------------------------------------------------

    def _idm_baseline_path(self, yaml_stem: str) -> str:
        idm_stem = yaml_stem.replace("_standard", "_idm_run1")
        return str(
            self.project_root / "outputs" / "simulation"
            / self.ad_system / idm_stem / "eval.json"
        )

    def _load_idm_baseline(self, yaml_stem: str) -> Optional[Dict]:
        path = self._idm_baseline_path(yaml_stem)
        return self._load_json(path)

    def _save_baseline_snapshot(self, baseline_data: Dict, session_dir: str) -> str:
        path = Path(session_dir) / "idm_baseline_snapshot.json"
        self._save_json(baseline_data, str(path))
        return str(path)

    @staticmethod
    def _update_local_snapshot(snapshot_path: str, eval_data: Dict[str, Any]):
        with open(snapshot_path, "w", encoding="utf-8") as f:
            json.dump(eval_data, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Session 目录
    # ------------------------------------------------------------------

    def _init_session(self, scene_id: str, yaml_stem: str) -> str:
        session_dir = (
            self.project_root / "outputs" / "simulation"
            / self.ad_system / "iteropt_baseline" / scene_id / yaml_stem
        )
        for sub in ("yaml", "logs", "params"):
            (session_dir / sub).mkdir(parents=True, exist_ok=True)
        return str(session_dir)

    # ------------------------------------------------------------------
    # YAML 解析与 Patch
    # ------------------------------------------------------------------

    def _expand_initial_params(self, controller_args: Dict) -> Dict[str, Any]:
        level = controller_args.get("adversarial_level", "standard")
        try:
            from workdir.adversarial_impl.adversarial_config import get_adversarial_config
            params = get_adversarial_config(level)
            d = params.to_dict()
            for k in ("level_name", "level_description", "planning_dt"):
                d.pop(k, None)
        except ImportError:
            logger.warning("adversarial_config 导入失败, 使用 standard 硬编码参数")
            d = {
                "chase_speed_offset": 15.0, "max_accel": 6.0, "max_decel": 6.0,
                "force_overtake_threshold": 6.0, "force_cutin_after_chase": 5.0,
                "force_cutin_after_follow": 4.0, "block_target_offset": -2.0,
                "brake_target_speed": 5.0, "min_adversarial_speed": 2.0,
                "far_distance_threshold": 120.0, "longitudinal_threshold": 8.0,
                "lateral_threshold": 2.5, "close_distance": 15.0,
                "cutin_lead_distance": 8.0, "block_distance": 25.0,
                "ego_safety_distance": 3.0, "ego_approach_speed": 8.0,
                "npc_collision_threshold": 5.0, "max_lane_deviation": 5.0,
                "max_yaw_rate": 0.6, "max_yaw_rate_lateral": 0.8,
                "planning_horizon": 3.0, "attack_freq": 1, "best_k": 5,
                "collision_mode": "allow_ego_contact",
            }

        for k, v in controller_args.items():
            if k not in ("adversarial_level", "initial_speed") and k in d:
                d[k] = v
        return d

    def _generate_iter_yaml(
        self,
        base_yaml_data: Dict,
        updated_params: Dict[str, Any],
        iteration: int,
        session_dir: str,
    ) -> str:
        yaml_data = copy.deepcopy(base_yaml_data)
        for npc_entry in yaml_data.get("plan_list", []):
            old_args = npc_entry[-1] if isinstance(npc_entry[-1], dict) else {}
            new_args = {
                "initial_speed": old_args.get("initial_speed", 3),
                "adversarial_level": old_args.get("adversarial_level", "standard"),
            }
            new_args.update(updated_params)
            npc_entry[-1] = new_args

        yaml_path = Path(session_dir) / "yaml" / f"iter_{iteration:02d}.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True)
        return str(yaml_path)

    # ------------------------------------------------------------------
    # 仿真运行
    # ------------------------------------------------------------------

    def _run_simulation(
        self, yaml_path: str, iteration: int, session_dir: str,
    ) -> Dict[str, Any]:
        session_rel = Path(session_dir).relative_to(
            self.project_root / "outputs" / "simulation" / self.ad_system
        )
        output_name = str(session_rel / f"iter_{iteration:02d}")

        try:
            sim_result = self.sim_runner.run_scenario(
                scenario_path=yaml_path,
                ad_system=self.ad_system,
                ad_cuda=self.ad_cuda,
                sim_cuda=self.sim_cuda,
                skip_video=self.skip_video,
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
    # 三级容错参数建议
    # ------------------------------------------------------------------

    def _get_parameter_suggestions(
        self,
        api_tracker: ApiTracker,
        iteration: int,
        eval_data: Dict,
        baseline_snapshot: Dict,
        stats_data: Optional[Dict],
        current_params: Dict,
        sim_result: Dict,
        snapshot_path: str,
        yaml_stem: str,
        change_ratio: float,
        iteration_history: List[Dict],
    ) -> tuple:
        """返回 (suggestions_dict, analysis_method_str)"""

        # Level 1: LLM API
        if api_tracker.available:
            analysis = self._analyze_with_retry(
                api_tracker=api_tracker,
                iteration=iteration,
                eval_path=sim_result.get("eval_path", ""),
                baseline_path=snapshot_path,
                stats_path=sim_result.get("stats_path"),
                current_params=current_params,
                user_prompt=f"baseline iteropt: {yaml_stem}",
                sim_output_dir=sim_result.get("output_dir"),
                change_ratio=change_ratio,
                iteration_history=iteration_history,
            )
            if analysis is not None and analysis.success:
                return analysis.parameter_suggestions, "llm_api"

        # Level 2: 规则引擎
        if eval_data and (stats_data or eval_data.get("npc_audit")):
            suggestions = self.rule_fallback.analyze(
                eval_data=eval_data,
                baseline_data=baseline_snapshot,
                stats_data=stats_data,
                current_params=current_params,
                iteration=iteration,
            )
            if suggestions:
                return suggestions, "rule_engine"

        # Level 3: 预设升级表
        from .rule_fallback_analyzer import apply_preset_escalation
        suggestions = apply_preset_escalation(current_params, iteration)
        return suggestions, "preset_escalation"

    def _analyze_with_retry(
        self,
        api_tracker: ApiTracker,
        iteration: int,
        **kwargs,
    ):
        kwargs["iteration"] = iteration
        for attempt in range(self.api_retry_max):
            try:
                result = self.analyzer.analyze(**kwargs)
            except Exception as e:
                error_msg = str(e)
                if api_tracker.is_quota_error(error_msg):
                    api_tracker.mark_exhausted(iteration)
                    return None
                logger.warning(f"LLM1 API 异常 (attempt {attempt+1}): {e}")
                if attempt < self.api_retry_max - 1:
                    wait = self.api_retry_backoff ** attempt
                    time.sleep(wait)
                continue

            if result.success:
                return result

            error_msg = result.error or ""
            if api_tracker.is_quota_error(error_msg):
                api_tracker.mark_exhausted(iteration)
                return None
            if api_tracker.is_rate_limit(error_msg):
                wait = self.api_retry_backoff ** attempt
                logger.warning(f"API 限流, {wait:.0f}s 后重试 (attempt {attempt+1})")
                time.sleep(wait)
                continue

            logger.warning(f"LLM1 分析失败: {error_msg}")
            return None

        logger.warning("LLM1 重试全部耗尽")
        return None

    # ------------------------------------------------------------------
    # 日志 & 报告
    # ------------------------------------------------------------------

    @staticmethod
    def _build_iteration_history(iterations: List[IterationRecord]) -> List[Dict]:
        history = []
        for rec in iterations:
            entry: Dict[str, Any] = {
                "iteration": rec.iteration,
                "drop": rec.performance_drop,
                "params": rec.params,
                "suggestions": rec.parameter_suggestions,
            }
            if rec.stats_data:
                for astats in rec.stats_data.values():
                    if isinstance(astats, dict):
                        entry["behavior_distribution"] = astats.get(
                            "behavior_distribution", {}
                        )
                        l2 = astats.get("L2_sat", {})
                        entry["l2_by_type_ratio"] = l2.get("by_type_ratio", {})
                        break
            if rec.eval_data:
                npc_audit = rec.eval_data.get("npc_audit", {})
                for adata in npc_audit.get("per_agent", {}).values():
                    l4s = adata.get("L4_shield", {})
                    entry["l4_shield_ratio"] = l4s.get("ratio", 0)
                    entry["l4_shield_types"] = l4s.get("by_type_ratio", {})
                    break
            history.append(entry)
        return history

    def _save_params_snapshot(self, params: Dict, iteration: int, session_dir: str):
        path = Path(session_dir) / "params" / f"iter_{iteration:02d}_params.json"
        self._save_json(params, str(path))

    def _save_iteration_log(self, record: IterationRecord, session_dir: str):
        path = Path(session_dir) / "logs" / f"iter_{record.iteration:02d}.json"
        self._save_json(record.to_dict(), str(path))

    def _save_final_report(
        self,
        result: OptimizationResult,
        source_yaml: str,
        idm_baseline: Dict,
        session_dir: str,
    ):
        yaml_stem = Path(source_yaml).stem
        scene_id = yaml_stem.split("_1npc_")[0] if "_1npc_" in yaml_stem else "unknown"
        pos_part = yaml_stem.split("_1npc_")[-1].replace("_standard", "") if "_1npc_" in yaml_stem else ""

        report = {
            "source_yaml": source_yaml,
            "scene_id": scene_id,
            "npc_position": pos_part,
            "ad_system": self.ad_system,
            "max_iterations": self.max_iterations,
            "target_drop": self.target_drop,
            "baseline_type": "idm_run1",
            "baseline_source": self._idm_baseline_path(yaml_stem),
            "baseline_hdscore": idm_baseline.get("hdscore"),
            **result.to_dict(),
        }
        path = Path(session_dir) / "final_report.json"
        self._save_json(report, str(path))
        logger.info(f"最终报告: {path}")

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    def _resolve_path(self, path: str) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        return self.project_root / p

    @staticmethod
    def _load_json(path: str) -> Optional[Dict]:
        p = Path(path)
        if not p.exists():
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"JSON 加载失败 {path}: {e}")
            return None

    @staticmethod
    def _save_json(data: Any, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _load_yaml(path: str) -> Optional[Dict]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"YAML 加载失败 {path}: {e}")
            return None


# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Baseline 迭代闭环对抗优化器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  python -m workdir.llm_scenario_selector.baseline_iterative_optimizer \\
      --yaml_path workdir/configs/baseline/scene-0001/scene-0001_1npc_frontleft_standard.yaml \\
      --ad uniad --num_iter 4

  python -m workdir.llm_scenario_selector.baseline_iterative_optimizer \\
      --yaml_path workdir/configs/baseline/scene-0033/scene-0033_1npc_front_standard.yaml \\
      --ad vad --sim_cuda 0 --ad_cuda 1
        """,
    )
    parser.add_argument("--yaml_path", required=True, help="Baseline YAML 文件路径")
    parser.add_argument("--ad", default="uniad", help="AD 系统 (uniad/vad/ltf)")
    parser.add_argument("--ad_cuda", default="0", help="AD CUDA 设备")
    parser.add_argument("--sim_cuda", default="0", help="仿真 CUDA 设备")
    parser.add_argument("--num_iter", type=int, default=DEFAULT_MAX_ITERATIONS, help="最大迭代次数")
    parser.add_argument("--target_drop", type=float, default=TARGET_DROP, help="目标 drop 比例")
    parser.add_argument("--llm1_model", default=None, help="LLM1 模型")
    parser.add_argument("--skip_video", action="store_true", default=True, help="跳过视频生成")
    parser.add_argument("--no_skip_video", dest="skip_video", action="store_false")
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    optimizer = BaselineIterativeOptimizer(
        max_iterations=args.num_iter,
        target_drop=args.target_drop,
        ad_system=args.ad,
        ad_cuda=args.ad_cuda,
        sim_cuda=args.sim_cuda,
        llm1_model=args.llm1_model,
        skip_video=args.skip_video,
    )

    print("=" * 60)
    print("Baseline 迭代闭环对抗优化")
    print(f"  YAML:   {args.yaml_path}")
    print(f"  AD:     {args.ad}")
    print(f"  Target: drop >= {args.target_drop:.0%}")
    print(f"  Max iterations: {args.num_iter}")
    print("=" * 60)

    result = optimizer.run(baseline_yaml_path=args.yaml_path)

    print("\n" + "=" * 60)
    if result.success:
        print("优化成功!")
    else:
        print(f"优化结束 ({result.exit_reason})")
        if result.error:
            print(f"  错误: {result.error}")
    print(f"  实际迭代: {result.total_iterations}")
    print(f"  退出原因: {result.exit_reason}")
    bd = result.best_drop
    print(f"  最佳迭代: #{result.best_iteration} (drop={bd:.2%})")
    print(f"  API 状态: {result.api_status}")
    if result.api_exhausted_at_iter is not None:
        print(f"  API 耗尽于: iter {result.api_exhausted_at_iter}")
    print(f"  Session: {result.session_dir}")
    print(f"  耗时: {result.total_duration_seconds:.1f}s")
    print("=" * 60)

    for it in result.iterations:
        d = it.performance_drop
        method = it.analysis_method or "-"
        status = "OK" if it.error is None else f"ERR"
        note = f" [{it.exit_note}]" if it.exit_note else ""
        print(
            f"  Iter {it.iteration}: drop={d:.2%} method={method} "
            f"[{status}] {it.duration_seconds:.1f}s{note}"
        )

    if result.error and result.total_iterations == 0:
        sys.exit(1)
    has_any_ok = any(it.error is None for it in result.iterations)
    if not has_any_ok and result.total_iterations > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
