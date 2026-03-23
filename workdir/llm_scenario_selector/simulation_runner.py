# -*- coding: utf-8 -*-
"""
仿真运行器模块 - 执行闭环仿真并生成视频

使用 Popen + 日志文件方式运行 run_adversarial.py，
与手动终端命令行为一致，避免 capture_output 导致的 pipe 死锁。
"""

import json
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

AD_CRASH_CHECK_START = 60  # 开始检测 AD 崩溃的秒数（等模型加载完）
AD_CRASH_POLL_INTERVAL = 5  # 轮询间隔


@dataclass
class SimulationConfig:
    """仿真配置"""
    scenario_path: str
    base_path: str = "configs/sim/nuscenes_base_local.yaml"
    camera_path: str = "configs/sim/nuscenes_camera.yaml"
    kinematic_path: str = "configs/sim/kinematic.yaml"
    ad_system: str = "uniad"
    ad_cuda: str = "0"
    sim_cuda: str = "0"
    max_steps: int = 400
    skip_video: bool = False
    output_name: Optional[str] = None


@dataclass
class SimulationResult:
    """仿真结果"""
    success: bool
    output_path: str
    video_path: Optional[str] = None
    eval_path: Optional[str] = None
    stats_path: Optional[str] = None
    duration_seconds: float = 0.0
    error_message: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "success": self.success,
            "output_path": self.output_path,
            "video_path": self.video_path,
            "eval_path": self.eval_path,
            "stats_path": self.stats_path,
            "duration_seconds": self.duration_seconds,
            "error_message": self.error_message,
            "metrics": self.metrics
        }


class SimulationRunner:
    """
    仿真运行器

    通过 Popen 启动 run_adversarial.py，stdout/stderr 写入日志文件，
    与手动终端命令行为完全一致。
    """

    def __init__(
        self,
        project_root: Optional[str] = None,
        output_base: str = "outputs/simulation",
    ):
        if project_root is None:
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent.parent

        self.project_root = Path(project_root)
        self.output_base = self.project_root / output_base

        self.run_adversarial_script = (
            self.project_root / "workdir" / "adversarial_impl" / "run_adversarial.py"
        )
        if not self.run_adversarial_script.exists():
            logger.warning(f"对抗仿真脚本不存在: {self.run_adversarial_script}")

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def run(self, config: SimulationConfig) -> SimulationResult:
        start_time = datetime.now()

        scenario_path = self._resolve_path(config.scenario_path)
        if not scenario_path.exists():
            return SimulationResult(
                success=False, output_path="",
                error_message=f"场景文件不存在: {scenario_path}",
            )

        output_name = config.output_name or scenario_path.stem
        output_dir = self.output_base / config.ad_system / output_name
        output_dir.mkdir(parents=True, exist_ok=True)

        cmd = self._build_command(config, scenario_path)
        env = self._build_env(config)

        logger.info(f"启动仿真: {output_name}")
        logger.debug(f"命令: {' '.join(cmd)}")
        logger.debug(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '(unset)')}")

        log_path = output_dir / "sim_runner.log"

        process: Optional[subprocess.Popen] = None
        try:
            with open(log_path, "w") as log_f:
                process = subprocess.Popen(
                    cmd,
                    cwd=str(self.project_root),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )

                exit_code = self._wait_for_completion(process, output_dir)

            duration = (datetime.now() - start_time).total_seconds()

            if exit_code != 0:
                err_tail = self._read_log_tail(log_path, 30)
                logger.error(f"仿真退出码 {exit_code}")
                return SimulationResult(
                    success=False,
                    output_path=str(output_dir),
                    duration_seconds=duration,
                    error_message=f"退出码 {exit_code}\n{err_tail}",
                )

            return self._collect_results(output_dir, duration)

        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds()
            if process is not None:
                self._kill_tree(process)
            self._cleanup_pipes(output_dir)
            return SimulationResult(
                success=False,
                output_path=str(output_dir),
                duration_seconds=duration,
                error_message=str(e),
            )

    def run_scenario(
        self,
        scenario_path: str,
        ad_system: str = "ltf",
        ad_cuda: str = "0",
        sim_cuda: str = "0",
        max_steps: int = 400,
        skip_video: bool = False,
        output_name: Optional[str] = None,
    ) -> SimulationResult:
        config = SimulationConfig(
            scenario_path=scenario_path,
            ad_system=ad_system,
            ad_cuda=ad_cuda,
            sim_cuda=sim_cuda,
            max_steps=max_steps,
            skip_video=skip_video,
            output_name=output_name,
        )
        return self.run(config)

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _resolve_path(self, path: str) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        return self.project_root / p

    def _build_command(
        self, config: SimulationConfig, scenario_path: Path,
    ) -> List[str]:
        cmd = [
            sys.executable,
            str(self.run_adversarial_script),
            "--scenario_path", str(scenario_path),
            "--base_path", str(self._resolve_path(config.base_path)),
            "--camera_path", str(self._resolve_path(config.camera_path)),
            "--kinematic_path", str(self._resolve_path(config.kinematic_path)),
            "--ad", config.ad_system,
            "--ad_cuda", config.ad_cuda,
            "--max_steps", str(config.max_steps),
        ]
        if config.skip_video:
            cmd.append("--skip_video")
        if config.output_name:
            cmd.extend(["--output_name", config.output_name])
        return cmd

    def _build_env(self, config: SimulationConfig) -> Dict[str, str]:
        """构建子进程环境，显式设置 CUDA_VISIBLE_DEVICES。"""
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = config.sim_cuda
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def _wait_for_completion(
        self,
        process: subprocess.Popen,
        output_dir: Path,
    ) -> int:
        """
        轮询等待子进程自然结束，不设时间超时。

        仿真运行时间由 --max_steps 控制，此处只负责：
          1. 等待 run_adversarial.py 正常退出
          2. 检测 AD 客户端崩溃（output.txt 中出现 Traceback）
             → 主动终止进程树，避免 named pipe 死锁
        """
        start = time.time()
        ad_output = output_dir / "output.txt"
        ad_crash_detected = False
        last_progress_log = start

        while True:
            rc = process.poll()
            if rc is not None:
                return rc

            elapsed = time.time() - start

            if not ad_crash_detected and ad_output.exists() and elapsed > AD_CRASH_CHECK_START:
                try:
                    txt = ad_output.read_text(errors="replace")
                    if "Traceback" in txt and "Error" in txt:
                        logger.warning("检测到 AD 客户端崩溃, 等待仿真进程自行退出...")
                        ad_crash_detected = True
                except (OSError, UnicodeDecodeError):
                    pass

            if ad_crash_detected:
                if process.poll() is None:
                    time.sleep(2)
                    if process.poll() is not None:
                        return process.returncode
                    for _ in range(30):
                        time.sleep(2)
                        if process.poll() is not None:
                            return process.returncode
                    logger.warning("仿真进程未响应 AD 崩溃, 强制终止")
                    self._kill_tree(process)
                    self._cleanup_pipes(output_dir)
                    crash_lines = ""
                    try:
                        txt = ad_output.read_text(errors="replace")
                        crash_lines = txt.split("Traceback")[-1][:500]
                    except Exception:
                        pass
                    raise RuntimeError(f"AD 客户端崩溃:\nTraceback{crash_lines}")

            now = time.time()
            if now - last_progress_log >= 120:
                logger.debug(f"仿真运行中... {elapsed:.0f}s")
                last_progress_log = now

            time.sleep(AD_CRASH_POLL_INTERVAL)

    @staticmethod
    def _kill_tree(process: subprocess.Popen):
        """杀掉整个进程组（包括 AD 客户端子进程）。"""
        try:
            pgid = os.getpgid(process.pid)
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(2)
            os.killpg(pgid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
        try:
            process.kill()
            process.wait(timeout=5)
        except Exception:
            pass

    @staticmethod
    def _cleanup_pipes(output_dir: Path):
        """删除残留的 named pipe，防止后续运行死锁。"""
        for name in ("obs_pipe", "plan_pipe"):
            pipe = output_dir / name
            try:
                if pipe.exists():
                    pipe.unlink()
            except OSError:
                pass

    @staticmethod
    def _read_log_tail(log_path: Path, n: int = 30) -> str:
        try:
            lines = log_path.read_text(errors="replace").splitlines()
            return "\n".join(lines[-n:])
        except Exception:
            return ""

    def _collect_results(
        self, output_dir: Path, duration: float,
    ) -> SimulationResult:
        eval_path = output_dir / "eval.json"
        video_path = output_dir / "video.mp4"
        stats_path = output_dir / "adversarial_stats.json"

        if not eval_path.exists():
            err_tail = self._read_log_tail(output_dir / "sim_runner.log", 20)
            return SimulationResult(
                success=False,
                output_path=str(output_dir),
                duration_seconds=duration,
                error_message=f"仿真未生成 eval.json\n{err_tail}",
            )

        metrics: Dict[str, Any] = {}
        try:
            with open(eval_path, "r") as f:
                metrics["eval"] = json.load(f)
        except Exception as e:
            return SimulationResult(
                success=False,
                output_path=str(output_dir),
                duration_seconds=duration,
                error_message=f"读取评估结果失败: {e}",
            )

        if stats_path.exists():
            try:
                with open(stats_path, "r") as f:
                    metrics["adversarial_stats"] = json.load(f)
            except Exception as e:
                logger.warning(f"读取对抗统计失败: {e}")

        return SimulationResult(
            success=True,
            output_path=str(output_dir),
            video_path=str(video_path) if video_path.exists() else None,
            eval_path=str(eval_path),
            stats_path=str(stats_path) if stats_path.exists() else None,
            duration_seconds=duration,
            metrics=metrics,
        )

    def list_available_scenarios(
        self, scenarios_dir: str = "workdir/configs/adversarial_scenarios",
    ) -> List[str]:
        dir_path = self._resolve_path(scenarios_dir)
        if not dir_path.exists():
            return []
        scenarios = []
        for f in dir_path.glob("*.yaml"):
            scenarios.append(str(f))
        for f in dir_path.glob("*.yml"):
            scenarios.append(str(f))
        return sorted(scenarios)

    def get_output_info(self, output_path: str) -> Dict[str, Any]:
        output_dir = Path(output_path)
        if not output_dir.exists():
            return {"exists": False}
        info = {"exists": True, "path": str(output_dir), "files": []}
        for f in output_dir.iterdir():
            if f.is_file():
                info["files"].append({
                    "name": f.name,
                    "size": f.stat().st_size,
                    "modified": datetime.fromtimestamp(
                        f.stat().st_mtime
                    ).isoformat(),
                })
        return info
