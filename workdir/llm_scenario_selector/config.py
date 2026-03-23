# -*- coding: utf-8 -*-
"""
配置模块 - Qwen LLM 场景选择器配置管理

支持通过环境变量或代码进行配置。
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from pathlib import Path


@dataclass
class QwenConfig:
    """Qwen LLM 配置"""
    api_key: Optional[str] = None
    model: str = "qwen-plus"
    base_url: Optional[str] = None
    region: str = "china"  # china, singapore
    temperature: float = 0.3
    max_tokens: int = 2048
    use_dashscope_sdk: bool = False
    
    @classmethod
    def from_env(cls) -> 'QwenConfig':
        """从环境变量加载配置"""
        return cls(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            model=os.getenv("QWEN_MODEL", "qwen-plus"),
            base_url=os.getenv("QWEN_BASE_URL"),
            region=os.getenv("QWEN_REGION", "china"),
            temperature=float(os.getenv("QWEN_TEMPERATURE", "0.3")),
            max_tokens=int(os.getenv("QWEN_MAX_TOKENS", "2048")),
            use_dashscope_sdk=os.getenv("QWEN_USE_SDK", "").lower() == "true"
        )


@dataclass
class SimulationConfig:
    """仿真配置"""
    ad_system: str = "ltf"
    ad_cuda: str = "0"
    max_steps: int = 400
    skip_video: bool = False
    output_base: str = "outputs/simulation"
    
    # 默认配置路径
    base_config: str = "configs/base/hugsim.yaml"
    camera_config: str = "configs/camera/base.yaml"
    kinematic_config: str = "configs/kinematic/hugsim.yaml"
    
    @classmethod
    def from_env(cls) -> 'SimulationConfig':
        """从环境变量加载配置"""
        return cls(
            ad_system=os.getenv("HUGSIM_AD_SYSTEM", "ltf"),
            ad_cuda=os.getenv("HUGSIM_AD_CUDA", "0"),
            max_steps=int(os.getenv("HUGSIM_MAX_STEPS", "400")),
            skip_video=os.getenv("HUGSIM_SKIP_VIDEO", "").lower() == "true",
            output_base=os.getenv("HUGSIM_OUTPUT_BASE", "outputs/simulation")
        )


@dataclass
class ScenarioConfig:
    """场景配置"""
    scenarios_dir: str = "workdir/configs/adversarial_scenarios"
    auto_load: bool = True
    
    @classmethod
    def from_env(cls) -> 'ScenarioConfig':
        """从环境变量加载配置"""
        return cls(
            scenarios_dir=os.getenv("HUGSIM_SCENARIOS_DIR", 
                                    "workdir/configs/adversarial_scenarios"),
            auto_load=os.getenv("HUGSIM_AUTO_LOAD_SCENARIOS", "true").lower() == "true"
        )


@dataclass
class Config:
    """完整配置"""
    qwen: QwenConfig = field(default_factory=QwenConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    project_root: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> 'Config':
        """从环境变量加载完整配置"""
        return cls(
            qwen=QwenConfig.from_env(),
            simulation=SimulationConfig.from_env(),
            scenario=ScenarioConfig.from_env(),
            project_root=os.getenv("HUGSIM_PROJECT_ROOT")
        )
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Config':
        """从字典加载配置"""
        qwen_data = data.get('qwen', {})
        sim_data = data.get('simulation', {})
        scenario_data = data.get('scenario', {})
        
        return cls(
            qwen=QwenConfig(**qwen_data),
            simulation=SimulationConfig(**sim_data),
            scenario=ScenarioConfig(**scenario_data),
            project_root=data.get('project_root')
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'qwen': {
                'model': self.qwen.model,
                'base_url': self.qwen.base_url,
                'region': self.qwen.region,
                'temperature': self.qwen.temperature,
                'max_tokens': self.qwen.max_tokens
            },
            'simulation': {
                'ad_system': self.simulation.ad_system,
                'ad_cuda': self.simulation.ad_cuda,
                'max_steps': self.simulation.max_steps,
                'skip_video': self.simulation.skip_video,
                'output_base': self.simulation.output_base
            },
            'scenario': {
                'scenarios_dir': self.scenario.scenarios_dir,
                'auto_load': self.scenario.auto_load
            },
            'project_root': self.project_root
        }


# ============================================================================
# 环境变量说明
# ============================================================================

ENV_VARS_HELP = """
Qwen LLM 场景选择器 - 环境变量配置说明
========================================

## Qwen API 配置 (必需)

  DASHSCOPE_API_KEY   - DashScope API 密钥 (必需)
                        获取地址: https://dashscope.console.aliyun.com/apiKey

## Qwen 模型配置 (可选)

  QWEN_MODEL          - 默认模型名称
                        可选值: qwen-plus (默认), qwen-max, qwen-turbo, 
                               qwen3-235b-a22b, qwen3-32b, qwq-32b
  LLM0_MODEL          - LLM0 模型 (场景生成/智能路由, 默认使用 QWEN_MODEL)
  LLM1_MODEL          - LLM1 模型 (仿真结果分析, 默认使用 QWEN_MODEL)
  QWEN_BASE_URL       - 自定义 API 地址 (用于代理)
  QWEN_REGION         - API 区域 (china/singapore, 默认: china)
  QWEN_TEMPERATURE    - 生成温度 (默认: 0.3)
  QWEN_MAX_TOKENS     - 最大 token 数 (默认: 2048)
  QWEN_USE_SDK        - 是否使用 DashScope SDK (true/false, 默认: false)

## 仿真配置

  HUGSIM_AD_SYSTEM    - AD 系统 (uniad, vad, ltf, 默认: ltf)
  HUGSIM_AD_CUDA      - CUDA 设备 ID (默认: 0)
  HUGSIM_MAX_STEPS    - 最大仿真步数 (默认: 400)
  HUGSIM_SKIP_VIDEO   - 是否跳过视频生成 (true/false, 默认: false)
  HUGSIM_OUTPUT_BASE  - 输出基础目录 (默认: outputs/simulation)

## 场景配置

  HUGSIM_SCENARIOS_DIR    - 场景配置目录
  HUGSIM_PROJECT_ROOT     - 项目根目录

## 快速开始

  # 1. 设置 API Key
  export DASHSCOPE_API_KEY="sk-xxx"
  
  # 2. 可选: 设置模型
  export QWEN_MODEL="qwen-plus"
  
  # 3. 运行
  python -m workdir.llm_scenario_selector.main "前方车辆急刹"
"""


def print_env_help():
    """打印环境变量帮助信息"""
    print(ENV_VARS_HELP)
