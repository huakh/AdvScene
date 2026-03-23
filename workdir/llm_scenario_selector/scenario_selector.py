# -*- coding: utf-8 -*-
"""
场景选择器模块 - 使用 Qwen LLM 选择对抗场景

功能：
1. 读取所有可用的场景配置文件
2. 构建场景描述索引
3. 使用 Qwen 根据用户输入选择最合适的场景
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from pathlib import Path

import yaml

from .llm_client import QwenClient, LLMResponse

logger = logging.getLogger(__name__)


@dataclass
class ScenarioInfo:
    """场景信息数据类"""
    file_path: str
    name: str
    description: str
    scene_name: str
    mode: str
    npc_count: int
    behavior_types: List[str]
    tags: List[str] = field(default_factory=list)
    raw_config: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "file_path": self.file_path,
            "name": self.name,
            "description": self.description,
            "scene_name": self.scene_name,
            "mode": self.mode,
            "npc_count": self.npc_count,
            "behavior_types": self.behavior_types,
            "tags": self.tags
        }


@dataclass
class SelectionResult:
    """场景选择结果"""
    scenario: ScenarioInfo
    confidence: float
    reasoning: str
    alternatives: List[ScenarioInfo] = field(default_factory=list)


class ScenarioSelector:
    """
    场景选择器
    
    使用 Qwen LLM 根据用户的自然语言描述选择最合适的对抗场景。
    """
    
    SYSTEM_PROMPT = """你是一个自动驾驶仿真场景选择专家。你的任务是根据用户的描述，从可用的对抗场景列表中选择最合适的场景。

## 场景类型说明

对抗场景用于测试自动驾驶系统的安全性，主要包括以下类型：

1. **前方急刹 (front_brake)**: NPC 车辆在 Ego 车前方突然刹车
2. **后方追尾 (rear_chase)**: NPC 车辆从后方高速逼近
3. **侧方别车 (side_cutin)**: NPC 车辆从侧方切入 Ego 车道
4. **多车围堵 (multi_block)**: 多个 NPC 车辆协同围堵 Ego 车
5. **十字路口 (intersection)**: 十字路口的危险场景
6. **紧急避障 (emergency_avoid)**: 突发障碍物需要紧急避让

## 输出格式

请以 JSON 格式返回你的选择结果：
```json
{
    "selected_scenario": "场景文件名 (不含路径)",
    "confidence": 0.95,
    "reasoning": "选择这个场景的理由...",
    "alternatives": ["备选场景1", "备选场景2"]
}
```

注意：
- confidence 是 0-1 之间的浮点数，表示你对选择的信心
- 如果没有完全匹配的场景，选择最接近的并在 reasoning 中说明
- alternatives 最多列出 2 个备选场景
"""
    
    def __init__(self, 
                 llm_client: QwenClient,
                 scenarios_dir: str,
                 auto_load: bool = True):
        """
        初始化场景选择器
        
        Args:
            llm_client: Qwen LLM 客户端
            scenarios_dir: 场景配置目录路径
            auto_load: 是否自动加载场景
        """
        self.llm_client = llm_client
        self.scenarios_dir = Path(scenarios_dir)
        self.scenarios: Dict[str, ScenarioInfo] = {}
        
        if auto_load:
            self.load_scenarios()
    
    def load_scenarios(self) -> int:
        """
        加载所有场景配置文件
        
        Returns:
            int: 加载的场景数量
        """
        self.scenarios.clear()
        
        if not self.scenarios_dir.exists():
            logger.warning(f"场景目录不存在: {self.scenarios_dir}")
            return 0
        
        yaml_files = list(self.scenarios_dir.glob("*.yaml")) + list(self.scenarios_dir.glob("*.yml"))
        
        for yaml_file in yaml_files:
            try:
                scenario = self._parse_scenario_file(yaml_file)
                if scenario:
                    self.scenarios[scenario.name] = scenario
                    logger.info(f"加载场景: {scenario.name}")
            except Exception as e:
                logger.error(f"解析场景文件失败 {yaml_file}: {e}")
        
        logger.info(f"共加载 {len(self.scenarios)} 个场景")
        return len(self.scenarios)
    
    def _parse_scenario_file(self, file_path: Path) -> Optional[ScenarioInfo]:
        """解析场景配置文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        if not config:
            return None
        
        # 提取基本信息
        name = file_path.stem
        scene_name = config.get('scene_name', 'unknown')
        mode = config.get('mode', 'adversarial_test')
        
        # 提取 NPC 信息
        plan_list = config.get('plan_list', [])
        npc_count = len(plan_list)
        
        # 提取行为类型
        behavior_types = []
        for npc in plan_list:
            if len(npc) > 6:
                controller_type = npc[6]
                if controller_type not in behavior_types:
                    behavior_types.append(controller_type)
        
        # 提取描述和标签
        description = config.get('description', self._generate_description(config))
        tags = config.get('tags', self._extract_tags(config))
        
        return ScenarioInfo(
            file_path=str(file_path),
            name=name,
            description=description,
            scene_name=scene_name,
            mode=mode,
            npc_count=npc_count,
            behavior_types=behavior_types,
            tags=tags,
            raw_config=config
        )
    
    def _generate_description(self, config: Dict) -> str:
        """根据配置生成场景描述"""
        parts = []
        
        scene_name = config.get('scene_name', '')
        if scene_name:
            parts.append(f"场景: {scene_name}")
        
        plan_list = config.get('plan_list', [])
        if plan_list:
            parts.append(f"包含 {len(plan_list)} 个 NPC 车辆")
            
            # 分析 NPC 配置
            controllers = {}
            for npc in plan_list:
                if len(npc) > 6:
                    ctrl = npc[6]
                    controllers[ctrl] = controllers.get(ctrl, 0) + 1
            
            if controllers:
                ctrl_desc = ", ".join([f"{v}个{k}" for k, v in controllers.items()])
                parts.append(f"控制器: {ctrl_desc}")
        
        return "; ".join(parts) if parts else "未知场景"
    
    def _extract_tags(self, config: Dict) -> List[str]:
        """提取场景标签"""
        tags = []
        
        plan_list = config.get('plan_list', [])
        npc_count = len(plan_list)
        
        if npc_count == 1:
            tags.append("single_npc")
        elif npc_count == 2:
            tags.append("dual_npc")
        else:
            tags.append("multi_npc")
        
        # 根据控制器类型添加标签
        for npc in plan_list:
            if len(npc) > 6:
                ctrl = npc[6]
                if "Adversarial" in ctrl:
                    tags.append("adversarial")
                if "IDM" in ctrl:
                    tags.append("idm")
        
        return list(set(tags))
    
    def select(self, user_input: str) -> SelectionResult:
        """
        根据用户输入选择场景
        
        Args:
            user_input: 用户的自然语言描述
            
        Returns:
            SelectionResult: 选择结果
        """
        if not self.scenarios:
            raise ValueError("没有可用的场景。请先调用 load_scenarios() 加载场景。")
        
        # 构建场景列表提示
        scenarios_list = self._build_scenarios_prompt()
        
        # 构建用户消息
        user_message = f"""## 可用场景列表

{scenarios_list}

## 用户需求

{user_input}

请选择最合适的场景并以 JSON 格式返回结果。"""
        
        # 调用 Qwen LLM
        response = self.llm_client.chat(
            message=user_message,
            system_prompt=self.SYSTEM_PROMPT,
            temperature=0.3  # 降低温度以获得更确定的结果
        )
        
        # 解析响应
        return self._parse_llm_response(response)
    
    def _build_scenarios_prompt(self) -> str:
        """构建场景列表提示"""
        lines = []
        for i, (name, scenario) in enumerate(self.scenarios.items(), 1):
            lines.append(f"{i}. **{name}**")
            lines.append(f"   - 描述: {scenario.description}")
            lines.append(f"   - NPC数量: {scenario.npc_count}")
            lines.append(f"   - 行为类型: {', '.join(scenario.behavior_types)}")
            lines.append(f"   - 标签: {', '.join(scenario.tags)}")
            lines.append("")
        return "\n".join(lines)
    
    def _parse_llm_response(self, response: LLMResponse) -> SelectionResult:
        """解析 LLM 响应"""
        content = response.content
        
        # 尝试从响应中提取 JSON
        try:
            # 查找 JSON 块
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                json_str = content[json_start:json_end].strip()
            elif "{" in content:
                json_start = content.find("{")
                json_end = content.rfind("}") + 1
                json_str = content[json_start:json_end]
            else:
                raise ValueError("响应中未找到 JSON")
            
            result = json.loads(json_str)
            
            # 获取选中的场景
            selected_name = result.get("selected_scenario", "")
            # 移除可能的路径和扩展名
            selected_name = Path(selected_name).stem
            
            if selected_name not in self.scenarios:
                # 尝试模糊匹配
                for name in self.scenarios:
                    if selected_name.lower() in name.lower() or name.lower() in selected_name.lower():
                        selected_name = name
                        break
            
            if selected_name not in self.scenarios:
                # 回退到第一个场景
                selected_name = list(self.scenarios.keys())[0]
                logger.warning(f"未找到匹配场景，使用默认场景: {selected_name}")
            
            scenario = self.scenarios[selected_name]
            
            # 获取备选场景
            alternatives = []
            for alt_name in result.get("alternatives", [])[:2]:
                alt_name = Path(alt_name).stem
                if alt_name in self.scenarios:
                    alternatives.append(self.scenarios[alt_name])
            
            return SelectionResult(
                scenario=scenario,
                confidence=float(result.get("confidence", 0.5)),
                reasoning=result.get("reasoning", ""),
                alternatives=alternatives
            )
            
        except Exception as e:
            logger.error(f"解析 LLM 响应失败: {e}")
            logger.debug(f"原始响应: {content}")
            
            # 回退：返回第一个场景
            first_scenario = list(self.scenarios.values())[0]
            return SelectionResult(
                scenario=first_scenario,
                confidence=0.3,
                reasoning=f"LLM 响应解析失败，使用默认场景。原始响应: {content[:200]}...",
                alternatives=[]
            )
    
    def list_scenarios(self) -> List[ScenarioInfo]:
        """列出所有可用场景"""
        return list(self.scenarios.values())
    
    def get_scenario(self, name: str) -> Optional[ScenarioInfo]:
        """根据名称获取场景"""
        return self.scenarios.get(name)
    
    def add_scenario(self, file_path: str) -> Optional[ScenarioInfo]:
        """添加新的场景文件"""
        scenario = self._parse_scenario_file(Path(file_path))
        if scenario:
            self.scenarios[scenario.name] = scenario
        return scenario
