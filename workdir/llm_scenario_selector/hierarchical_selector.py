# -*- coding: utf-8 -*-
"""
分层场景选择器 - 两阶段 LLM 场景选择

流程:
1. 用户自然语言描述需求
2. LLM 查询 scene_detailed_descriptions.json 找到最合适的 scene
3. 在 configs/raw/{scene_id}/ 目录下查找可用的 yaml 配置
4. 根据用户描述的 NPC 配置和对抗强度选择具体的 yaml 文件
5. 返回选中的配置文件路径，用于闭环仿真
"""

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import yaml

logger = logging.getLogger(__name__)


# ============================================================================
# YAML 文件命名规范
# ============================================================================
"""
命名格式: {scene_id}_{npc_count}npc_{position_layout}_{intensity}.yaml

组成部分:
1. scene_id: 场景ID (如 scene-0167)
2. npc_count: NPC数量 (1npc, 2npc, 3npc)
3. position_layout: NPC位置布局 (8方位标签, 多车用 - 连接)
   - 标签: front, rear, left, right, frontleft, frontright, rearleft, rearright
   - 单车示例: front, rear, left, frontleft
   - 双车示例: front-rear, front-left, left-right, front-rearleft
   - 三车示例: front-left-rear, front-frontright-rear
4. intensity: 对抗强度
   - mild: 温和 (初步验证)
   - standard: 标准 (日常测试)
   - aggressive: 激进 (压力测试)
   - extreme: 极端 (边界测试)

示例:
- scene-0167_1npc_front_mild.yaml
- scene-0167_1npc_left_standard.yaml
- scene-0167_2npc_front-rear_aggressive.yaml
- scene-0001_2npc_front-left_extreme.yaml
- scene-0019_3npc_front-left-rear_standard.yaml
"""


@dataclass
class SceneInfo:
    """场景静态信息（来自 scene_detailed_descriptions.json）"""
    scene_id: str
    location: str
    ego_behavior: Dict[str, Any]
    intersections: Dict[str, int]
    traffic_facilities: Dict[str, int]
    original_description: str
    detailed_description: str
    llm_prompt: str
    
    def matches_query(self, query: str) -> float:
        """计算与查询的匹配度（简单关键词匹配）"""
        query_lower = query.lower()
        score = 0.0
        
        # 主车行为匹配
        maneuver = self.ego_behavior.get('maneuver', '').lower()
        if '左转' in query and '左' in maneuver:
            score += 0.3
        if '右转' in query and '右' in maneuver:
            score += 0.3
        if '直行' in query and '直行' in maneuver:
            score += 0.3
        if '掉头' in query and '掉头' in maneuver:
            score += 0.3
        
        # 路口类型匹配
        if 'T型' in query or 't型' in query:
            if 'T型路口' in self.intersections:
                score += 0.2
        if '十字' in query:
            if '十字路口' in self.intersections:
                score += 0.2
        
        # 交通设施匹配
        if '红绿灯' in query or '信号灯' in query:
            if self.traffic_facilities.get('traffic_lights', 0) > 0:
                score += 0.15
        if '人行道' in query or '人行横道' in query:
            if self.traffic_facilities.get('ped_crossings', 0) > 0:
                score += 0.15
        
        return score


@dataclass 
class ConfigInfo:
    """YAML 配置文件信息"""
    file_path: str
    file_name: str
    scene_id: str
    npc_count: int
    position_layout: str
    intensity: str
    raw_config: Dict[str, Any] = field(default_factory=dict)
    
    # 解析后的详细信息
    npc_positions: List[str] = field(default_factory=list)  # [front, rear, side-left, ...]
    adversarial_levels: List[str] = field(default_factory=list)  # 每个NPC的对抗等级
    
    def to_dict(self) -> Dict:
        return {
            'file_path': self.file_path,
            'file_name': self.file_name,
            'scene_id': self.scene_id,
            'npc_count': self.npc_count,
            'position_layout': self.position_layout,
            'intensity': self.intensity,
            'npc_positions': self.npc_positions,
            'adversarial_levels': self.adversarial_levels
        }


@dataclass
class SelectionResult:
    """选择结果"""
    scene_info: SceneInfo
    config_info: ConfigInfo
    confidence: float
    reasoning: str
    alternatives: List[ConfigInfo] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            'scene_id': self.scene_info.scene_id,
            'config_file': self.config_info.file_path,
            'scene_description': self.scene_info.detailed_description,
            'npc_count': self.config_info.npc_count,
            'position_layout': self.config_info.position_layout,
            'intensity': self.config_info.intensity,
            'confidence': self.confidence,
            'reasoning': self.reasoning,
            'alternatives': [c.file_name for c in self.alternatives]
        }


class HierarchicalScenarioSelector:
    """
    分层场景选择器
    
    两阶段选择:
    1. 根据场景静态信息选择最合适的 scene
    2. 根据 NPC 配置需求选择具体的 yaml 配置文件
    """
    
    # 位置关键词映射
    POSITION_KEYWORDS = {
        'front': ['前方', '前面', '前车', 'front'],
        'rear': ['后方', '后面', '后车', '追尾', 'rear', 'behind'],
        'side': ['侧方', '侧面', '旁边', '别车', 'side'],
        'side-left': ['左侧', '左边'],
        'side-right': ['右侧', '右边'],
    }
    
    # 强度关键词映射
    INTENSITY_KEYWORDS = {
        'mild': ['温和', '轻微', '初步', 'mild', 'gentle'],
        'standard': ['标准', '普通', '正常', 'standard', 'normal'],
        'aggressive': ['激进', '激烈', '强烈', 'aggressive', 'intense'],
        'extreme': ['极端', '极限', '最强', 'extreme', 'maximum'],
    }
    
    # NPC数量关键词
    NPC_COUNT_KEYWORDS = {
        1: ['一辆', '1辆', '单车', 'one', 'single'],
        2: ['两辆', '2辆', '双车', 'two', 'dual'],
        3: ['三辆', '3辆', 'three', 'triple'],
    }
    
    def __init__(self,
                 scene_descriptions_path: str,
                 configs_dir: str,
                 llm_client=None):
        """
        初始化选择器
        
        Args:
            scene_descriptions_path: scene_detailed_descriptions.json 路径
            configs_dir: configs/raw 目录路径
            llm_client: LLM 客户端（可选，用于更智能的选择）
        """
        self.scene_descriptions_path = Path(scene_descriptions_path)
        self.configs_dir = Path(configs_dir)
        self.llm_client = llm_client
        
        self.scenes: Dict[str, SceneInfo] = {}
        self.configs: Dict[str, List[ConfigInfo]] = {}  # scene_id -> configs
        
        self._loaded = False
    
    def load(self):
        """加载所有数据"""
        if self._loaded:
            return
        
        self._load_scene_descriptions()
        self._load_configs()
        self._loaded = True
    
    def _load_scene_descriptions(self):
        """加载场景描述"""
        if not self.scene_descriptions_path.exists():
            logger.warning(f"场景描述文件不存在: {self.scene_descriptions_path}")
            return
        
        with open(self.scene_descriptions_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for item in data:
            scene_id = item['scene_id']
            self.scenes[scene_id] = SceneInfo(
                scene_id=scene_id,
                location=item.get('location', ''),
                ego_behavior=item.get('ego_behavior', {}),
                intersections=item.get('intersections', {}),
                traffic_facilities=item.get('traffic_facilities', {}),
                original_description=item.get('original_description', ''),
                detailed_description=item.get('detailed_description', ''),
                llm_prompt=item.get('llm_prompt', '')
            )
        
        logger.info(f"加载了 {len(self.scenes)} 个场景描述")
    
    def _load_configs(self):
        """加载配置文件"""
        if not self.configs_dir.exists():
            logger.warning(f"配置目录不存在: {self.configs_dir}")
            return
        
        for scene_dir in self.configs_dir.iterdir():
            if not scene_dir.is_dir():
                continue
            
            scene_id = scene_dir.name
            self.configs[scene_id] = []
            
            for yaml_file in scene_dir.glob('*.yaml'):
                config_info = self._parse_config_file(yaml_file, scene_id)
                if config_info:
                    self.configs[scene_id].append(config_info)
        
        total_configs = sum(len(c) for c in self.configs.values())
        logger.info(f"加载了 {len(self.configs)} 个场景的 {total_configs} 个配置文件")
    
    def _parse_config_file(self, file_path: Path, scene_id: str) -> Optional[ConfigInfo]:
        """解析配置文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            if not config:
                return None
            
            # 解析文件名
            file_name = file_path.stem
            parsed = self._parse_filename(file_name, scene_id)
            
            # 解析 plan_list 获取 NPC 信息
            plan_list = config.get('plan_list', [])
            npc_count = len(plan_list)
            
            npc_positions = []
            adversarial_levels = []
            
            for npc in plan_list:
                if len(npc) >= 8 and isinstance(npc[7], dict):
                    level = npc[7].get('adversarial_level', 'standard')
                    adversarial_levels.append(level)
                else:
                    adversarial_levels.append('standard')
                
                # 根据位置判断 NPC 方位（简单判断）
                if len(npc) >= 2:
                    a, b = npc[0], npc[1]  # NPC 相对于 ego 的位置
                    pos = self._determine_position(a, b)
                    npc_positions.append(pos)
            
            return ConfigInfo(
                file_path=str(file_path),
                file_name=file_name,
                scene_id=scene_id,
                npc_count=npc_count if npc_count > 0 else parsed.get('npc_count', 0),
                position_layout=parsed.get('position_layout', '-'.join(npc_positions) if npc_positions else 'unknown'),
                intensity=parsed.get('intensity', self._determine_intensity(adversarial_levels)),
                raw_config=config,
                npc_positions=npc_positions,
                adversarial_levels=adversarial_levels
            )
        except Exception as e:
            logger.error(f"解析配置文件失败 {file_path}: {e}")
            return None
    
    def _parse_filename(self, filename: str, scene_id: str) -> Dict[str, Any]:
        """解析文件名提取信息"""
        result = {
            'scene_id': scene_id,
            'npc_count': 0,
            'position_layout': 'unknown',
            'intensity': 'standard'
        }
        
        # 尝试匹配标准格式: scene-0167_2npc_front-rear_aggressive
        pattern = r'.*?(\d+)npc_([a-z\-]+)_(\w+)'
        match = re.search(pattern, filename.lower())
        if match:
            result['npc_count'] = int(match.group(1))
            result['position_layout'] = match.group(2)
            result['intensity'] = match.group(3)
        
        return result
    
    def _determine_position(self, a: float, b: float) -> str:
        """
        根据相对位置判断 NPC 方位 (v32.1 修复)
        
        Args:
            a: 横向偏移（正=右，负=左）
            b: 纵向偏移（正=前方，负=后方）
        
        Returns:
            位置标签
        """
        is_side = abs(a) > 3      # 横向偏移大
        is_front = b > 2          # 在前方
        is_rear = b < -2          # 在后方
        
        # 组合判断
        if is_side and is_front:
            return 'front'  # 前方侧向 → 归类为 front
        elif is_side and is_rear:
            return 'rear'   # 后方侧向 → 归类为 rear
        elif is_side:
            return 'side'   # 纯侧方
        elif is_front:
            return 'front'  # 正前方
        elif is_rear:
            return 'rear'   # 正后方
        else:
            return 'near'   # 靠近
    
    def _determine_intensity(self, levels: List[str]) -> str:
        """根据各 NPC 的对抗等级确定整体强度"""
        if not levels:
            return 'standard'
        
        # 取最高强度
        intensity_order = ['mild', 'standard', 'aggressive', 'extreme']
        max_idx = 0
        for level in levels:
            if level in intensity_order:
                idx = intensity_order.index(level)
                max_idx = max(max_idx, idx)
        
        return intensity_order[max_idx]
    
    def _extract_requirements(self, query: str) -> Dict[str, Any]:
        """从用户查询中提取需求"""
        query_lower = query.lower()
        requirements = {
            'npc_count': None,
            'positions': [],
            'intensity': None,
            'ego_behavior': None,
            'intersection_type': None,
            'traffic_facilities': []
        }
        
        # 提取 NPC 数量
        for count, keywords in self.NPC_COUNT_KEYWORDS.items():
            for kw in keywords:
                if kw in query_lower or kw in query:
                    requirements['npc_count'] = count
                    break
        
        # 提取位置需求
        for pos, keywords in self.POSITION_KEYWORDS.items():
            for kw in keywords:
                if kw in query_lower or kw in query:
                    if pos not in requirements['positions']:
                        requirements['positions'].append(pos)
        
        # 提取强度需求
        for intensity, keywords in self.INTENSITY_KEYWORDS.items():
            for kw in keywords:
                if kw in query_lower or kw in query:
                    requirements['intensity'] = intensity
                    break
        
        # 提取主车行为
        if '左转' in query:
            requirements['ego_behavior'] = 'left_turn'
        elif '右转' in query:
            requirements['ego_behavior'] = 'right_turn'
        elif '直行' in query:
            requirements['ego_behavior'] = 'straight'
        elif '掉头' in query:
            requirements['ego_behavior'] = 'u_turn'
        
        # 提取路口类型
        if 'T型' in query or 't型' in query:
            requirements['intersection_type'] = 'T型路口'
        elif '十字' in query:
            requirements['intersection_type'] = '十字路口'
        
        # 提取交通设施
        if '红绿灯' in query or '信号灯' in query:
            requirements['traffic_facilities'].append('traffic_lights')
        if '人行道' in query or '人行横道' in query:
            requirements['traffic_facilities'].append('ped_crossings')
        
        return requirements
    
    def select_scene(self, query: str, requirements: Dict = None) -> List[Tuple[SceneInfo, float]]:
        """
        第一阶段: 选择最合适的场景
        
        Args:
            query: 用户查询
            requirements: 已提取的需求（可选）
            
        Returns:
            排序后的 (场景, 匹配分数) 列表
        """
        if not self._loaded:
            self.load()
        
        if requirements is None:
            requirements = self._extract_requirements(query)
        
        scored_scenes = []
        
        for scene_id, scene in self.scenes.items():
            score = 0.0
            
            # 检查是否有对应的配置
            if scene_id not in self.configs or not self.configs[scene_id]:
                continue  # 跳过没有配置的场景
            
            # 主车行为匹配
            maneuver = scene.ego_behavior.get('maneuver', '')
            if requirements.get('ego_behavior'):
                if requirements['ego_behavior'] == 'left_turn' and '左' in maneuver:
                    score += 0.35
                elif requirements['ego_behavior'] == 'right_turn' and '右' in maneuver:
                    score += 0.35
                elif requirements['ego_behavior'] == 'straight' and '直行' in maneuver:
                    score += 0.35
                elif requirements['ego_behavior'] == 'u_turn' and '掉头' in maneuver:
                    score += 0.35
            
            # 路口类型匹配
            if requirements.get('intersection_type'):
                if requirements['intersection_type'] in scene.intersections:
                    score += 0.25
            
            # 交通设施匹配
            for facility in requirements.get('traffic_facilities', []):
                if scene.traffic_facilities.get(facility, 0) > 0:
                    score += 0.1
            
            # 基于文本的匹配分数
            score += scene.matches_query(query) * 0.3
            
            if score > 0:
                scored_scenes.append((scene, score))
        
        # 按分数降序排序
        scored_scenes.sort(key=lambda x: x[1], reverse=True)
        
        return scored_scenes[:10]  # 返回前 10 个
    
    def select_config(self, scene_id: str, query: str, 
                      requirements: Dict = None) -> List[Tuple[ConfigInfo, float]]:
        """
        第二阶段: 选择最合适的配置文件
        
        Args:
            scene_id: 场景 ID
            query: 用户查询
            requirements: 已提取的需求（可选）
            
        Returns:
            排序后的 (配置, 匹配分数) 列表
        """
        if not self._loaded:
            self.load()
        
        if requirements is None:
            requirements = self._extract_requirements(query)
        
        if scene_id not in self.configs:
            return []
        
        scored_configs = []
        
        for config in self.configs[scene_id]:
            score = 0.0
            
            # NPC 数量匹配
            if requirements.get('npc_count'):
                if config.npc_count == requirements['npc_count']:
                    score += 0.3
                elif abs(config.npc_count - requirements['npc_count']) == 1:
                    score += 0.1
            
            # 位置匹配
            req_positions = requirements.get('positions', [])
            if req_positions:
                matched_positions = 0
                for req_pos in req_positions:
                    for npc_pos in config.npc_positions:
                        if req_pos in npc_pos or npc_pos in req_pos:
                            matched_positions += 1
                            break
                score += 0.3 * (matched_positions / len(req_positions))
            
            # 强度匹配
            if requirements.get('intensity'):
                if config.intensity == requirements['intensity']:
                    score += 0.3
                else:
                    # 相邻强度也给部分分
                    intensity_order = ['mild', 'standard', 'aggressive', 'extreme']
                    try:
                        req_idx = intensity_order.index(requirements['intensity'])
                        cfg_idx = intensity_order.index(config.intensity)
                        if abs(req_idx - cfg_idx) == 1:
                            score += 0.15
                    except ValueError:
                        pass
            
            # 基础分（有配置就加分）
            score += 0.1
            
            scored_configs.append((config, score))
        
        # 按分数降序排序
        scored_configs.sort(key=lambda x: x[1], reverse=True)
        
        return scored_configs
    
    def select(self, query: str) -> Optional[SelectionResult]:
        """
        完整的两阶段选择
        
        Args:
            query: 用户自然语言查询
            
        Returns:
            选择结果，失败返回 None
        """
        if not self._loaded:
            self.load()
        
        # 提取需求
        requirements = self._extract_requirements(query)
        logger.info(f"解析需求: {requirements}")
        
        # 第一阶段: 选择场景
        scene_candidates = self.select_scene(query, requirements)
        if not scene_candidates:
            logger.warning("未找到匹配的场景")
            return None
        
        # 第二阶段: 选择配置
        best_scene, scene_score = scene_candidates[0]
        config_candidates = self.select_config(best_scene.scene_id, query, requirements)
        
        if not config_candidates:
            logger.warning(f"场景 {best_scene.scene_id} 没有可用配置")
            # 尝试下一个场景
            for scene, _ in scene_candidates[1:]:
                config_candidates = self.select_config(scene.scene_id, query, requirements)
                if config_candidates:
                    best_scene = scene
                    break
        
        if not config_candidates:
            logger.warning("未找到任何可用配置")
            return None
        
        best_config, config_score = config_candidates[0]
        
        # 生成推理说明
        reasoning = self._generate_reasoning(best_scene, best_config, requirements)
        
        # 获取备选配置
        alternatives = [c for c, _ in config_candidates[1:3]]
        
        return SelectionResult(
            scene_info=best_scene,
            config_info=best_config,
            confidence=min(scene_score + config_score, 1.0),
            reasoning=reasoning,
            alternatives=alternatives
        )
    
    def _generate_reasoning(self, scene: SceneInfo, config: ConfigInfo, 
                           requirements: Dict) -> str:
        """生成选择推理说明"""
        parts = []
        
        # 场景匹配说明
        parts.append(f"选择场景 {scene.scene_id}")
        
        maneuver = scene.ego_behavior.get('maneuver', '')
        if maneuver:
            parts.append(f"主车行为: {maneuver}")
        
        if scene.intersections:
            inter_desc = ', '.join(scene.intersections.keys())
            parts.append(f"路口类型: {inter_desc}")
        
        # 配置匹配说明
        parts.append(f"配置: {config.npc_count}辆NPC, 位置={config.position_layout}, 强度={config.intensity}")
        
        return '; '.join(parts)
    
    def get_available_scenes(self) -> List[str]:
        """获取有配置的场景列表"""
        if not self._loaded:
            self.load()
        return [scene_id for scene_id, configs in self.configs.items() if configs]
    
    def get_scene_configs(self, scene_id: str) -> List[ConfigInfo]:
        """获取指定场景的所有配置"""
        if not self._loaded:
            self.load()
        return self.configs.get(scene_id, [])
    
    def create_config_filename(self, scene_id: str, npc_count: int,
                               position_layout: str, intensity: str) -> str:
        """
        生成标准格式的配置文件名
        
        Args:
            scene_id: 场景ID (如 scene-0167)
            npc_count: NPC数量
            position_layout: 位置布局 (如 front-rear)
            intensity: 对抗强度 (mild/standard/aggressive/extreme)
            
        Returns:
            标准格式的文件名
        """
        return f"{scene_id}_{npc_count}npc_{position_layout}_{intensity}.yaml"


# ============================================================================
# 辅助函数
# ============================================================================

def rename_config_to_standard(old_path: str, scene_id: str, 
                              npc_count: int, position_layout: str,
                              intensity: str) -> str:
    """
    将现有配置文件重命名为标准格式
    
    Args:
        old_path: 原文件路径
        scene_id: 场景ID
        npc_count: NPC数量
        position_layout: 位置布局
        intensity: 对抗强度
        
    Returns:
        新文件路径
    """
    old_path = Path(old_path)
    new_name = f"{scene_id}_{npc_count}npc_{position_layout}_{intensity}.yaml"
    new_path = old_path.parent / new_name
    
    if old_path.exists() and not new_path.exists():
        old_path.rename(new_path)
        logger.info(f"重命名: {old_path.name} -> {new_name}")
    
    return str(new_path)


def batch_rename_configs(configs_dir: str):
    """
    批量重命名配置目录中的文件为标准格式
    
    Args:
        configs_dir: 配置目录路径
    """
    configs_path = Path(configs_dir)
    
    for scene_dir in configs_path.iterdir():
        if not scene_dir.is_dir():
            continue
        
        scene_id = scene_dir.name
        
        for yaml_file in scene_dir.glob('*.yaml'):
            try:
                with open(yaml_file, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                
                if not config:
                    continue
                
                plan_list = config.get('plan_list', [])
                npc_count = len(plan_list)
                
                if npc_count == 0:
                    continue
                
                positions = []
                intensity = 'standard'
                
                for npc in plan_list:
                    if len(npc) >= 2:
                        a, b = float(npc[0]), float(npc[1])
                        is_left  = a < -3
                        is_right = a > 3
                        is_side  = is_left or is_right
                        is_front = b > 2
                        is_rear  = b < -2
                        
                        if is_side and is_front:
                            positions.append('frontleft' if is_left else 'frontright')
                        elif is_side and is_rear:
                            positions.append('rearleft' if is_left else 'rearright')
                        elif is_side:
                            positions.append('left' if is_left else 'right')
                        elif is_front:
                            positions.append('front')
                        elif is_rear:
                            positions.append('rear')
                    
                    if len(npc) >= 8 and isinstance(npc[7], dict):
                        level = npc[7].get('adversarial_level', 'standard')
                        if level in ['aggressive', 'extreme']:
                            intensity = level
                
                order = ['front', 'frontleft', 'frontright', 'left', 'right',
                         'rear', 'rearleft', 'rearright']
                unique_pos = list(dict.fromkeys(positions))
                unique_pos.sort(key=lambda p: order.index(p) if p in order else 99)
                position_layout = '-'.join(unique_pos) if unique_pos else 'unknown'
                
                # 生成新文件名
                new_name = f"{scene_id}_{npc_count}npc_{position_layout}_{intensity}.yaml"
                new_path = scene_dir / new_name
                
                if yaml_file.name != new_name and not new_path.exists():
                    yaml_file.rename(new_path)
                    print(f"重命名: {yaml_file.name} -> {new_name}")
                    
            except Exception as e:
                print(f"处理失败 {yaml_file}: {e}")


if __name__ == '__main__':
    import sys
    
    # 测试用例
    if len(sys.argv) > 1 and sys.argv[1] == 'rename':
        # 批量重命名
        configs_dir = sys.argv[2] if len(sys.argv) > 2 else 'workdir/configs/raw'
        batch_rename_configs(configs_dir)
    else:
        # 测试选择
        selector = HierarchicalScenarioSelector(
            scene_descriptions_path='workdir/scene_detailed_descriptions.json',
            configs_dir='workdir/configs/raw'
        )
        
        test_query = "主车要完成左转，且路口是T型路口，存在红绿灯和人行道，设置前后两辆周车的相对激烈的对抗场景"
        
        print(f"\n测试查询: {test_query}")
        print("=" * 80)
        
        result = selector.select(test_query)
        
        if result:
            print(f"\n选择结果:")
            print(f"  场景: {result.scene_info.scene_id}")
            print(f"  配置: {result.config_info.file_name}")
            print(f"  置信度: {result.confidence:.2f}")
            print(f"  推理: {result.reasoning}")
            print(f"  备选: {[c.file_name for c in result.alternatives]}")
        else:
            print("未找到匹配的场景")
