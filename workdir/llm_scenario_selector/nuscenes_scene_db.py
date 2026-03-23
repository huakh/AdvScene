# -*- coding: utf-8 -*-
"""
nuScenes 场景描述数据库

从 nuScenes 官方数据集中提取场景描述信息，供 LLM 场景选择使用。

nuScenes 论文中明确指出：每个场景都有人工撰写的描述（description），
包含场景中的关键元素：道路类型、交通参与者、天气条件、驾驶行为等。
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class NuScenesSceneInfo:
    """nuScenes 场景信息"""
    scene_id: str                    # 场景ID，如 scene-0001
    token: str                       # nuScenes 唯一标识
    description: str                 # 官方场景描述（英文）
    description_cn: str              # 中文翻译描述
    num_frames: int                  # 帧数
    tags: List[str]                  # 自动提取的标签
    difficulty: str                  # 难度评估: easy, medium, hard
    log_token: str                   # 日志token
    
    # 详细分类
    road_type: List[str] = field(default_factory=list)       # 道路类型
    traffic_elements: List[str] = field(default_factory=list) # 交通元素
    driving_actions: List[str] = field(default_factory=list)  # 驾驶动作
    weather: str = "clear"                                    # 天气条件
    
    def to_dict(self) -> Dict:
        return {
            'scene_id': self.scene_id,
            'token': self.token,
            'description': self.description,
            'description_cn': self.description_cn,
            'num_frames': self.num_frames,
            'tags': self.tags,
            'difficulty': self.difficulty,
            'road_type': self.road_type,
            'traffic_elements': self.traffic_elements,
            'driving_actions': self.driving_actions,
            'weather': self.weather
        }
    
    def get_summary(self) -> str:
        """获取场景摘要，供LLM使用"""
        return f"{self.scene_id}: {self.description} | 标签: {', '.join(self.tags)} | 难度: {self.difficulty}"


class NuScenesSceneDatabase:
    """
    nuScenes 场景描述数据库
    
    用于管理和查询 nuScenes 数据集中的场景描述信息。
    """
    
    # 英文到中文的关键词映射
    KEYWORD_TRANSLATIONS = {
        # 道路类型
        'intersection': '路口',
        'roundabout': '环岛',
        'parking lot': '停车场',
        'car park': '停车场',
        'construction': '施工区',
        'narrow road': '窄路',
        'dead end': '死胡同',
        
        # 驾驶动作
        'turn left': '左转',
        'turn right': '右转',
        'wait': '等待',
        'waiting': '等待',
        'overtake': '超车',
        'follow': '跟车',
        'lane switch': '变道',
        'lane change': '变道',
        'cross': '穿越',
        'stop': '停车',
        'pass': '通过',
        'exit': '驶出',
        'enter': '驶入',
        
        # 交通参与者
        'ped': '行人',
        'pedestrian': '行人',
        'jaywalker': '乱穿马路行人',
        'cyclist': '骑行者',
        'bicycle': '自行车',
        'motorcycle': '摩托车',
        'truck': '卡车',
        'bus': '公交车',
        'taxi': '出租车',
        'van': '货车',
        'scooter': '电动车',
        'vehicle': '车辆',
        'car': '汽车',
        
        # 天气条件
        'rain': '雨天',
        'night': '夜间',
        
        # 其他元素
        'barrier': '路障',
        'parked': '停放',
        'construction worker': '施工工人',
        'worker': '工人',
        'traffic light': '交通灯',
        'crosswalk': '人行横道',
    }
    
    # 标签提取规则
    TAG_RULES = {
        # 道路类型
        'intersection': ['intersection'],
        'roundabout': ['roundabout'],
        'parking_lot': ['parking lot', 'car park', 'parking'],
        'construction': ['construction'],
        
        # 驾驶动作
        'turn_left': ['turn left'],
        'turn_right': ['turn right'],
        'waiting': ['wait'],
        'overtaking': ['overtake'],
        'following': ['follow'],
        'lane_change': ['lane switch', 'lane change'],
        
        # 交通参与者
        'has_pedestrian': ['ped', 'pedestrian'],
        'jaywalker': ['jaywalker'],
        'has_cyclist': ['cyclist', 'bicycle', 'bike'],
        'has_motorcycle': ['motorcycle', 'scooter'],
        'has_truck': ['truck'],
        'has_bus': ['bus'],
        
        # 天气
        'rainy': ['rain'],
    }
    
    def __init__(self, nuscenes_data_root: Optional[str] = None):
        """
        初始化数据库
        
        Args:
            nuscenes_data_root: nuScenes 数据根目录路径
        """
        self.scenes: Dict[str, NuScenesSceneInfo] = {}
        self.nuscenes_data_root = Path(nuscenes_data_root) if nuscenes_data_root else None
        
    def load_from_nuscenes(self, 
                           data_root: str,
                           version: str = 'v1.0-trainval',
                           scene_filter: Optional[List[str]] = None) -> int:
        """
        从 nuScenes 数据集加载场景描述
        
        Args:
            data_root: nuScenes 数据根目录
            version: 数据集版本
            scene_filter: 只加载指定的场景ID列表
            
        Returns:
            int: 加载的场景数量
        """
        scene_json_path = Path(data_root) / version / 'scene.json'
        
        if not scene_json_path.exists():
            logger.error(f"场景文件不存在: {scene_json_path}")
            return 0
        
        with open(scene_json_path, 'r') as f:
            scenes_data = json.load(f)
        
        scene_filter_set = set(scene_filter) if scene_filter else None
        
        for scene in scenes_data:
            scene_id = scene['name']
            
            # 如果指定了过滤器，只加载指定场景
            if scene_filter_set and scene_id not in scene_filter_set:
                continue
            
            scene_info = self._parse_scene(scene)
            self.scenes[scene_id] = scene_info
        
        logger.info(f"从 nuScenes 加载了 {len(self.scenes)} 个场景")
        return len(self.scenes)
    
    def load_from_json(self, json_path: str) -> int:
        """
        从预生成的 JSON 文件加载场景描述
        
        Args:
            json_path: JSON 文件路径
            
        Returns:
            int: 加载的场景数量
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            scenes_data = json.load(f)
        
        for scene_dict in scenes_data:
            scene_id = scene_dict['scene_id']
            
            # 解析详细信息
            desc = scene_dict['description']
            road_type, traffic_elements, driving_actions = self._extract_elements(desc)
            weather = 'rainy' if 'rain' in desc.lower() else 'clear'
            
            scene_info = NuScenesSceneInfo(
                scene_id=scene_id,
                token=scene_dict.get('token', ''),
                description=desc,
                description_cn=self._translate_description(desc),
                num_frames=scene_dict.get('num_frames', 40),
                tags=scene_dict.get('tags', []),
                difficulty=scene_dict.get('difficulty', 'medium'),
                log_token=scene_dict.get('log_token', ''),
                road_type=road_type,
                traffic_elements=traffic_elements,
                driving_actions=driving_actions,
                weather=weather
            )
            self.scenes[scene_id] = scene_info
        
        logger.info(f"从 JSON 加载了 {len(self.scenes)} 个场景")
        return len(self.scenes)
    
    def _parse_scene(self, scene_data: Dict) -> NuScenesSceneInfo:
        """解析单个场景数据"""
        desc = scene_data['description']
        tags = self._extract_tags(desc)
        difficulty = self._estimate_difficulty(desc, tags)
        road_type, traffic_elements, driving_actions = self._extract_elements(desc)
        weather = 'rainy' if 'rain' in desc.lower() else 'clear'
        
        return NuScenesSceneInfo(
            scene_id=scene_data['name'],
            token=scene_data['token'],
            description=desc,
            description_cn=self._translate_description(desc),
            num_frames=scene_data['nbr_samples'],
            tags=tags,
            difficulty=difficulty,
            log_token=scene_data['log_token'],
            road_type=road_type,
            traffic_elements=traffic_elements,
            driving_actions=driving_actions,
            weather=weather
        )
    
    def _extract_tags(self, description: str) -> List[str]:
        """从描述中提取标签"""
        desc_lower = description.lower()
        tags = []
        
        for tag, keywords in self.TAG_RULES.items():
            for keyword in keywords:
                if keyword in desc_lower:
                    tags.append(tag)
                    break
        
        return tags
    
    def _extract_elements(self, description: str) -> tuple:
        """提取道路类型、交通元素、驾驶动作"""
        desc_lower = description.lower()
        
        road_types = []
        traffic_elements = []
        driving_actions = []
        
        # 道路类型
        if 'intersection' in desc_lower:
            road_types.append('intersection')
        if 'roundabout' in desc_lower:
            road_types.append('roundabout')
        if 'parking' in desc_lower:
            road_types.append('parking_lot')
        if 'construction' in desc_lower:
            road_types.append('construction_zone')
        
        # 交通元素
        if 'ped' in desc_lower:
            traffic_elements.append('pedestrian')
        if 'cyclist' in desc_lower or 'bicycle' in desc_lower:
            traffic_elements.append('cyclist')
        if 'motorcycle' in desc_lower:
            traffic_elements.append('motorcycle')
        if 'truck' in desc_lower:
            traffic_elements.append('truck')
        if 'bus' in desc_lower:
            traffic_elements.append('bus')
        
        # 驾驶动作
        if 'turn left' in desc_lower:
            driving_actions.append('turn_left')
        if 'turn right' in desc_lower:
            driving_actions.append('turn_right')
        if 'wait' in desc_lower:
            driving_actions.append('waiting')
        if 'overtake' in desc_lower:
            driving_actions.append('overtaking')
        if 'follow' in desc_lower:
            driving_actions.append('following')
        
        return road_types, traffic_elements, driving_actions
    
    def _estimate_difficulty(self, description: str, tags: List[str]) -> str:
        """评估场景难度"""
        score = 0
        
        # 天气因素
        if 'rainy' in tags:
            score += 2
            
        # 交通复杂度
        if 'intersection' in tags:
            score += 1
        if 'construction' in tags:
            score += 1
        if 'jaywalker' in tags:
            score += 2
        if 'has_pedestrian' in tags:
            score += 1
            
        # 动态复杂度
        if 'turn_left' in tags or 'turn_right' in tags:
            score += 1
        if 'overtaking' in tags:
            score += 1
        if 'lane_change' in tags:
            score += 1
            
        # 描述复杂度
        elements = len(description.split(','))
        score += min(elements, 3)
        
        if score <= 2:
            return 'easy'
        elif score <= 5:
            return 'medium'
        else:
            return 'hard'
    
    def _translate_description(self, description: str) -> str:
        """将场景描述翻译为中文"""
        result = description
        
        # 按关键词长度降序排列，避免部分匹配问题
        sorted_keywords = sorted(self.KEYWORD_TRANSLATIONS.keys(), 
                                  key=len, reverse=True)
        
        for en_word in sorted_keywords:
            cn_word = self.KEYWORD_TRANSLATIONS[en_word]
            # 使用不区分大小写的替换
            import re
            result = re.sub(re.escape(en_word), cn_word, result, flags=re.IGNORECASE)
        
        return result
    
    # ==================== 查询方法 ====================
    
    def get_scene(self, scene_id: str) -> Optional[NuScenesSceneInfo]:
        """根据场景ID获取场景信息"""
        return self.scenes.get(scene_id)
    
    def get_all_scenes(self) -> List[NuScenesSceneInfo]:
        """获取所有场景"""
        return list(self.scenes.values())
    
    def filter_by_tags(self, required_tags: List[str], 
                       exclude_tags: Optional[List[str]] = None) -> List[NuScenesSceneInfo]:
        """
        按标签筛选场景
        
        Args:
            required_tags: 必须包含的标签
            exclude_tags: 必须排除的标签
            
        Returns:
            符合条件的场景列表
        """
        results = []
        exclude_set = set(exclude_tags or [])
        required_set = set(required_tags)
        
        for scene in self.scenes.values():
            scene_tags = set(scene.tags)
            
            # 检查必须包含的标签
            if not required_set.issubset(scene_tags):
                continue
            
            # 检查必须排除的标签
            if scene_tags & exclude_set:
                continue
            
            results.append(scene)
        
        return results
    
    def filter_by_difficulty(self, difficulty: str) -> List[NuScenesSceneInfo]:
        """按难度筛选场景"""
        return [s for s in self.scenes.values() if s.difficulty == difficulty]
    
    def filter_by_road_type(self, road_type: str) -> List[NuScenesSceneInfo]:
        """按道路类型筛选场景"""
        return [s for s in self.scenes.values() if road_type in s.road_type]
    
    def filter_by_weather(self, weather: str) -> List[NuScenesSceneInfo]:
        """按天气筛选场景"""
        return [s for s in self.scenes.values() if s.weather == weather]
    
    def search(self, query: str) -> List[NuScenesSceneInfo]:
        """
        模糊搜索场景
        
        Args:
            query: 搜索关键词（支持英文和中文）
            
        Returns:
            匹配的场景列表
        """
        query_lower = query.lower()
        results = []
        
        for scene in self.scenes.values():
            # 在英文描述中搜索
            if query_lower in scene.description.lower():
                results.append(scene)
                continue
            
            # 在中文描述中搜索
            if query in scene.description_cn:
                results.append(scene)
                continue
            
            # 在标签中搜索
            for tag in scene.tags:
                if query_lower in tag:
                    results.append(scene)
                    break
        
        return results
    
    # ==================== LLM 接口方法 ====================
    
    def get_prompt_for_llm(self, 
                           max_scenes: Optional[int] = None,
                           include_chinese: bool = True) -> str:
        """
        生成供 LLM 使用的场景列表提示
        
        Args:
            max_scenes: 最大场景数量限制
            include_chinese: 是否包含中文描述
            
        Returns:
            格式化的场景列表字符串
        """
        scenes_to_use = list(self.scenes.values())
        if max_scenes:
            scenes_to_use = scenes_to_use[:max_scenes]
        
        lines = []
        for scene in scenes_to_use:
            line = f"- **{scene.scene_id}**"
            line += f"\n  - 描述: {scene.description}"
            if include_chinese:
                line += f"\n  - 中文: {scene.description_cn}"
            line += f"\n  - 标签: {', '.join(scene.tags)}"
            line += f"\n  - 难度: {scene.difficulty}"
            line += f"\n  - 帧数: {scene.num_frames}"
            lines.append(line)
        
        return "\n\n".join(lines)
    
    def get_categorized_prompt(self) -> str:
        """
        生成按类别分组的场景提示
        
        Returns:
            按类别组织的场景列表字符串
        """
        categories = {
            '路口场景': self.filter_by_tags(['intersection']),
            '施工区场景': self.filter_by_tags(['construction']),
            '行人场景': self.filter_by_tags(['has_pedestrian']),
            '左转场景': self.filter_by_tags(['turn_left']),
            '右转场景': self.filter_by_tags(['turn_right']),
            '超车场景': self.filter_by_tags(['overtaking']),
            '雨天场景': self.filter_by_tags(['rainy']),
            '停车场场景': self.filter_by_tags(['parking_lot']),
        }
        
        lines = []
        for category, scenes in categories.items():
            if scenes:
                lines.append(f"### {category} ({len(scenes)}个)")
                for scene in scenes[:5]:  # 每类最多显示5个
                    lines.append(f"- {scene.scene_id}: {scene.description}")
                if len(scenes) > 5:
                    lines.append(f"  (还有 {len(scenes) - 5} 个...)")
                lines.append("")
        
        return "\n".join(lines)
    
    def save_to_json(self, output_path: str):
        """保存场景数据库到 JSON 文件"""
        data = [scene.to_dict() for scene in self.scenes.values()]
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"场景数据库已保存到: {output_path}")


# ==================== 辅助函数 ====================

def load_default_scene_db(project_root: Optional[str] = None) -> NuScenesSceneDatabase:
    """
    加载默认场景数据库
    
    Args:
        project_root: HUGSIM 项目根目录
        
    Returns:
        NuScenesSceneDatabase: 场景数据库实例
    """
    if project_root is None:
        # 尝试自动检测项目根目录
        current = Path(__file__).parent
        while current != current.parent:
            if (current / 'assets' / 'nuscenes').exists():
                project_root = str(current)
                break
            current = current.parent
    
    if project_root is None:
        raise ValueError("无法自动检测项目根目录，请手动指定")
    
    db = NuScenesSceneDatabase()
    
    # 尝试从预生成的 JSON 加载
    json_path = Path(project_root) / 'workdir' / 'scene_descriptions.json'
    if json_path.exists():
        db.load_from_json(str(json_path))
        return db
    
    # 从 nuScenes 原始数据加载
    nuscenes_root = Path(project_root) / 'assets' / 'nuscenes'
    scene_list_path = Path(project_root) / 'scripts' / 'nuscenes_scene_list_80.txt'
    
    scene_filter = None
    if scene_list_path.exists():
        with open(scene_list_path, 'r') as f:
            scene_filter = [line.strip() for line in f if line.strip()]
    
    db.load_from_nuscenes(str(nuscenes_root), scene_filter=scene_filter)
    
    return db


if __name__ == '__main__':
    # 测试代码
    logging.basicConfig(level=logging.INFO)
    
    db = load_default_scene_db()
    
    print(f"加载了 {len(db.scenes)} 个场景")
    print()
    
    print("=" * 60)
    print("按类别分组的场景:")
    print("=" * 60)
    print(db.get_categorized_prompt())
    
    print()
    print("=" * 60)
    print("搜索示例 - '行人':")
    print("=" * 60)
    for scene in db.search('行人')[:5]:
        print(f"  {scene.scene_id}: {scene.description_cn}")
