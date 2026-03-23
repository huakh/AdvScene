#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nuScenes 场景详细描述生成器

从 nuScenes 数据集提取场景描述信息，包括：
1. 主车行为分析（转向、加减速等）
2. 路口类型识别（T型、十字路口等）
3. 交通设施统计（红绿灯、人行横道等）
4. 生成 LLM 友好的场景描述

用法:
    python analyze_nuscenes_scenes.py --nuscenes_root /path/to/nuscenes --output scene_descriptions.json
    python analyze_nuscenes_scenes.py --scene_list scene_list.txt --output scene_descriptions.json
    python analyze_nuscenes_scenes.py --scene scene-0001  # 分析单个场景
"""

import argparse
import json
import numpy as np
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class NuScenesSceneAnalyzer:
    """nuScenes 场景分析器"""
    
    SEARCH_RADIUS = 40  # 搜索半径（米）
    
    def __init__(self, nuscenes_root: str, version: str = 'v1.0-trainval', use_interp: bool = True):
        """
        初始化分析器
        
        Args:
            nuscenes_root: nuScenes 数据根目录
            version: 数据集版本
            use_interp: 是否使用 ASAP 插值后的数据 (12Hz)
        """
        self.nuscenes_root = Path(nuscenes_root)
        self.version = version
        self.use_interp = use_interp
        
        self.scenes = {}
        self.logs = {}
        self.samples = {}
        self.ego_poses = {}
        self.lidar_sample_data = {}
        self.maps = {}
        self.map_elements = {}
        
        self._loaded = False
    
    def load_data(self):
        """加载所有必要数据"""
        if self._loaded:
            return
        
        logger.info("加载 nuScenes 数据...")
        
        # 场景元数据
        scene_path = self.nuscenes_root / self.version / 'scene.json'
        with open(scene_path, 'r') as f:
            self.scenes = {s['name']: s for s in json.load(f)}
        logger.info(f"  加载了 {len(self.scenes)} 个场景")
        
        # 日志数据
        log_path = self.nuscenes_root / self.version / 'log.json'
        with open(log_path, 'r') as f:
            self.logs = {l['token']: l for l in json.load(f)}
        
        # Sample 数据
        if self.use_interp and (self.nuscenes_root / 'interp_12Hz_trainval').exists():
            sample_path = self.nuscenes_root / 'interp_12Hz_trainval' / 'sample.json'
            sample_data_path = self.nuscenes_root / 'interp_12Hz_trainval' / 'sample_data.json'
            logger.info("  使用 ASAP 12Hz 插值数据")
        else:
            sample_path = self.nuscenes_root / self.version / 'sample.json'
            sample_data_path = self.nuscenes_root / self.version / 'sample_data.json'
            logger.info("  使用原始 2Hz 数据")
        
        with open(sample_path, 'r') as f:
            samples = json.load(f)
        self.samples = {s['token']: s for s in samples}
        
        # Ego pose 数据
        ego_pose_path = self.nuscenes_root / self.version / 'ego_pose.json'
        logger.info("  加载 ego_pose...")
        with open(ego_pose_path, 'r') as f:
            ego_poses = json.load(f)
        self.ego_poses = {ep['token']: ep for ep in ego_poses}
        
        # Sample data
        logger.info("  加载 sample_data...")
        with open(sample_data_path, 'r') as f:
            sample_data_list = json.load(f)
        for sd in sample_data_list:
            if 'LIDAR_TOP' in sd.get('filename', ''):
                if sd['sample_token'] not in self.lidar_sample_data:
                    self.lidar_sample_data[sd['sample_token']] = sd
        
        # 加载地图数据
        self._load_maps()
        
        self._loaded = True
        logger.info("数据加载完成")
    
    def _load_maps(self):
        """加载和预处理地图数据"""
        expansion_path = self.nuscenes_root / 'expansion'
        if not expansion_path.exists():
            logger.warning("地图扩展目录不存在，跳过地图加载")
            return
        
        logger.info("  加载地图数据...")
        
        for map_file in expansion_path.glob('*.json'):
            map_name = map_file.stem
            with open(map_file, 'r') as f:
                map_data = json.load(f)
            self.maps[map_name] = map_data
            
            # 预处理地图元素
            self.map_elements[map_name] = self._preprocess_map(map_data)
        
        logger.info(f"  加载了 {len(self.maps)} 张地图")
    
    def _preprocess_map(self, map_data: Dict) -> Dict:
        """预处理地图元素，提取位置信息"""
        # 构建节点索引
        node_index = {n['token']: (n['x'], n['y']) for n in map_data.get('node', [])}
        
        # 构建多边形索引
        poly_centers = {}
        poly_vertices = {}
        for poly in map_data.get('polygon', []):
            nodes = [node_index.get(t) for t in poly.get('exterior_node_tokens', []) if t in node_index]
            if nodes:
                arr = np.array(nodes)
                poly_centers[poly['token']] = arr.mean(axis=0)
                poly_vertices[poly['token']] = arr
        
        elements = {
            'intersections': [],
            'ped_crossings': [],
            'traffic_lights': [],
            'stop_lines': [],
        }
        
        # 路口
        for rs in map_data.get('road_segment', []):
            if rs.get('is_intersection') and rs['polygon_token'] in poly_centers:
                vertices = poly_vertices.get(rs['polygon_token'], np.array([]))
                area = 0
                if len(vertices) > 2:
                    # 计算多边形面积 (shoelace formula)
                    n = len(vertices)
                    area = 0.5 * abs(sum(
                        vertices[i, 0] * vertices[(i + 1) % n, 1] - 
                        vertices[(i + 1) % n, 0] * vertices[i, 1]
                        for i in range(n)
                    ))
                elements['intersections'].append({
                    'center': poly_centers[rs['polygon_token']],
                    'vertices': vertices,
                    'area': area
                })
        
        # 人行横道
        for pc in map_data.get('ped_crossing', []):
            if pc['polygon_token'] in poly_centers:
                elements['ped_crossings'].append(poly_centers[pc['polygon_token']])
        
        # 交通灯
        for tl in map_data.get('traffic_light', []):
            if 'line_token' in tl:
                for line in map_data.get('line', []):
                    if line['token'] == tl['line_token']:
                        nodes = [node_index.get(t) for t in line.get('node_tokens', []) if t in node_index]
                        if nodes:
                            elements['traffic_lights'].append(np.array(nodes).mean(axis=0))
                        break
        
        # 停止线
        for sl in map_data.get('stop_line', []):
            if 'line_token' in sl:
                for line in map_data.get('line', []):
                    if line['token'] == sl['line_token']:
                        nodes = [node_index.get(t) for t in line.get('node_tokens', []) if t in node_index]
                        if nodes:
                            elements['stop_lines'].append(np.array(nodes).mean(axis=0))
                        break
        
        # 转换为numpy数组
        for key in ['ped_crossings', 'traffic_lights', 'stop_lines']:
            if elements[key]:
                elements[key] = np.array(elements[key])
            else:
                elements[key] = np.array([]).reshape(0, 2)
        
        return elements
    
    def get_ego_trajectory(self, scene_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取场景的 Ego 轨迹
        
        Args:
            scene_name: 场景名称
            
        Returns:
            (positions, yaws): 位置数组和航向角数组
        """
        scene = self.scenes.get(scene_name)
        if not scene:
            return np.array([]), np.array([])
        
        positions = []
        rotations = []
        current = scene['first_sample_token']
        
        while current:
            sample = self.samples.get(current)
            if not sample:
                break
            
            if current in self.lidar_sample_data:
                sd = self.lidar_sample_data[current]
                if sd['ego_pose_token'] in self.ego_poses:
                    ego_pose = self.ego_poses[sd['ego_pose_token']]
                    positions.append(ego_pose['translation'][:2])
                    rotations.append(ego_pose['rotation'])
            
            if current == scene['last_sample_token']:
                break
            current = sample.get('next', '')
        
        if not positions:
            return np.array([]), np.array([])
        
        positions = np.array(positions)
        yaws = np.array([self._quat_to_yaw(r) for r in rotations])
        
        return positions, yaws
    
    @staticmethod
    def _quat_to_yaw(q: List[float]) -> float:
        """四元数转 yaw 角"""
        w, x, y, z = q
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y ** 2 + z ** 2))
    
    def analyze_ego_behavior(self, positions: np.ndarray, yaws: np.ndarray) -> Dict[str, Any]:
        """
        分析主车行为
        
        Args:
            positions: 位置轨迹 [N, 2]
            yaws: 航向角轨迹 [N]
            
        Returns:
            行为分析结果字典
        """
        if len(positions) < 10:
            return {
                'maneuver': '未知',
                'total_turn_deg': 0,
                'turn_direction': '无',
                'total_distance': 0,
                'speed_pattern': 'unknown'
            }
        
        # 计算总转向角度
        yaw_start = yaws[0]
        yaw_end = yaws[-1]
        
        delta_yaw = yaw_end - yaw_start
        # 处理角度 wrap-around
        while delta_yaw > np.pi:
            delta_yaw -= 2 * np.pi
        while delta_yaw < -np.pi:
            delta_yaw += 2 * np.pi
        
        total_turn_deg = np.abs(delta_yaw) * 180 / np.pi
        turn_direction = '左' if delta_yaw > 0 else '右'
        
        # 计算轨迹总长度
        total_distance = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
        
        # 计算速度变化
        segment_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        if len(segment_lengths) > 5:
            speed_start = np.mean(segment_lengths[:5])
            speed_end = np.mean(segment_lengths[-5:])
            speed_mid = np.mean(segment_lengths[len(segment_lengths) // 3:2 * len(segment_lengths) // 3])
        else:
            speed_start = speed_end = speed_mid = np.mean(segment_lengths) if len(segment_lengths) > 0 else 0
        
        # 判断主要行为
        behaviors = []
        
        # 转向判断
        if total_turn_deg >= 60:
            if total_turn_deg >= 150:
                behaviors.append(f'{turn_direction}掉头')
            else:
                behaviors.append(f'{turn_direction}转')
        elif total_turn_deg >= 20:
            behaviors.append(f'{turn_direction}变道/轻微转向')
        else:
            behaviors.append('直行')
        
        # 速度变化判断
        if speed_mid < speed_start * 0.5 and speed_mid < speed_end * 0.5:
            behaviors.append('中途等待')
        elif speed_start > speed_end * 1.5:
            behaviors.append('减速')
        elif speed_end > speed_start * 1.5:
            behaviors.append('加速')
        
        # 速度模式
        if speed_end > speed_start * 1.2:
            speed_pattern = 'accelerating'
        elif speed_start > speed_end * 1.2:
            speed_pattern = 'decelerating'
        else:
            speed_pattern = 'constant'
        
        return {
            'maneuver': '+'.join(behaviors),
            'total_turn_deg': float(total_turn_deg),
            'turn_direction': turn_direction if total_turn_deg >= 20 else '无',
            'total_distance': float(total_distance),
            'speed_pattern': speed_pattern
        }
    
    def classify_intersection(self, inter_info: Dict) -> str:
        """根据路口面积判断类型"""
        area = inter_info.get('area', 0)
        
        if area < 200:
            return '小型交汇'
        elif area < 800:
            return 'T型路口'
        elif area < 2000:
            return '十字路口'
        else:
            return '大型复杂路口'
    
    def count_nearby_elements(self, element_positions: np.ndarray, 
                               trajectory: np.ndarray, radius: float = None) -> int:
        """计算轨迹附近的元素数量"""
        if radius is None:
            radius = self.SEARCH_RADIUS
        
        if len(element_positions) == 0 or len(trajectory) == 0:
            return 0
        
        count = 0
        for pos in element_positions:
            dists = np.linalg.norm(trajectory - pos, axis=1)
            if dists.min() < radius:
                count += 1
        return count
    
    def analyze_scene(self, scene_name: str) -> Optional[Dict[str, Any]]:
        """
        分析单个场景
        
        Args:
            scene_name: 场景名称
            
        Returns:
            场景分析结果字典，失败返回 None
        """
        if not self._loaded:
            self.load_data()
        
        scene = self.scenes.get(scene_name)
        if not scene:
            logger.warning(f"场景 {scene_name} 不存在")
            return None
        
        log = self.logs.get(scene['log_token'])
        location = log['location'] if log else 'unknown'
        
        # 获取 Ego 轨迹
        positions, yaws = self.get_ego_trajectory(scene_name)
        
        if len(positions) < 10:
            logger.warning(f"场景 {scene_name} 轨迹点过少")
            return None
        
        # 分析主车行为
        ego_behavior = self.analyze_ego_behavior(positions, yaws)
        
        # 获取地图元素
        elements = self.map_elements.get(location, {})
        
        # 统计交通设施
        num_ped_crossings = self.count_nearby_elements(
            elements.get('ped_crossings', np.array([])), positions)
        num_traffic_lights = self.count_nearby_elements(
            elements.get('traffic_lights', np.array([])), positions)
        num_stop_lines = self.count_nearby_elements(
            elements.get('stop_lines', np.array([])), positions)
        
        # 分析路口
        intersection_types = defaultdict(int)
        for inter in elements.get('intersections', []):
            center = inter['center']
            dists = np.linalg.norm(positions - center, axis=1)
            if dists.min() < self.SEARCH_RADIUS:
                inter_type = self.classify_intersection(inter)
                intersection_types[inter_type] += 1
        
        # 生成描述
        desc_parts = []
        desc_parts.append(f"主车：{ego_behavior['maneuver']}")
        
        if intersection_types:
            inter_list = [f"{t}({c})" for t, c in intersection_types.items()]
            desc_parts.append(f"路口：{'、'.join(inter_list)}")
        else:
            desc_parts.append("路口：无")
        
        facilities = []
        if num_traffic_lights > 0:
            facilities.append(f"红绿灯×{num_traffic_lights}")
        if num_ped_crossings > 0:
            facilities.append(f"人行横道×{num_ped_crossings}")
        if num_stop_lines > 0:
            facilities.append(f"停止线×{num_stop_lines}")
        
        desc_parts.append(f"设施：{'+'.join(facilities) if facilities else '无'}")
        desc_parts.append(f"动态：{scene['description']}")
        
        # 生成 LLM 友好描述
        llm_prompt = f"场景{scene_name}：主车需完成{ego_behavior['maneuver']}，"
        if intersection_types:
            llm_prompt += f"经过{'+'.join([t for t in intersection_types.keys()])}，"
        else:
            llm_prompt += "无路口，"
        if facilities:
            llm_prompt += f"存在{'、'.join(facilities)}。"
        else:
            llm_prompt += "无特殊交通设施。"
        llm_prompt += f"交通状况：{scene['description']}"
        
        return {
            'scene_id': scene_name,
            'location': location,
            'ego_behavior': ego_behavior,
            'intersections': dict(intersection_types),
            'traffic_facilities': {
                'traffic_lights': num_traffic_lights,
                'ped_crossings': num_ped_crossings,
                'stop_lines': num_stop_lines
            },
            'original_description': scene['description'],
            'detailed_description': ' | '.join(desc_parts),
            'llm_prompt': llm_prompt
        }
    
    def analyze_scenes(self, scene_names: List[str]) -> List[Dict[str, Any]]:
        """
        批量分析场景
        
        Args:
            scene_names: 场景名称列表
            
        Returns:
            场景分析结果列表
        """
        if not self._loaded:
            self.load_data()
        
        results = []
        for i, scene_name in enumerate(scene_names):
            logger.info(f"分析场景 [{i + 1}/{len(scene_names)}]: {scene_name}")
            result = self.analyze_scene(scene_name)
            if result:
                results.append(result)
        
        return results
    
    def get_all_scene_names(self) -> List[str]:
        """获取所有场景名称"""
        if not self._loaded:
            self.load_data()
        return sorted(self.scenes.keys())


def print_statistics(results: List[Dict]):
    """打印统计信息"""
    from collections import Counter
    
    print("\n" + "=" * 80)
    print("场景分析统计")
    print("=" * 80)
    
    # 主车行为统计
    print("\n【主车行为分布】")
    maneuvers = [r['ego_behavior']['maneuver'] for r in results]
    for m, c in Counter(maneuvers).most_common(10):
        print(f"  {m}: {c}个")
    
    # 路口类型统计
    print("\n【路口类型分布】")
    intersection_types = Counter()
    for r in results:
        for t, c in r['intersections'].items():
            intersection_types[t] += c
    for t, c in intersection_types.most_common():
        print(f"  {t}: {c}个")
    
    # 交通设施统计
    print("\n【交通设施覆盖】")
    has_traffic_light = sum(1 for r in results if r['traffic_facilities']['traffic_lights'] > 0)
    has_ped_crossing = sum(1 for r in results if r['traffic_facilities']['ped_crossings'] > 0)
    print(f"  有红绿灯: {has_traffic_light}/{len(results)} 场景")
    print(f"  有人行横道: {has_ped_crossing}/{len(results)} 场景")
    
    # 按行为分类
    print("\n【场景分类索引】")
    left_turn = [r['scene_id'] for r in results if '左转' in r['ego_behavior']['maneuver'] and '变道' not in r['ego_behavior']['maneuver']]
    right_turn = [r['scene_id'] for r in results if '右转' in r['ego_behavior']['maneuver'] and '变道' not in r['ego_behavior']['maneuver']]
    straight = [r['scene_id'] for r in results if '直行' in r['ego_behavior']['maneuver']]
    
    print(f"  左转: {len(left_turn)}个 - {left_turn[:5]}...")
    print(f"  右转: {len(right_turn)}个 - {right_turn[:5]}...")
    print(f"  直行: {len(straight)}个 - {straight[:5]}...")


def main():
    parser = argparse.ArgumentParser(
        description='nuScenes 场景详细描述生成器',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 分析所有场景
  python analyze_nuscenes_scenes.py --nuscenes_root /path/to/nuscenes

  # 分析指定场景列表
  python analyze_nuscenes_scenes.py --scene_list scenes.txt --output descriptions.json

  # 分析单个场景
  python analyze_nuscenes_scenes.py --scene scene-0001

  # 不使用 ASAP 插值数据
  python analyze_nuscenes_scenes.py --no_interp
        """
    )
    
    parser.add_argument('--nuscenes_root', type=str, 
                        default='/home/huakanghui/code/HUGSIM/assets/nuscenes',
                        help='nuScenes 数据根目录')
    parser.add_argument('--scene_list', type=str, default=None,
                        help='场景列表文件路径（每行一个场景名）')
    parser.add_argument('--scene', type=str, default=None,
                        help='分析单个场景')
    parser.add_argument('--output', type=str, default=None,
                        help='输出 JSON 文件路径')
    parser.add_argument('--no_interp', action='store_true',
                        help='不使用 ASAP 12Hz 插值数据')
    parser.add_argument('--stats', action='store_true',
                        help='打印统计信息')
    parser.add_argument('--version', type=str, default='v1.0-trainval',
                        help='nuScenes 版本')
    
    args = parser.parse_args()
    
    # 初始化分析器
    analyzer = NuScenesSceneAnalyzer(
        nuscenes_root=args.nuscenes_root,
        version=args.version,
        use_interp=not args.no_interp
    )
    
    # 确定要分析的场景
    if args.scene:
        scene_names = [args.scene]
    elif args.scene_list:
        with open(args.scene_list, 'r') as f:
            scene_names = [line.strip() for line in f if line.strip()]
    else:
        # 优先从 assets/scenes/nuscenes/ 目录扫描已有场景
        scenes_dir = Path(args.nuscenes_root).parent / 'scenes' / 'nuscenes'
        if scenes_dir.exists():
            dir_scenes = sorted([
                d.name for d in scenes_dir.iterdir()
                if d.is_dir() and d.name.startswith('scene-')
            ])
            if dir_scenes:
                scene_names = dir_scenes
                logger.info(f"从 {scenes_dir} 扫描到 {len(scene_names)} 个场景")
            else:
                scene_names = analyzer.get_all_scene_names()
                logger.info(f"目录为空，分析全部 {len(scene_names)} 个场景")
        else:
            scene_names = analyzer.get_all_scene_names()
            logger.info(f"场景目录不存在，分析全部 {len(scene_names)} 个场景")
    
    # 执行分析
    results = analyzer.analyze_scenes(scene_names)
    
    # 输出结果
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path(args.nuscenes_root).parent / 'workdir' / 'scene_detailed_descriptions.json'
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"已保存 {len(results)} 个场景描述到: {output_path}")
    
    # 打印统计信息
    if args.stats or len(results) > 1:
        print_statistics(results)
    
    # 打印示例
    if len(results) <= 5:
        print("\n" + "=" * 80)
        print("场景描述详情")
        print("=" * 80)
        for r in results:
            print(f"\n【{r['scene_id']}】")
            print(f"  {r['detailed_description']}")
            print(f"  LLM: {r['llm_prompt']}")


if __name__ == '__main__':
    main()
