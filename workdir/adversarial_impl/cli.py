#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对抗等级配置 CLI 工具

v31.0: 提供命令行界面来查看和管理对抗等级配置

使用方法:
    python -m adversarial_impl.cli list          # 列出所有等级
    python -m adversarial_impl.cli show mild     # 显示 mild 等级详情
    python -m adversarial_impl.cli compare       # 比较所有等级
    python -m adversarial_impl.cli export yaml   # 导出为 YAML 格式
"""

import argparse
import json
import sys
from typing import Optional


def list_levels():
    """列出所有可用的对抗等级"""
    from .adversarial_config import list_available_levels
    
    print("=" * 60)
    print("可用的对抗等级")
    print("=" * 60)
    
    levels = list_available_levels()
    for level, desc in levels.items():
        print(f"  {level:12s} - {desc}")
    
    print("=" * 60)
    print("\n使用方法: 在 controller_args 中设置 adversarial_level")
    print("示例: adversarial_level: \"aggressive\"")


def show_level(level: str):
    """显示指定等级的详细参数"""
    from .adversarial_config import get_adversarial_config
    
    try:
        params = get_adversarial_config(level)
    except Exception as e:
        print(f"错误: 无法获取等级 '{level}' 的配置: {e}")
        return
    
    print("=" * 60)
    print(f"对抗等级: {params.level_name}")
    print(f"描述: {params.level_description}")
    print("=" * 60)
    
    # 按类别显示参数
    categories = {
        "追赶行为参数": [
            ("chase_speed_offset", "追赶速度偏移 (m/s)"),
            ("max_accel", "最大加速度 (m/s²)"),
            ("max_decel", "最大减速度 (m/s²)"),
        ],
        "超车时机参数": [
            ("force_overtake_threshold", "强制超车阈值 (s)"),
            ("force_cutin_after_chase", "追赶后强制超车 (s)"),
            ("force_cutin_after_follow", "跟随后强制超车 (s)"),
        ],
        "阻挡行为参数": [
            ("block_target_offset", "阻挡速度偏移 (m/s)"),
            ("brake_target_speed", "急刹目标速度 (m/s)"),
            ("min_adversarial_speed", "最小对抗速度 (m/s)"),
        ],
        "位置判断阈值": [
            ("far_distance_threshold", "远距离阈值 (m)"),
            ("longitudinal_threshold", "纵向阈值 (m)"),
            ("lateral_threshold", "横向阈值 (m)"),
            ("close_distance", "贴近距离 (m)"),
            ("cutin_lead_distance", "别车距离 (m)"),
            ("block_distance", "阻挡距离 (m)"),
        ],
        "安全约束参数": [
            ("ego_safety_distance", "Ego安全距离 (m)"),
            ("ego_approach_speed", "Ego接近速度 (m/s)"),
            ("npc_collision_threshold", "NPC碰撞阈值 (m)"),
            ("max_lane_deviation", "最大车道偏离 (m)"),
        ],
        "转向约束参数": [
            ("max_yaw_rate", "最大转向角速度 (rad/s)"),
            ("max_yaw_rate_lateral", "侧方转向角速度 (rad/s)"),
        ],
        "规划参数": [
            ("planning_horizon", "规划时域 (s)"),
            ("planning_dt", "规划时间步长 (s)"),
            ("attack_freq", "重规划频率"),
            ("best_k", "top-k选择"),
        ],
    }
    
    for category, param_list in categories.items():
        print(f"\n【{category}】")
        for param_name, param_desc in param_list:
            value = getattr(params, param_name, "N/A")
            print(f"  {param_desc:24s}: {value}")


def compare_levels():
    """比较所有等级的关键参数"""
    from .adversarial_config import ADVERSARIAL_LEVELS
    
    levels = ["mild", "standard", "aggressive", "extreme"]
    
    # 关键参数列表
    key_params = [
        ("chase_speed_offset", "追赶速度偏移"),
        ("max_accel", "最大加速度"),
        ("max_decel", "最大减速度"),
        ("force_overtake_threshold", "强制超车阈值"),
        ("ego_safety_distance", "Ego安全距离"),
        ("planning_horizon", "规划时域"),
        ("min_adversarial_speed", "最小对抗速度"),
        ("max_yaw_rate", "最大转向角速度"),
    ]
    
    print("=" * 80)
    print("对抗等级参数对比表")
    print("=" * 80)
    
    # 打印表头
    header = f"{'参数':20s}"
    for level in levels:
        header += f"{level:>12s}"
    print(header)
    print("-" * 80)
    
    # 打印参数值
    for param_name, param_desc in key_params:
        row = f"{param_desc:20s}"
        for level in levels:
            params = ADVERSARIAL_LEVELS[level]
            value = getattr(params, param_name, "N/A")
            if isinstance(value, float):
                row += f"{value:>12.1f}"
            else:
                row += f"{value:>12s}"
        print(row)
    
    print("=" * 80)


def export_config(format_type: str, level: Optional[str] = None):
    """导出配置"""
    from .adversarial_config import get_adversarial_config, ADVERSARIAL_LEVELS
    
    if level:
        levels_to_export = [level]
    else:
        levels_to_export = ["mild", "standard", "aggressive", "extreme"]
    
    if format_type == "yaml":
        print("# 对抗等级配置导出")
        print("# 生成时间:", __import__('datetime').datetime.now().isoformat())
        print()
        
        for lvl in levels_to_export:
            params = get_adversarial_config(lvl)
            print(f"{lvl}:")
            for field in params.__dataclass_fields__:
                if field not in ['level_name', 'level_description']:
                    value = getattr(params, field)
                    print(f"  {field}: {value}")
            print()
    
    elif format_type == "json":
        export_data = {}
        for lvl in levels_to_export:
            params = get_adversarial_config(lvl)
            export_data[lvl] = params.to_dict()
        print(json.dumps(export_data, indent=2, ensure_ascii=False))
    
    else:
        print(f"错误: 不支持的格式 '{format_type}'")
        print("支持的格式: yaml, json")


def main():
    parser = argparse.ArgumentParser(
        description="对抗等级配置 CLI 工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m adversarial_impl.cli list
  python -m adversarial_impl.cli show aggressive
  python -m adversarial_impl.cli compare
  python -m adversarial_impl.cli export yaml
  python -m adversarial_impl.cli export json --level aggressive
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="可用命令")
    
    # list 命令
    subparsers.add_parser("list", help="列出所有可用的对抗等级")
    
    # show 命令
    show_parser = subparsers.add_parser("show", help="显示指定等级的详细参数")
    show_parser.add_argument("level", type=str, help="等级名称 (mild/standard/aggressive/extreme)")
    
    # compare 命令
    subparsers.add_parser("compare", help="比较所有等级的关键参数")
    
    # export 命令
    export_parser = subparsers.add_parser("export", help="导出配置")
    export_parser.add_argument("format", type=str, choices=["yaml", "json"], help="导出格式")
    export_parser.add_argument("--level", "-l", type=str, default=None, help="指定等级 (可选)")
    
    args = parser.parse_args()
    
    if args.command == "list":
        list_levels()
    elif args.command == "show":
        show_level(args.level)
    elif args.command == "compare":
        compare_levels()
    elif args.command == "export":
        export_config(args.format, args.level)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
