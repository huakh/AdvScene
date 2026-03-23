"""
从已有的仿真输出帧图片生成视频，无需重新运行闭环仿真。

用法:
    # 单个场景
    python scripts/generate_video_from_frames.py \
        outputs/simulation/ltf/scene-0167_1npc_rearleft_attack_run1

    # 多个场景
    python scripts/generate_video_from_frames.py \
        outputs/simulation/ltf/scene-0167_1npc_rearleft_attack_run1 \
        outputs/simulation/ltf/scene-0001_1npc_frontleft_attack_run1

    # 通配符 (shell 展开)
    python scripts/generate_video_from_frames.py \
        outputs/simulation/ltf/scene-0167_*

    # 为 ltf 目录下所有缺失视频的场景生成
    python scripts/generate_video_from_frames.py --scan outputs/simulation/ltf

    # 自定义 fps 和输出文件名
    python scripts/generate_video_from_frames.py --fps 8 --output-name video_front.mp4 \
        outputs/simulation/ltf/scene-0167_1npc_rearleft_attack_run1
"""

import argparse
import os
import sys
import glob
from pathlib import Path

import numpy as np
from PIL import Image
from moviepy import ImageSequenceClip


AD_SUBDIRS = ["ltf", "uniad", "vad"]


def find_frame_dir(sim_output_dir: str) -> tuple[str, list[str]]:
    """在仿真输出目录中定位帧图片所在的子目录，返回 (frame_dir, sorted_image_paths)。"""
    sim_output_dir = str(sim_output_dir)

    for subdir in AD_SUBDIRS:
        candidate = os.path.join(sim_output_dir, subdir)
        if os.path.isdir(candidate):
            jpgs = sorted(glob.glob(os.path.join(candidate, "*.jpg")))
            if jpgs:
                return candidate, jpgs

    jpgs = sorted(glob.glob(os.path.join(sim_output_dir, "*.jpg")))
    if jpgs:
        return sim_output_dir, jpgs

    return "", []


def frames_to_video(image_paths: list[str], output_path: str, fps: int = 4) -> bool:
    """将帧图片序列拼接为 mp4 视频。"""
    frames = []
    for p in image_paths:
        img = np.array(Image.open(p).convert("RGB"))
        frames.append(img)

    if not frames:
        return False

    clip = ImageSequenceClip(frames, fps=fps)
    clip.write_videofile(output_path, logger=None)
    return True


def process_one(sim_output_dir: str, fps: int, output_name: str, force: bool) -> bool:
    """为单个场景生成视频，返回是否成功。"""
    video_path = os.path.join(sim_output_dir, output_name)

    if os.path.exists(video_path) and not force:
        print(f"  [跳过] 已存在: {video_path}")
        return True

    frame_dir, image_paths = find_frame_dir(sim_output_dir)
    if not image_paths:
        print(f"  [失败] 未找到帧图片: {sim_output_dir}")
        return False

    print(f"  [生成] {len(image_paths)} 帧 @ {fps}fps -> {video_path}")
    try:
        frames_to_video(image_paths, video_path, fps=fps)
        size_mb = os.path.getsize(video_path) / (1024 * 1024)
        print(f"  [完成] {size_mb:.1f} MB")
        return True
    except Exception as e:
        print(f"  [错误] {e}")
        return False


def scan_missing(base_dir: str) -> list[str]:
    """扫描 base_dir 下所有子目录，返回缺少 video.mp4 的目录列表。"""
    missing = []
    for entry in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, entry)
        if os.path.isdir(full) and not os.path.exists(os.path.join(full, "video.mp4")):
            _, imgs = find_frame_dir(full)
            if imgs:
                missing.append(full)
    return missing


def main():
    parser = argparse.ArgumentParser(
        description="从仿真输出的帧图片生成视频（无需重新运行仿真）"
    )
    parser.add_argument(
        "dirs", nargs="*",
        help="仿真输出目录（可指定多个）",
    )
    parser.add_argument(
        "--scan", type=str, default=None,
        help="扫描指定目录，自动为所有缺少视频的子场景生成",
    )
    parser.add_argument("--fps", type=int, default=4, help="视频帧率（默认4）")
    parser.add_argument(
        "--output-name", type=str, default="video.mp4",
        help="输出视频文件名（默认 video.mp4）",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="覆盖已有视频",
    )
    args = parser.parse_args()

    targets = list(args.dirs) if args.dirs else []

    if args.scan:
        scanned = scan_missing(args.scan)
        print(f"扫描 {args.scan}: 发现 {len(scanned)} 个缺少视频的场景")
        targets.extend(scanned)

    if not targets:
        parser.print_help()
        sys.exit(1)

    print(f"\n共 {len(targets)} 个场景待处理\n")
    success, fail = 0, 0
    for d in targets:
        name = os.path.basename(d.rstrip("/"))
        print(f"[{success + fail + 1}/{len(targets)}] {name}")
        if process_one(d, args.fps, args.output_name, args.force):
            success += 1
        else:
            fail += 1

    print(f"\n完成: {success} 成功, {fail} 失败")


if __name__ == "__main__":
    main()
