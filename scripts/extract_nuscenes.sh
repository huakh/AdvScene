#!/bin/bash
# =============================================================================
# nuScenes 数据集解压脚本 - HUGSIM 专用
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
DATA_DIR="${PROJECT_ROOT}/assets/nuscenes"

cd ${DATA_DIR}

echo "=============================================="
echo "nuScenes 解压脚本 - HUGSIM"
echo "=============================================="
echo "数据目录: ${DATA_DIR}"
echo "=============================================="

# 检查文件是否存在
if [ ! -f "v1.0-trainval_meta.tgz" ]; then
    echo "错误: 未找到 v1.0-trainval_meta.tgz"
    exit 1
fi

# ===================== 步骤 1: 解压元数据 =====================
echo ""
echo "========== 步骤 1/3: 解压元数据 =========="
if [ -d "v1.0-trainval" ]; then
    echo "[跳过] v1.0-trainval 目录已存在"
else
    echo "解压 v1.0-trainval_meta.tgz ..."
    tar -xzf v1.0-trainval_meta.tgz
    echo "[完成]"
fi

# ===================== 步骤 2: 解压地图 =====================
echo ""
echo "========== 步骤 2/3: 解压地图数据 =========="
if [ -d "maps" ]; then
    echo "[跳过] maps 目录已存在"
else
    echo "解压 nuScenes-map-expansion-v1.3.zip ..."
    unzip -q nuScenes-map-expansion-v1.3.zip
    echo "[完成]"
fi

# ===================== 步骤 3: 解压传感器数据 =====================
echo ""
echo "========== 步骤 3/3: 解压传感器数据 =========="

# 检查是否已经解压（通过检查 samples 目录）
if [ -d "samples" ] && [ -d "sweeps" ]; then
    # 检查是否有足够的子目录
    sample_count=$(ls -d samples/*/ 2>/dev/null | wc -l)
    sweep_count=$(ls -d sweeps/*/ 2>/dev/null | wc -l)
    if [ "$sample_count" -gt 5 ] && [ "$sweep_count" -gt 5 ]; then
        echo "[跳过] samples 和 sweeps 目录已存在且包含数据"
    else
        echo "目录存在但可能不完整，继续解压..."
    fi
fi

# 解压相机数据
echo ""
echo ">>> 解压相机数据 (10个文件)..."
for i in $(seq -f "%02g" 1 10); do
    file="v1.0-trainval${i}_blobs_camera.tgz"
    if [ -f "$file" ]; then
        echo "  解压 $file ..."
        tar -xzf "$file"
    fi
done
echo "[相机数据完成]"

# 解压 LiDAR 数据
echo ""
echo ">>> 解压 LiDAR 数据 (10个文件)..."
for i in $(seq -f "%02g" 1 10); do
    file="v1.0-trainval${i}_blobs_lidar.tgz"
    if [ -f "$file" ]; then
        echo "  解压 $file ..."
        tar -xzf "$file"
    fi
done
echo "[LiDAR数据完成]"

# ===================== 验证解压结果 =====================
echo ""
echo "=============================================="
echo "验证解压结果..."
echo "=============================================="

check_dir() {
    if [ -d "$1" ]; then
        count=$(find "$1" -type f 2>/dev/null | wc -l)
        echo "✓ $1 (${count} 文件)"
    else
        echo "✗ $1 (缺失)"
    fi
}

check_dir "v1.0-trainval"
check_dir "maps"
check_dir "samples"
check_dir "sweeps"

echo ""
echo "=============================================="
echo "解压完成!"
echo "=============================================="
echo ""
echo "目录结构:"
echo "${DATA_DIR}/"
echo "├── maps/"
echo "├── samples/"
echo "├── sweeps/"
echo "└── v1.0-trainval/"
echo ""
echo "下一步: 使用 ASAP 生成 12Hz 标注"
echo "  cd ${PROJECT_ROOT}/ASAP"
echo "  mkdir -p data && ln -sf ${DATA_DIR} data/nuscenes"
echo "  bash scripts/ann_generator.sh 12 --ann_strategy 'interp'"
echo ""
echo "=============================================="
