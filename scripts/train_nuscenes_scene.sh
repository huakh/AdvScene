#!/bin/bash
# =============================================================================
# nuScenes 场景训练脚本 - HUGSIM 专用
# =============================================================================
#
# 用法:
#   ./train_nuscenes_scene.sh <场景名> [GPU_ID]
#
# 示例:
#   ./train_nuscenes_scene.sh scene-0167 0
#
# 注意: 需要先运行 process_nuscenes_scene.sh 完成数据预处理
# =============================================================================

set -e

# 检查参数
if [ $# -lt 1 ]; then
    echo "用法: $0 <场景名> [GPU_ID]"
    echo ""
    echo "示例:"
    echo "  $0 scene-0167 0"
    exit 1
fi

# 参数设置
SEQ=$1
CUDA=${2:-0}

# 路径设置
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
SOURCE_PATH="${PROJECT_ROOT}/outputs/preprocessing/nuscenes/${SEQ}"
MODEL_PATH="${PROJECT_ROOT}/outputs/models/nuscenes/${SEQ}"
EXPORT_PATH="${PROJECT_ROOT}/assets/scenes/nuscenes/${SEQ}"

# 检查预处理数据是否存在
if [ ! -f "${SOURCE_PATH}/meta_data.json" ]; then
    echo "错误: 预处理数据不存在: ${SOURCE_PATH}"
    echo "请先运行: ./process_nuscenes_scene.sh ${SEQ}"
    exit 1
fi

# 激活环境
source "${PROJECT_ROOT}/scripts/activate_hugsim.sh"
export CUDA_VISIBLE_DEVICES=${CUDA}

echo "=============================================="
echo "nuScenes 场景训练脚本 - HUGSIM"
echo "=============================================="
echo "场景: ${SEQ}"
echo "GPU: ${CUDA}"
echo "源数据: ${SOURCE_PATH}"
echo "模型输出: ${MODEL_PATH}"
echo "=============================================="

mkdir -p ${MODEL_PATH}

# ===================== 步骤 1: 训练地面模型 =====================
echo ""
echo "========== 步骤 1/3: 训练地面模型 =========="
if [ -f "${MODEL_PATH}/ground/iteration_10000/ground.pth" ]; then
    echo "[跳过] 地面模型已存在"
else
    cd ${PROJECT_ROOT}
    python -u train_ground.py \
        --data_cfg ./configs/nusc.yaml \
        --source_path ${SOURCE_PATH} \
        --model_path ${MODEL_PATH}
    echo "[完成]"
fi

# ===================== 步骤 2: 训练场景模型 =====================
echo ""
echo "========== 步骤 2/3: 训练场景模型 =========="
if [ -d "${MODEL_PATH}/point_cloud/iteration_30000" ]; then
    echo "[跳过] 场景模型已存在"
else
    cd ${PROJECT_ROOT}
    python -u train.py \
        --data_cfg ./configs/nusc.yaml \
        --source_path ${SOURCE_PATH} \
        --model_path ${MODEL_PATH}
    echo "[完成]"
fi

# ===================== 步骤 3: 导出场景 =====================
echo ""
echo "========== 步骤 3/3: 导出场景 =========="
if [ -f "${EXPORT_PATH}/scene.pth" ]; then
    echo "[跳过] 场景已导出"
else
    mkdir -p ${EXPORT_PATH}
    cd ${PROJECT_ROOT}
    python eval_render/export_scene.py \
        --model_path ${MODEL_PATH} \
        --output_path ${EXPORT_PATH} \
        --iteration 30000
    echo "[完成]"
fi

echo ""
echo "=============================================="
echo "训练完成!"
echo "=============================================="
echo ""
echo "导出场景位置: ${EXPORT_PATH}"
echo ""
echo "现在可以使用该场景进行仿真:"
echo "  python closed_loop.py --scenario_path ./configs/benchmark/nuscenes/xxx.yaml ..."
echo ""
echo "=============================================="
