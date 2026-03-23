#!/bin/bash
#SBATCH --job-name=nusc_train
#SBATCH --output=logs/nusc_train_%A_%a.out
#SBATCH --error=logs/nusc_train_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM
#SBATCH --array=0-849%10

# =============================================================================
# nuScenes 批量训练脚本 - HUGSIM
# =============================================================================
#
# 用法:
#   sbatch scripts/train_nuscenes_batch.sh                    # 训练所有场景
#   sbatch --array=0-99%10 scripts/train_nuscenes_batch.sh    # 只训练前100个
#
# 注意:
#   - 需要先运行 process_nuscenes_batch.sh 完成预处理
#   - 每个任务训练一个场景并导出
#
# =============================================================================

set -e

# 项目根目录
PROJECT_DIR="/home/huakanghui/code/HUGSIM"
cd "$PROJECT_DIR"

# 创建日志目录
mkdir -p logs

# 设置环境
export PATH="/usr/local/cuda-11.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda-11.8"
export PATH="$PROJECT_DIR/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

# 场景列表文件
SCENE_LIST_FILE="$PROJECT_DIR/scripts/nuscenes_scene_list.txt"

if [ ! -f "$SCENE_LIST_FILE" ]; then
    echo "错误: 场景列表文件不存在: $SCENE_LIST_FILE"
    echo "请先运行预处理脚本生成场景列表"
    exit 1
fi

# 获取当前任务对应的场景名
SEQ=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SCENE_LIST_FILE")

if [ -z "$SEQ" ]; then
    echo "错误: 无法获取场景名 (TASK_ID=$SLURM_ARRAY_TASK_ID)"
    exit 1
fi

# 路径设置
SOURCE_PATH="$PROJECT_DIR/outputs/preprocessing/nuscenes/$SEQ"
MODEL_PATH="$PROJECT_DIR/outputs/models/nuscenes/$SEQ"
EXPORT_PATH="$PROJECT_DIR/assets/scenes/nuscenes/$SEQ"

echo "=============================================="
echo "nuScenes 模型训练 - SLURM 批量任务"
echo "=============================================="
echo "任务 ID: $SLURM_ARRAY_TASK_ID / $SLURM_ARRAY_TASK_COUNT"
echo "作业 ID: $SLURM_JOB_ID"
echo "场景名: $SEQ"
echo "源数据: $SOURCE_PATH"
echo "模型输出: $MODEL_PATH"
echo "导出路径: $EXPORT_PATH"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

# 检查预处理数据是否存在
if [ ! -f "$SOURCE_PATH/meta_data.json" ]; then
    echo "错误: 预处理数据不存在: $SOURCE_PATH"
    echo "请先运行预处理脚本: sbatch scripts/process_nuscenes_batch.sh"
    exit 1
fi

if [ ! -f "$SOURCE_PATH/ground_points3d.ply" ]; then
    echo "错误: 预处理未完成，缺少 ground_points3d.ply"
    exit 1
fi

# 检查是否已完成
if [ -f "$EXPORT_PATH/scene.pth" ]; then
    echo "[跳过] 场景 $SEQ 已完成训练和导出"
    exit 0
fi

# 创建输出目录
mkdir -p "$MODEL_PATH"
mkdir -p "$EXPORT_PATH"

# ==================== 步骤 1: 训练地面模型 ====================
echo ""
echo "========== 步骤 1/3: 训练地面模型 =========="
if [ -d "$MODEL_PATH/ground" ] && [ -f "$MODEL_PATH/ground/iteration_10000/ground.pth" ]; then
    echo "[跳过] 地面模型已存在"
else
    cd "$PROJECT_DIR"
    python -u train_ground.py \
        --data_cfg ./configs/nusc.yaml \
        --source_path "$SOURCE_PATH" \
        --model_path "$MODEL_PATH"
    echo "[完成]"
fi

# ==================== 步骤 2: 训练场景模型 ====================
echo ""
echo "========== 步骤 2/3: 训练场景模型 =========="
if [ -d "$MODEL_PATH/point_cloud/iteration_30000" ]; then
    echo "[跳过] 场景模型已存在"
else
    cd "$PROJECT_DIR"
    python -u train.py \
        --data_cfg ./configs/nusc.yaml \
        --source_path "$SOURCE_PATH" \
        --model_path "$MODEL_PATH"
    echo "[完成]"
fi

# ==================== 步骤 3: 导出场景 ====================
echo ""
echo "========== 步骤 3/3: 导出场景 =========="
if [ -f "$EXPORT_PATH/scene.pth" ]; then
    echo "[跳过] 场景已导出"
else
    cd "$PROJECT_DIR"
    python eval_render/export_scene.py \
        --model_path "$MODEL_PATH" \
        --output_path "$EXPORT_PATH" \
        --iteration 30000
    echo "[完成]"
fi

# ==================== 完成 ====================
echo ""
echo "=============================================="
echo "场景 $SEQ 训练完成!"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "导出位置: $EXPORT_PATH"
echo "=============================================="
