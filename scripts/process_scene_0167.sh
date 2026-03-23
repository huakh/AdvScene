#!/bin/bash
# =============================================================================
# 处理 scene-0167 完整流水线 - 全部帧（不限制15秒）
# =============================================================================

set -e

SEQ="scene-0167"

PROJECT_DIR="/home/huakanghui/code/HUGSIM"
DATA_DIR="${PROJECT_DIR}/data"
CONFIGS_DIR="${PROJECT_DIR}/configs"
NUSCENES_PATH="${PROJECT_DIR}/assets/nuscenes"
INVERSEFORM_DIR="${DATA_DIR}/InverseForm"
INVERSEFORM_CKPT="${INVERSEFORM_DIR}/checkpoints/hrnet48_OCR_HMS_IF_checkpoint.pth"

OUTPUT_PATH="${PROJECT_DIR}/outputs/preprocessing/nuscenes/${SEQ}"
MODEL_PATH="${PROJECT_DIR}/outputs/models/nuscenes/${SEQ}"
EXPORT_PATH="${PROJECT_DIR}/assets/scenes/nuscenes/${SEQ}"

VERSION="interp_12Hz_trainval"
BASE_CFG="${CONFIGS_DIR}/gs_base.yaml"
DATA_CFG="${CONFIGS_DIR}/nusc.yaml"

cd "$PROJECT_DIR"

# 环境设置
export PATH="/usr/local/cuda-11.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda-11.8"
export PATH="${PROJECT_DIR}/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="${PROJECT_DIR}:${DATA_DIR}:$PYTHONPATH"
export LD_LIBRARY_PATH="${PROJECT_DIR}/.pixi/envs/default/lib:$LD_LIBRARY_PATH"

COLMAP_INSTALL="${PROJECT_DIR}/hugsim_deps/colmap_install"
if [ -f "$COLMAP_INSTALL/bin/colmap" ]; then
    export PATH="$COLMAP_INSTALL/bin:$PATH"
fi

MASTER_PORT=29700
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HF_ENDPOINT="https://hf-mirror.com"
export TORCH_HOME="${PROJECT_DIR}/.cache/torch"
export NUMEXPR_MAX_THREADS=64
export QT_QPA_PLATFORM=offscreen
export CUDA_VISIBLE_DEVICES=0

JOB_TMPDIR="${PROJECT_DIR}/.cache/tmp/manual_${SEQ}"
mkdir -p "$JOB_TMPDIR"
export TMPDIR="$JOB_TMPDIR"
export XDG_RUNTIME_DIR="${JOB_TMPDIR}/runtime"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"
export EGL_PLATFORM=surfaceless
export NCCL_SHM_DISABLE=1

mkdir -p "$HF_HOME" "$TORCH_HOME"

echo "=============================================="
echo "  处理场景: $SEQ (全部帧)"
echo "  开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

# 清理旧的输出
echo "[清理] 删除旧的处理结果..."
rm -rf "$OUTPUT_PATH"
rm -rf "$MODEL_PATH"
rm -rf "$EXPORT_PATH"

mkdir -p "$OUTPUT_PATH"
mkdir -p "$MODEL_PATH"
mkdir -p "$EXPORT_PATH"

# =========================================================================
# 第一部分: 数据预处理
# =========================================================================
echo ""
echo "===== 第一部分: 数据预处理 ====="

# 步骤 1: 加载数据（不传 --end，处理全部帧）
echo ""
echo "--- 步骤 1/13: 加载数据并提取图像 (全部帧) ---"
cd "$DATA_DIR"
python "${DATA_DIR}/nusc/load.py" \
    --datapath "$NUSCENES_PATH" \
    --version "$VERSION" \
    --seq "$SEQ" \
    --out "$OUTPUT_PATH" \
    --start 0 \
    --downsample 2 \
    --video
echo "[完成] 步骤 1"

# 步骤 2: 可视化边界框
echo ""
echo "--- 步骤 2/13: 可视化边界框 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/utils/vis_bbox_2d.py" --out "$OUTPUT_PATH" || true
echo "[完成] 步骤 2"

# 步骤 3: 生成语义蒙版
echo ""
echo "--- 步骤 3/13: 生成语义分割蒙版 (InverseForm) ---"
cd "$INVERSEFORM_DIR"
for cam in FRONT FRONT_LEFT FRONT_RIGHT BACK_LEFT BACK_RIGHT BACK; do
    echo "  处理 CAM_${cam}..."
    torchrun --nproc_per_node=1 --master_port=$MASTER_PORT "${INVERSEFORM_DIR}/validation.py" \
        --input_dir "${OUTPUT_PATH}/images/CAM_${cam}" \
        --output_dir "${OUTPUT_PATH}/semantics/CAM_${cam}" \
        --model_path "$INVERSEFORM_CKPT" \
        --arch "ocrnet.HRNet_Mscale" --hrnet_base "48" --has_edge True
done
echo "[完成] 步骤 3"

# 步骤 4: 创建动态物体蒙版
echo ""
echo "--- 步骤 4/13: 创建动态物体蒙版 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/utils/create_dynamic_mask.py" \
    --data_path "$OUTPUT_PATH" \
    --data_type nuscenes
echo "[完成] 步骤 4"

# 步骤 5: COLMAP 稀疏重建
echo ""
echo "--- 步骤 5/13: COLMAP 稀疏重建 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/nusc/prepare_colmap.py" -i "$OUTPUT_PATH"
if [ ! -d "${OUTPUT_PATH}/colmap_sparse_ba" ] || [ -z "$(ls -A "${OUTPUT_PATH}/colmap_sparse_ba" 2>/dev/null)" ]; then
    echo "[错误] COLMAP 稀疏重建失败!"
    exit 1
fi
echo "[完成] 步骤 5"

# 步骤 6: 转换为 PLY 格式
echo ""
echo "--- 步骤 6/13: 转换 COLMAP 模型为 PLY ---"
colmap model_converter \
    --input_path "${OUTPUT_PATH}/colmap_sparse_ba" \
    --output_path "${OUTPUT_PATH}/sparse_ba.ply" \
    --output_type PLY
echo "[完成] 步骤 6"

# 步骤 7: 更新相机位姿
echo ""
echo "--- 步骤 7/13: 更新相机位姿 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/colmap/update_campose.py" --datapath "$OUTPUT_PATH"
python "${DATA_DIR}/utils/vis_bbox_2d.py" --out "$OUTPUT_PATH" || true
echo "[完成] 步骤 7"

# 步骤 8: 估计深度
echo ""
echo "--- 步骤 8/13: 估计深度 (UniDepth) ---"
cd "$DATA_DIR"
python "${DATA_DIR}/utils/estimate_depth.py" --out "$OUTPUT_PATH"
echo "[完成] 步骤 8"

# 步骤 9: 合并非地面深度点云
echo ""
echo "--- 步骤 9/13: 合并非地面深度点云 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/utils/merge_depth_wo_ground.py" \
    --out "$OUTPUT_PATH" \
    --total 200000
echo "[完成] 步骤 9"

# 步骤 10: 合并地面深度点云
echo ""
echo "--- 步骤 10/13: 合并地面深度点云 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/utils/merge_depth_ground.py" \
    --out "$OUTPUT_PATH" \
    --total 200000 \
    --datatype nuscenes
echo "[完成] 步骤 10"

# =========================================================================
# 第二部分: 模型训练
# =========================================================================
echo ""
echo "===== 第二部分: 模型训练 ====="

if [ ! -f "${OUTPUT_PATH}/ground_points3d.ply" ] || [ ! -f "${OUTPUT_PATH}/points3d.ply" ]; then
    echo "[错误] 预处理未完成，缺少点云文件!"
    exit 1
fi

# 步骤 11: 训练地面模型
echo ""
echo "--- 步骤 11/13: 训练地面模型 ---"
cd "$PROJECT_DIR"
python -u "${PROJECT_DIR}/train_ground.py" \
    --base_cfg "$BASE_CFG" \
    --data_cfg "$DATA_CFG" \
    --source_path "$OUTPUT_PATH" \
    --model_path "$MODEL_PATH"
echo "[完成] 步骤 11"

# 步骤 12: 训练场景模型
echo ""
echo "--- 步骤 12/13: 训练场景模型 ---"
cd "$PROJECT_DIR"
python -u "${PROJECT_DIR}/train.py" \
    --base_cfg "$BASE_CFG" \
    --data_cfg "$DATA_CFG" \
    --source_path "$OUTPUT_PATH" \
    --model_path "$MODEL_PATH"
echo "[完成] 步骤 12"

# 步骤 13: 导出场景
echo ""
echo "--- 步骤 13/13: 导出场景 ---"
cd "$PROJECT_DIR"
python "${PROJECT_DIR}/eval_render/export_scene.py" \
    --model_path "$MODEL_PATH" \
    --output_path "$EXPORT_PATH" \
    --iteration 30000
echo "[完成] 步骤 13"

# 清理临时文件
rm -rf "$JOB_TMPDIR"

echo ""
echo "=============================================="
echo "  场景 $SEQ 全部处理完成!"
echo "  结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
