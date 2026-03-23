#!/bin/bash
#SBATCH --job-name=test_0033c
#SBATCH --output=/home/huakanghui/code/HUGSIM/logs/test_scene_0033_continue_%j.out
#SBATCH --error=/home/huakanghui/code/HUGSIM/logs/test_scene_0033_continue_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM

# =============================================================================
# 单场景测试 (续): scene-0033
# COLMAP 已完成 (rig BA 修复验证通过), 继续步骤 6-13
# =============================================================================

set -e

SEQ="scene-0033"

PROJECT_DIR="/home/huakanghui/code/HUGSIM"
DATA_DIR="${PROJECT_DIR}/data"
CONFIGS_DIR="${PROJECT_DIR}/configs"
LOGS_DIR="${PROJECT_DIR}/logs"

OUTPUT_PATH="${PROJECT_DIR}/outputs/preprocessing/nuscenes/${SEQ}"
MODEL_PATH="${PROJECT_DIR}/outputs/models/nuscenes/${SEQ}"
EXPORT_PATH="${PROJECT_DIR}/assets/scenes/nuscenes/${SEQ}"

cd "$PROJECT_DIR"
mkdir -p "$LOGS_DIR" "$MODEL_PATH" "$EXPORT_PATH"

# 环境设置 (与 nuscenes_pipeline_multi.sh 一致)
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

MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HF_ENDPOINT="https://hf-mirror.com"
export TORCH_HOME="${PROJECT_DIR}/.cache/torch"
export NUMEXPR_MAX_THREADS=64
JOB_TMPDIR="${PROJECT_DIR}/.cache/tmp/${SLURM_JOB_ID}_test_0033c"
mkdir -p "$JOB_TMPDIR"
export TMPDIR="$JOB_TMPDIR"
export TEMP="$JOB_TMPDIR"
export TMP="$JOB_TMPDIR"
export NCCL_SHM_DISABLE=1
export QT_QPA_PLATFORM=offscreen
export XDG_RUNTIME_DIR="${JOB_TMPDIR}/runtime"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"
export EGL_PLATFORM=surfaceless
mkdir -p "$HF_HOME" "$TORCH_HOME"

VERSION="interp_12Hz_trainval"
BASE_CFG="${CONFIGS_DIR}/gs_base.yaml"
DATA_CFG="${CONFIGS_DIR}/nusc.yaml"

echo "=============================================="
echo "单场景测试 (续): $SEQ"
echo "=============================================="
echo "作业 ID: $SLURM_JOB_ID"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

# 前置检查: COLMAP 已完成
if [ ! -f "${OUTPUT_PATH}/colmap_sparse_ba/images.bin" ]; then
    echo "[错误] colmap_sparse_ba 不存在，请先运行 COLMAP 步骤"
    exit 1
fi

BA_MD5=$(md5sum "${OUTPUT_PATH}/colmap_sparse_ba/images.bin" | cut -d' ' -f1)
TRI_MD5=$(md5sum "${OUTPUT_PATH}/colmap_sparse_tri/images.bin" | cut -d' ' -f1)
echo "rig BA 验证: images.bin MD5 ba=$BA_MD5 tri=$TRI_MD5"
if [ "$BA_MD5" != "$TRI_MD5" ]; then
    echo "[确认] rig BA 已成功优化位姿"
else
    echo "[警告] rig BA 内容相同，可能未成功"
fi

# 步骤 6: 转换为 PLY 格式
echo ""
echo "--- 步骤 6/13: 转换 COLMAP 模型为 PLY ---"
if [ -f "${OUTPUT_PATH}/sparse_ba.ply" ]; then
    echo "[跳过] sparse_ba.ply 已存在"
else
    colmap model_converter \
        --input_path "${OUTPUT_PATH}/colmap_sparse_tri" \
        --output_path "${OUTPUT_PATH}/sparse_ba.ply" \
        --output_type PLY
    echo "[完成]"
fi

# 步骤 7: 更新相机位姿
echo ""
echo "--- 步骤 7/13: 更新相机位姿 ---"
if [ -f "${OUTPUT_PATH}/meta_data_init.json" ]; then
    echo "[跳过] 相机位姿已更新"
else
    cd "$DATA_DIR"
    python "${DATA_DIR}/colmap/update_campose.py" --datapath "$OUTPUT_PATH"
    python "${DATA_DIR}/utils/vis_bbox_2d.py" --out "$OUTPUT_PATH" || true
    echo "[完成]"
fi

# 步骤 8: 估计深度
echo ""
echo "--- 步骤 8/13: 估计深度 (UniDepth) ---"
if [ -d "${OUTPUT_PATH}/depth" ]; then
    echo "[跳过] depth 目录已存在"
else
    cd "$DATA_DIR"
    python "${DATA_DIR}/utils/estimate_depth.py" --out "$OUTPUT_PATH"
    echo "[完成]"
fi

# 步骤 9: 合并非地面深度点云
echo ""
echo "--- 步骤 9/13: 合并非地面深度点云 ---"
if [ -f "${OUTPUT_PATH}/points3d.ply" ]; then
    echo "[跳过] points3d.ply 已存在"
else
    cd "$DATA_DIR"
    python "${DATA_DIR}/utils/merge_depth_wo_ground.py" \
        --out "$OUTPUT_PATH" \
        --total 200000
    echo "[完成]"
fi

# 步骤 10: 合并地面深度点云
echo ""
echo "--- 步骤 10/13: 合并地面深度点云 ---"
if [ -f "${OUTPUT_PATH}/ground_points3d.ply" ]; then
    echo "[跳过] ground_points3d.ply 已存在"
else
    cd "$DATA_DIR"
    python "${DATA_DIR}/utils/merge_depth_ground.py" \
        --out "$OUTPUT_PATH" \
        --total 200000 \
        --datatype nuscenes
    echo "[完成]"
fi

# 第二部分: 模型训练
echo ""
echo "===== 第二部分: 模型训练 ====="

if [ ! -f "${OUTPUT_PATH}/ground_points3d.ply" ] || [ ! -f "${OUTPUT_PATH}/points3d.ply" ]; then
    echo "[错误] 预处理未完成，跳过训练!"
    exit 1
fi

# 步骤 11: 训练地面模型
echo ""
echo "--- 步骤 11/13: 训练地面模型 ---"
if [ -f "${MODEL_PATH}/ckpts/ground_chkpnt30000.pth" ]; then
    echo "[跳过] 地面模型已存在"
else
    cd "$PROJECT_DIR"
    python -u "${PROJECT_DIR}/train_ground.py" \
        --base_cfg "$BASE_CFG" \
        --data_cfg "$DATA_CFG" \
        --source_path "$OUTPUT_PATH" \
        --model_path "$MODEL_PATH"
    echo "[完成]"
fi

# 步骤 12: 训练场景模型
echo ""
echo "--- 步骤 12/13: 训练场景模型 ---"
if [ -f "${MODEL_PATH}/ckpts/chkpnt30000.pth" ]; then
    echo "[跳过] 场景模型已存在"
else
    cd "$PROJECT_DIR"
    python -u "${PROJECT_DIR}/train.py" \
        --base_cfg "$BASE_CFG" \
        --data_cfg "$DATA_CFG" \
        --source_path "$OUTPUT_PATH" \
        --model_path "$MODEL_PATH"
    echo "[完成]"
fi

# 步骤 13: 导出场景
echo ""
echo "--- 步骤 13/13: 导出场景 ---"
if [ -f "${EXPORT_PATH}/scene.pth" ]; then
    echo "[跳过] 场景已导出"
else
    cd "$PROJECT_DIR"
    python "${PROJECT_DIR}/eval_render/export_scene.py" \
        --model_path "$MODEL_PATH" \
        --output_path "$EXPORT_PATH" \
        --iteration 30000
    echo "[完成]"
fi

# 清理
if [ -d "$JOB_TMPDIR" ]; then
    rm -rf "$JOB_TMPDIR"
fi

# 最终状态汇总
echo ""
echo "=============================================="
echo "测试完成: $SEQ"
echo "=============================================="
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
echo "产物检查:"

check_file() {
    if [ -f "$1" ]; then
        SIZE=$(stat -c%s "$1")
        echo "  [OK] $(basename "$1") (${SIZE} 字节)"
    elif [ -d "$1" ]; then
        COUNT=$(find "$1" -type f | wc -l)
        echo "  [OK] $(basename "$1")/ (${COUNT} 个文件)"
    else
        echo "  [缺失] $(basename "$1")"
    fi
}

echo "预处理:"
check_file "${OUTPUT_PATH}/meta_data.json"
check_file "${OUTPUT_PATH}/meta_data_init.json"
check_file "${OUTPUT_PATH}/colmap_sparse_tri"
check_file "${OUTPUT_PATH}/colmap_sparse_ba"
check_file "${OUTPUT_PATH}/sparse_ba.ply"
check_file "${OUTPUT_PATH}/points3d.ply"
check_file "${OUTPUT_PATH}/ground_points3d.ply"
check_file "${OUTPUT_PATH}/ground_param.pkl"

echo "模型:"
check_file "${MODEL_PATH}/ckpts/ground_chkpnt30000.pth"
check_file "${MODEL_PATH}/ckpts/chkpnt30000.pth"
check_file "${MODEL_PATH}/results.json"

echo "导出:"
check_file "${EXPORT_PATH}/scene.pth"
check_file "${EXPORT_PATH}/cfg.yaml"
check_file "${EXPORT_PATH}/meta_data.json"

if [ -f "${MODEL_PATH}/results.json" ]; then
    echo ""
    echo "训练指标:"
    python3 -c "
import json
with open('${MODEL_PATH}/results.json') as f:
    r = json.load(f)
for k in sorted(r.keys(), key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else 0):
    v = r[k]
    if isinstance(v, dict):
        psnr = v.get('PSNR', 'N/A')
        ssim = v.get('SSIM', 'N/A')
        lpips = v.get('Lpips', 'N/A')
        print(f'  {k}: PSNR={psnr}, SSIM={ssim}, Lpips={lpips}')
" 2>/dev/null || echo "  (无法解析 results.json)"
fi

echo ""
echo "日志文件:"
echo "  stdout: ${LOGS_DIR}/test_scene_0033_continue_${SLURM_JOB_ID}.out"
echo "  stderr: ${LOGS_DIR}/test_scene_0033_continue_${SLURM_JOB_ID}.err"
echo "  COLMAP: ${LOGS_DIR}/${SEQ}_colmap_test.log"
echo "=============================================="
