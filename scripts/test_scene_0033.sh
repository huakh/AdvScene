#!/bin/bash
#SBATCH --job-name=test_0033
#SBATCH --output=/home/huakanghui/code/HUGSIM/logs/test_scene_0033_%j.out
#SBATCH --error=/home/huakanghui/code/HUGSIM/logs/test_scene_0033_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM

# =============================================================================
# 单场景测试: scene-0033
# 验证 prepare_colmap.py camera ID 修复
# (恢复为上游原版 idx%6+1 方案，与 cam_rigid_config.json 一致)
# 所有步骤与 nuscenes_pipeline_multi.sh 完全一致
# =============================================================================

set -e

SEQ="scene-0033"

# 项目根目录
PROJECT_DIR="/home/huakanghui/code/HUGSIM"

# 所有关键路径
DATA_DIR="${PROJECT_DIR}/data"
CONFIGS_DIR="${PROJECT_DIR}/configs"
SCRIPTS_DIR="${PROJECT_DIR}/scripts"
LOGS_DIR="${PROJECT_DIR}/logs"
NUSCENES_PATH="${PROJECT_DIR}/assets/nuscenes"
INVERSEFORM_DIR="${DATA_DIR}/InverseForm"
INVERSEFORM_CKPT="${INVERSEFORM_DIR}/checkpoints/hrnet48_OCR_HMS_IF_checkpoint.pth"

# 输出路径
OUTPUT_PATH="${PROJECT_DIR}/outputs/preprocessing/nuscenes/${SEQ}"
MODEL_PATH="${PROJECT_DIR}/outputs/models/nuscenes/${SEQ}"
EXPORT_PATH="${PROJECT_DIR}/assets/scenes/nuscenes/${SEQ}"

cd "$PROJECT_DIR"
mkdir -p "$LOGS_DIR"

# =============================================================================
# 环境设置 (与 nuscenes_pipeline_multi.sh 完全一致)
# =============================================================================
export PATH="/usr/local/cuda-11.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda-11.8"

export PATH="${PROJECT_DIR}/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="${PROJECT_DIR}:${DATA_DIR}:$PYTHONPATH"
export LD_LIBRARY_PATH="${PROJECT_DIR}/.pixi/envs/default/lib:$LD_LIBRARY_PATH"

COLMAP_INSTALL="${PROJECT_DIR}/hugsim_deps/colmap_install"
if [ -f "$COLMAP_INSTALL/bin/colmap" ]; then
    export PATH="$COLMAP_INSTALL/bin:$PATH"
    echo "[环境] 使用自编译 COLMAP: $COLMAP_INSTALL/bin/colmap"
else
    echo "[警告] 自编译 COLMAP 不存在，将使用 pixi 版本"
fi

MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))

export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HF_ENDPOINT="https://hf-mirror.com"
export TORCH_HOME="${PROJECT_DIR}/.cache/torch"
export NUMEXPR_MAX_THREADS=64

JOB_TMPDIR="${PROJECT_DIR}/.cache/tmp/${SLURM_JOB_ID}_test_0033"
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

# =============================================================================
# 环境验证
# =============================================================================
COLMAP_VERSION=$(colmap help 2>&1 | head -1 | grep -oP '\d+\.\d+\.\d+' || echo "unknown")
echo "=============================================="
echo "单场景测试: $SEQ"
echo "验证 camera ID 修复 (prepare_colmap.py)"
echo "=============================================="
echo "作业 ID: $SLURM_JOB_ID"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------------"
echo "环境信息:"
echo "  COLMAP 版本: $COLMAP_VERSION"
echo "  Qt 平台: $QT_QPA_PLATFORM"
echo "  Master 端口: $MASTER_PORT"
echo "  Python: $(which python) ($(python --version 2>&1))"
echo "  CUDA: $CUDA_HOME"
echo "=============================================="

if [[ ! "$COLMAP_VERSION" =~ ^3\.9\. ]]; then
    echo "[警告] COLMAP 版本不是 3.9.x ($COLMAP_VERSION)"
fi

# =============================================================================
# 清理旧的 COLMAP 及下游产物，确保从 COLMAP 步骤开始全新处理
# =============================================================================
echo ""
echo "===== 清理旧数据（从 COLMAP 起） ====="

if [ -f "${OUTPUT_PATH}/meta_data_init.json" ]; then
    cp "${OUTPUT_PATH}/meta_data_init.json" "${OUTPUT_PATH}/meta_data.json"
    echo "  恢复 meta_data.json 到原始版本"
fi

rm -rf "${OUTPUT_PATH}/colmap_sparse"* 2>/dev/null || true
rm -f "${OUTPUT_PATH}/database.db"* 2>/dev/null || true
rm -rf "${OUTPUT_PATH}/prior" 2>/dev/null || true
rm -f "${OUTPUT_PATH}/sparse_ba.ply" 2>/dev/null || true
rm -f "${OUTPUT_PATH}/meta_data_init.json" 2>/dev/null || true
rm -f "${OUTPUT_PATH}/points3d.ply" 2>/dev/null || true
rm -f "${OUTPUT_PATH}/ground_points3d.ply" 2>/dev/null || true
rm -f "${OUTPUT_PATH}/ground_param.pkl" 2>/dev/null || true
rm -f "${OUTPUT_PATH}/.rig_ba_skipped" 2>/dev/null || true

if [ -d "${MODEL_PATH}" ]; then
    rm -rf "${MODEL_PATH}"
    echo "  清理模型目录"
fi
if [ -d "${EXPORT_PATH}" ]; then
    rm -rf "${EXPORT_PATH}"
    echo "  清理导出目录"
fi

mkdir -p "$OUTPUT_PATH" "$MODEL_PATH" "$EXPORT_PATH"
echo "  清理完成"

# =============================================================================
# 第一部分: 数据预处理 (步骤 1-10)
# =============================================================================
echo ""
echo "===== 第一部分: 数据预处理 ====="

# 步骤 1: 加载数据
echo ""
echo "--- 步骤 1/13: 加载数据并提取图像 ---"
if [ -f "${OUTPUT_PATH}/meta_data.json" ]; then
    echo "[跳过] meta_data.json 已存在"
else
    cd "$DATA_DIR"
    python "${DATA_DIR}/nusc/load.py" \
        --datapath "$NUSCENES_PATH" \
        --version "$VERSION" \
        --seq "$SEQ" \
        --out "$OUTPUT_PATH" \
        --start 0 \
        --end 180 \
        --downsample 2 \
        --video
    echo "[完成]"
fi

# 步骤 2: 可视化边界框
echo ""
echo "--- 步骤 2/13: 可视化边界框 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/utils/vis_bbox_2d.py" --out "$OUTPUT_PATH" || true
echo "[完成]"

# 步骤 3: 生成语义蒙版
echo ""
echo "--- 步骤 3/13: 生成语义分割蒙版 (InverseForm) ---"
SEMANTICS_CAM_COUNT=$(find "${OUTPUT_PATH}/semantics" -maxdepth 1 -type d -name "CAM_*" 2>/dev/null | wc -l)
if [ -d "${OUTPUT_PATH}/semantics" ] && [ "$SEMANTICS_CAM_COUNT" -eq 6 ]; then
    echo "[跳过] semantics 目录已存在且完整(6个相机)"
else
    cd "$INVERSEFORM_DIR"
    export CUDA_VISIBLE_DEVICES=0
    for cam in FRONT FRONT_LEFT FRONT_RIGHT BACK_LEFT BACK_RIGHT BACK; do
        echo "  处理 CAM_${cam}... (端口: $MASTER_PORT)"
        torchrun --nproc_per_node=1 --master_port=$MASTER_PORT "${INVERSEFORM_DIR}/validation.py" \
            --input_dir "${OUTPUT_PATH}/images/CAM_${cam}" \
            --output_dir "${OUTPUT_PATH}/semantics/CAM_${cam}" \
            --model_path "$INVERSEFORM_CKPT" \
            --arch "ocrnet.HRNet_Mscale" --hrnet_base "48" --has_edge True
    done
    echo "[完成]"
fi

# 步骤 4: 创建动态物体蒙版
echo ""
echo "--- 步骤 4/13: 创建动态物体蒙版 ---"
if [ -d "${OUTPUT_PATH}/masks" ] && [ "$(ls -A "${OUTPUT_PATH}/masks/CAM_FRONT" 2>/dev/null)" ]; then
    echo "[跳过] masks 目录已存在且有内容"
else
    cd "$DATA_DIR"
    python "${DATA_DIR}/utils/create_dynamic_mask.py" \
        --data_path "$OUTPUT_PATH" \
        --data_type nuscenes
    echo "[完成]"
fi

# 步骤 5: COLMAP 稀疏重建 (关键验证步骤)
echo ""
echo "--- 步骤 5/13: COLMAP 稀疏重建 ---"
echo "  [测试] 此步骤验证 camera ID 修复"
echo "  COLMAP 版本: $COLMAP_VERSION"
echo "  Qt 平台: $QT_QPA_PLATFORM"

cd "$DATA_DIR"
python "${DATA_DIR}/nusc/prepare_colmap.py" -i "$OUTPUT_PATH" 2>&1 | tee "${LOGS_DIR}/${SEQ}_colmap_test.log"

# 验证 rig BA 结果
echo ""
echo "--- rig BA 验证 ---"
if [ ! -d "${OUTPUT_PATH}/colmap_sparse_ba" ] || [ -z "$(ls -A "${OUTPUT_PATH}/colmap_sparse_ba" 2>/dev/null)" ]; then
    echo "[失败] colmap_sparse_ba 目录为空或不存在"
    echo "       请检查日志: ${LOGS_DIR}/${SEQ}_colmap_test.log"
    exit 1
fi

if [ -f "${OUTPUT_PATH}/colmap_sparse_ba/images.bin" ] && [ -f "${OUTPUT_PATH}/colmap_sparse_tri/images.bin" ]; then
    BA_MD5=$(md5sum "${OUTPUT_PATH}/colmap_sparse_ba/images.bin" | cut -d' ' -f1)
    TRI_MD5=$(md5sum "${OUTPUT_PATH}/colmap_sparse_tri/images.bin" | cut -d' ' -f1)
    echo "  colmap_sparse_ba/images.bin MD5: ${BA_MD5}"
    echo "  colmap_sparse_tri/images.bin MD5: ${TRI_MD5}"
    if [ "$BA_MD5" = "$TRI_MD5" ]; then
        echo "[警告] rig BA 可能未优化位姿 (images.bin MD5 相同)"
        echo "       检查 COLMAP 日志确认 rig BA 是否成功"
        if grep -q "命令返回非零退出码" "${LOGS_DIR}/${SEQ}_colmap_test.log" 2>/dev/null; then
            echo "       COLMAP 日志确认 rig BA 返回非零退出码"
        fi
    else
        echo "[成功] rig BA 已优化位姿 (MD5 不同)"
    fi
fi

# 检查 COLMAP 日志中是否有错误
if grep -q "Aborted\|SIGABRT\|命令返回非零退出码" "${LOGS_DIR}/${SEQ}_colmap_test.log" 2>/dev/null; then
    echo "[警告] COLMAP 日志中存在错误信息:"
    grep "Aborted\|SIGABRT\|命令返回非零退出码" "${LOGS_DIR}/${SEQ}_colmap_test.log"
fi
echo "[完成]"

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

# =============================================================================
# 第二部分: 模型训练 (步骤 11-13)
# =============================================================================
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

# =============================================================================
# 清理临时文件
# =============================================================================
if [ -d "$JOB_TMPDIR" ]; then
    rm -rf "$JOB_TMPDIR"
fi

# =============================================================================
# 最终状态汇总
# =============================================================================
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

# 如果有训练 results.json，显示最终指标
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
echo "  stdout: ${LOGS_DIR}/test_scene_0033_${SLURM_JOB_ID}.out"
echo "  stderr: ${LOGS_DIR}/test_scene_0033_${SLURM_JOB_ID}.err"
echo "  COLMAP: ${LOGS_DIR}/${SEQ}_colmap_test.log"
echo "=============================================="
