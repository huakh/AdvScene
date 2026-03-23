#!/bin/bash
# =============================================================================
# 重新处理 scene-0167 (跳过 rig BA，使用 prior 位姿)
# 使用方式:
#   sbatch scripts/retrain_scene_0167.sh    # 集群提交
#   bash  scripts/retrain_scene_0167.sh     # 本地直接运行 (需要 GPU)
# =============================================================================
#SBATCH --job-name=retrain_0167
#SBATCH --output=/home/huakanghui/code/HUGSIM/logs/retrain_0167_%j.out
#SBATCH --error=/home/huakanghui/code/HUGSIM/logs/retrain_0167_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM

set -e

SEQ="scene-0167"
PROJECT_DIR="/home/huakanghui/code/HUGSIM"
DATA_DIR="${PROJECT_DIR}/data"
CONFIGS_DIR="${PROJECT_DIR}/configs"
NUSCENES_PATH="${PROJECT_DIR}/assets/nuscenes"
INVERSEFORM_DIR="${DATA_DIR}/InverseForm"
INVERSEFORM_CKPT="${INVERSEFORM_DIR}/checkpoints/hrnet48_OCR_HMS_IF_checkpoint.pth"
VERSION="interp_12Hz_trainval"
BASE_CFG="${CONFIGS_DIR}/gs_base.yaml"
DATA_CFG="${CONFIGS_DIR}/nusc.yaml"

OUTPUT_PATH="${PROJECT_DIR}/outputs/preprocessing/nuscenes/${SEQ}"
MODEL_PATH="${PROJECT_DIR}/outputs/models/nuscenes/${SEQ}"
EXPORT_PATH="${PROJECT_DIR}/assets/scenes/nuscenes/${SEQ}"

cd "$PROJECT_DIR"
mkdir -p "${PROJECT_DIR}/logs"

# 环境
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

MASTER_PORT=$((29500 + RANDOM % 1000))
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_ENDPOINT="https://hf-mirror.com"
export TORCH_HOME="${PROJECT_DIR}/.cache/torch"
export NUMEXPR_MAX_THREADS=64
export QT_QPA_PLATFORM=offscreen
export EGL_PLATFORM=surfaceless
export CUDA_VISIBLE_DEVICES=0

echo "=============================================="
echo "重新处理 ${SEQ} (跳过 rig BA)"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "COLMAP: $(colmap help 2>&1 | head -1)"
echo "=============================================="

# =========================================================================
# Phase 0: 修复 rig 几何 — 用 prior 位姿替换 rig BA 输出
# =========================================================================
# 保留: images, semantics, masks, depth, database.db, colmap_sparse_tri
# 重做: colmap_sparse_ba → 步骤 6-13
# =========================================================================
echo ""
echo "--- Phase 0: 修复 rig 几何 ---"

if [ ! -d "${OUTPUT_PATH}/colmap_sparse_tri" ]; then
    echo "[错误] colmap_sparse_tri 不存在，需要从头运行完整流水线"
    echo "       请使用 nuscenes_pipeline_multi.sh"
    exit 1
fi

# 1. 用 triangulated 模型 (prior 位姿) 覆盖 rig BA 输出
echo "  覆盖 colmap_sparse_ba (prior 位姿)..."
rm -rf "${OUTPUT_PATH}/colmap_sparse_ba"
cp -r "${OUTPUT_PATH}/colmap_sparse_tri" "${OUTPUT_PATH}/colmap_sparse_ba"

# 2. 恢复 load.py 生成的原始 meta_data.json (COLMAP 前)
if [ -f "${OUTPUT_PATH}/meta_data_init.json" ]; then
    echo "  恢复原始 meta_data.json..."
    cp "${OUTPUT_PATH}/meta_data_init.json" "${OUTPUT_PATH}/meta_data.json"
    rm -f "${OUTPUT_PATH}/meta_data_init.json"
fi

# 3. 清理依赖 COLMAP 位姿的下游产物
echo "  清理下游产物..."
rm -f "${OUTPUT_PATH}/sparse_ba.ply"
rm -f "${OUTPUT_PATH}/points3d.ply"
rm -f "${OUTPUT_PATH}/ground_points3d.ply"
rm -f "${OUTPUT_PATH}/ground_param.pkl"

# 4. 清理训练输出
rm -rf "${MODEL_PATH}"

# 5. 清理导出
rm -rf "${EXPORT_PATH}"

mkdir -p "$MODEL_PATH" "$EXPORT_PATH"

touch "${OUTPUT_PATH}/.rig_ba_skipped"
echo "[完成] rig 几何已修复"

# =========================================================================
# 步骤 6: 转换为 PLY 格式
# =========================================================================
echo ""
echo "--- 步骤 6/13: 转换 COLMAP 模型为 PLY ---"
colmap model_converter \
    --input_path "${OUTPUT_PATH}/colmap_sparse_ba" \
    --output_path "${OUTPUT_PATH}/sparse_ba.ply" \
    --output_type PLY
echo "[完成]"

# =========================================================================
# 步骤 7: 更新相机位姿
# =========================================================================
echo ""
echo "--- 步骤 7/13: 更新相机位姿 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/colmap/update_campose.py" --datapath "$OUTPUT_PATH"
python "${DATA_DIR}/utils/vis_bbox_2d.py" --out "$OUTPUT_PATH" || true
echo "[完成]"

# =========================================================================
# 验证: 位姿质量 + rig 几何
# =========================================================================
echo ""
echo "--- 验证位姿质量和 rig 几何 ---"
cd "$PROJECT_DIR"
"${PROJECT_DIR}/.pixi/envs/default/bin/python3" -c "
import json, numpy as np
with open('${OUTPUT_PATH}/meta_data.json') as f:
    d = json.load(f)

cams = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK']
front = [f for f in d['frames'] if 'CAM_FRONT/' in f['rgb_path'] and 'CAM_FRONT_' not in f['rgb_path']]
poses = np.array([np.array(f['camtoworld'])[:3, 3] for f in front])
diffs = np.linalg.norm(np.diff(poses, axis=0), axis=1)
print(f'帧数: {len(d[\"frames\"])} ({len(front)}/cam)')
print(f'帧间位移: avg={np.mean(diffs):.4f}m, std={np.std(diffs):.4f}m, max={np.max(diffs):.4f}m')

# Rig 几何验证
frame0 = {}
for f in d['frames']:
    for cam in cams:
        if f'/{cam}/' in f['rgb_path'] and '00000' in f['rgb_path']:
            frame0[cam] = np.array(f['camtoworld'])
if 'CAM_FRONT' in frame0:
    front_pose = frame0['CAM_FRONT']
    print('Rig 几何 (FRONT 为参考):')
    ok = True
    expected = {'CAM_FRONT_LEFT': 0.53, 'CAM_FRONT_RIGHT': 0.50, 'CAM_BACK': 1.37}
    for cam in ['CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK']:
        if cam in frame0:
            rel = np.linalg.inv(front_pose) @ frame0[cam]
            d_val = np.linalg.norm(rel[:3, 3])
            exp = expected[cam]
            status = 'OK' if abs(d_val - exp) < 0.15 else 'WARN'
            if status == 'WARN': ok = False
            print(f'  FRONT->{cam}: {d_val:.4f}m (期望~{exp:.2f}m) [{status}]')
    print('[OK] Rig 几何正常' if ok else '[警告] Rig 几何偏差较大!')
"

# =========================================================================
# 步骤 8: 估计深度
# =========================================================================
echo ""
echo "--- 步骤 8/13: 估计深度 ---"
if [ -d "${OUTPUT_PATH}/depth" ]; then
    echo "[跳过] depth 已存在"
else
    cd "$DATA_DIR"
    python "${DATA_DIR}/utils/estimate_depth.py" --out "$OUTPUT_PATH"
    echo "[完成]"
fi

# =========================================================================
# 步骤 9-10: 合并深度点云
# =========================================================================
echo ""
echo "--- 步骤 9/13: 合并非地面深度点云 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/utils/merge_depth_wo_ground.py" --out "$OUTPUT_PATH" --total 200000
echo "[完成]"

echo ""
echo "--- 步骤 10/13: 合并地面深度点云 ---"
cd "$DATA_DIR"
python "${DATA_DIR}/utils/merge_depth_ground.py" --out "$OUTPUT_PATH" --total 200000 --datatype nuscenes
echo "[完成]"

# =========================================================================
# 步骤 11: 训练地面模型
# =========================================================================
echo ""
echo "--- 步骤 11/13: 训练地面模型 ---"
cd "$PROJECT_DIR"
python -u "${PROJECT_DIR}/train_ground.py" \
    --base_cfg "$BASE_CFG" \
    --data_cfg "$DATA_CFG" \
    --source_path "$OUTPUT_PATH" \
    --model_path "$MODEL_PATH"
echo "[完成]"

# =========================================================================
# 步骤 12: 训练场景模型
# =========================================================================
echo ""
echo "--- 步骤 12/13: 训练场景模型 ---"
cd "$PROJECT_DIR"
python -u "${PROJECT_DIR}/train.py" \
    --base_cfg "$BASE_CFG" \
    --data_cfg "$DATA_CFG" \
    --source_path "$OUTPUT_PATH" \
    --model_path "$MODEL_PATH"
echo "[完成]"

# =========================================================================
# 步骤 13: 导出场景
# =========================================================================
echo ""
echo "--- 步骤 13/13: 导出场景 ---"
cd "$PROJECT_DIR"
python "${PROJECT_DIR}/eval_render/export_scene.py" \
    --model_path "$MODEL_PATH" \
    --output_path "$EXPORT_PATH" \
    --iteration 30000
echo "[完成]"

# =========================================================================
# 最终验证: 对比作者版本
# =========================================================================
echo ""
echo "--- 最终验证: 与作者版本对比 ---"
"${PROJECT_DIR}/.pixi/envs/default/bin/python3" -c "
import json, numpy as np, torch

new_path = '${EXPORT_PATH}'
auth_path = '${PROJECT_DIR}/workdir/scene-0167'

# Gaussian 数量
data_new = torch.load(f'{new_path}/scene.pth', map_location='cpu', weights_only=False)
data_auth = torch.load(f'{auth_path}/scene.pth', map_location='cpu', weights_only=False)
n_new = data_new[0][1].shape[0]
n_auth = data_auth[0][1].shape[0]

# Rig 几何
with open(f'{new_path}/meta_data.json') as f: d_new = json.load(f)
with open(f'{auth_path}/meta_data.json') as f: d_auth = json.load(f)
for label, d in [('修复版', d_new), ('作者版', d_auth)]:
    frame0 = {}
    for f in d['frames']:
        for cam in ['CAM_FRONT', 'CAM_FRONT_RIGHT']:
            if f'/{cam}/' in f['rgb_path'] and '00000' in f['rgb_path']:
                frame0[cam] = np.array(f['camtoworld'])
    if 'CAM_FRONT' in frame0 and 'CAM_FRONT_RIGHT' in frame0:
        rel = np.linalg.inv(frame0['CAM_FRONT']) @ frame0['CAM_FRONT_RIGHT']
        dist = np.linalg.norm(rel[:3, 3])
        print(f'{label}: Gaussians={n_new if label==\"修复版\" else n_auth}, FRONT->RIGHT={dist:.4f}m')
print(f'仿真期望值: FRONT->RIGHT ≈ 0.50m')
"

echo ""
echo "=============================================="
echo "scene-0167 重新处理完成!"
echo "导出路径: ${EXPORT_PATH}"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
