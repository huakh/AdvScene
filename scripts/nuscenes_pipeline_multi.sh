#!/bin/bash
#SBATCH --job-name=nusc_multi
#SBATCH --output=/home/huakanghui/code/HUGSIM/logs/nusc_multi_%A_%a.out
#SBATCH --error=/home/huakanghui/code/HUGSIM/logs/nusc_multi_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6-00:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM
#SBATCH --array=0-3

# =============================================================================
# nuScenes 完整流水线 - 每个作业处理多个场景
# =============================================================================
#
# 集群限制: 最多8个作业, 最长6天
# 方案: 4个作业, 每个作业处理25个场景 (共100个场景)
#
# 注意: 使用 nuscenes_remaining_scenes.txt (100个剩余待处理场景)
#
# 作业分配:
#   作业0: 场景 0-24   (25个)
#   作业1: 场景 25-49  (25个)
#   作业2: 场景 50-74  (25个)
#   作业3: 场景 75-99  (25个)
#
# =============================================================================
# 版本兼容性说明:
# -----------------------------------------------------------------------------
# - COLMAP: 3.9.1 (自编译带 CUDA 版本，位于 hugsim_deps/colmap_install/)
#   避免 3.10+ 的 rig/frame 模型兼容问题
# - COLMAP 模式: GPU 模式 (使用 SiftExtraction.use_gpu 1 和 SiftMatching.use_gpu 1)
#   注意: 3.13+ 使用不同参数名 (FeatureExtraction.use_gpu 和 FeatureMatching.use_gpu)
# - Rig BA: 使用 rig_bundle_adjuster (锁定 6 相机相对位姿，仅优化绝对轨迹)
#   参数: estimate_rig_relative_poses=0, refine_relative_poses=0
# - 相机 ID: 按 AVAILABLE_CAMERAS 顺序分配 (1=FRONT, 2=FRONT_LEFT, ..., 6=BACK_RIGHT)
# - Qt 平台: 设置 QT_QPA_PLATFORM=offscreen 解决无头服务器显示问题
# - 依赖库: COLMAP 链接 pixi 环境的 libceres, libglog 等，需设置 LD_LIBRARY_PATH
# - xFormers: 0.0.29 (源码编译，位于 hugsim_deps/xformers/)
#   从源码编译以确保 CUDA 11.8 + PyTorch 2.4.1 兼容，支持 memory_efficient_attention
# =============================================================================

set -e

# 每个作业处理的场景数
SCENES_PER_JOB=25

# 计算本作业的场景范围
START_IDX=$((SLURM_ARRAY_TASK_ID * SCENES_PER_JOB))
END_IDX=$((START_IDX + SCENES_PER_JOB - 1))

# 项目根目录 (绝对路径)
PROJECT_DIR="/home/huakanghui/code/HUGSIM"

# 所有关键路径 (绝对路径)
DATA_DIR="${PROJECT_DIR}/data"
CONFIGS_DIR="${PROJECT_DIR}/configs"
SCRIPTS_DIR="${PROJECT_DIR}/scripts"
NUSCENES_PATH="${PROJECT_DIR}/assets/nuscenes"
INVERSEFORM_DIR="${DATA_DIR}/InverseForm"
INVERSEFORM_CKPT="${INVERSEFORM_DIR}/checkpoints/hrnet48_OCR_HMS_IF_checkpoint.pth"

# 切换到项目目录
cd "$PROJECT_DIR"


# 设置环境 (绝对路径)
export PATH="/usr/local/cuda-11.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda-11.8"

# 先添加 pixi 环境的 Python 和其他工具
export PATH="${PROJECT_DIR}/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="${PROJECT_DIR}:${DATA_DIR}:$PYTHONPATH"

# 确保 COLMAP 能找到 pixi 环境的库 (libceres, libglog, libsqlite3 等)
export LD_LIBRARY_PATH="${PROJECT_DIR}/.pixi/envs/default/lib:$LD_LIBRARY_PATH"

# 使用带 CUDA 的自编译 COLMAP (必须在 pixi 之后添加，这样优先级最高)
COLMAP_INSTALL="${PROJECT_DIR}/hugsim_deps/colmap_install"
if [ -f "$COLMAP_INSTALL/bin/colmap" ]; then
    export PATH="$COLMAP_INSTALL/bin:$PATH"
    echo "[环境] 使用自编译 COLMAP: $COLMAP_INSTALL/bin/colmap"
else
    echo "[警告] 自编译 COLMAP 不存在，将使用 pixi 版本（可能没有 CUDA 支持）"
fi

# =============================================================================
# 并行安全设置 - 防止多个作业之间的资源冲突
# =============================================================================

# 1. 为每个作业分配唯一的端口，避免 torchrun 端口冲突
#    使用 JOB_ID 的更多位数确保不同作业组不会冲突
#    端口范围: 29500-39499 (基于作业ID和任务ID计算)
#    公式: 29500 + (JOB_ID % 1000) + TASK_ID * 10
MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000) + SLURM_ARRAY_TASK_ID * 10))

# 2. 设置独立的 HuggingFace 缓存目录，避免模型下载/加载冲突
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

# 3. 设置 HuggingFace 镜像站点 (内网环境无法直接访问 huggingface.co)
#    如果可以直接访问，注释掉下面这行
export HF_ENDPOINT="https://hf-mirror.com"

# 4. 设置独立的 PyTorch 缓存目录
export TORCH_HOME="${PROJECT_DIR}/.cache/torch"

# 5. 设置 NUMEXPR 线程数，避免警告
export NUMEXPR_MAX_THREADS=64

# 6. 设置作业专属的临时目录，避免临时文件冲突
JOB_TMPDIR="${PROJECT_DIR}/.cache/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$JOB_TMPDIR"
export TMPDIR="$JOB_TMPDIR"
export TEMP="$JOB_TMPDIR"
export TMP="$JOB_TMPDIR"

# 7. 禁用 NCCL 文件锁，避免分布式训练锁冲突
export NCCL_SHM_DISABLE=1

# 8. Qt/OpenGL 兼容性设置 - 解决 COLMAP 在无头服务器上的显示问题
#    COLMAP 3.9.1 需要 Qt 平台插件，在无 X11 显示的环境下需要使用离屏渲染
export QT_QPA_PLATFORM=offscreen
export XDG_RUNTIME_DIR="${JOB_TMPDIR}/runtime"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"  # 必须是 0700 权限，否则 Qt 会报错

# 9. EGL 渲染设置 - 某些 GPU 节点可能需要这个来正确初始化 OpenGL
#    如果 COLMAP 仍然报 OpenGL 错误，可以尝试设置 __EGL_VENDOR_LIBRARY_FILENAMES
export EGL_PLATFORM=surfaceless

# 创建缓存目录
mkdir -p "$HF_HOME" "$TORCH_HOME"

# 场景列表文件 (绝对路径) - 100个剩余待处理场景
SCENE_LIST_FILE="${PROJECT_DIR}/scripts/nuscenes_remaining_scenes.txt"
TOTAL_SCENES=$(wc -l < "$SCENE_LIST_FILE")

if [ ! -f "$SCENE_LIST_FILE" ]; then
    echo "错误: 场景列表文件不存在: $SCENE_LIST_FILE"
    exit 1
fi

# 数据版本
VERSION="interp_12Hz_trainval"

# 配置文件 (绝对路径)
BASE_CFG="${CONFIGS_DIR}/gs_base.yaml"
DATA_CFG="${CONFIGS_DIR}/nusc.yaml"

# =============================================================================
# 环境验证
# =============================================================================
COLMAP_VERSION=$(colmap help 2>&1 | head -1 | grep -oP '\d+\.\d+\.\d+' || echo "unknown")
echo "=============================================="
echo "nuScenes 完整流水线 - 多场景处理"
echo "=============================================="
echo "作业 ID: $SLURM_JOB_ID"
echo "数组任务 ID: $SLURM_ARRAY_TASK_ID"
echo "场景范围: $START_IDX - $END_IDX"
echo "总场景数: $TOTAL_SCENES"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------------"
echo "环境信息:"
echo "  COLMAP 版本: $COLMAP_VERSION"
echo "  Qt 平台: $QT_QPA_PLATFORM"
echo "  Master 端口: $MASTER_PORT"
echo "=============================================="

# 验证 COLMAP 版本 (应为 3.9.x)
if [[ ! "$COLMAP_VERSION" =~ ^3\.9\. ]]; then
    echo "[警告] COLMAP 版本不是 3.9.x ($COLMAP_VERSION)，可能存在兼容性问题"
    echo "       请在 pixi.toml 中设置 colmap = \"==3.9.1\""
fi

# 统计
COMPLETED=0
SKIPPED=0
FAILED=0
FIXED=0

# 循环处理本作业负责的场景
for SCENE_IDX in $(seq $START_IDX $END_IDX); do
    # 检查是否超出场景列表
    if [ $SCENE_IDX -ge $TOTAL_SCENES ]; then
        echo "[完成] 索引 $SCENE_IDX 超出场景列表范围，停止处理"
        break
    fi
    
    # 获取场景名 (索引+1 因为 sed 从 1 开始)
    SEQ=$(sed -n "$((SCENE_IDX + 1))p" "$SCENE_LIST_FILE")
    
    if [ -z "$SEQ" ]; then
        echo "[警告] 索引 $SCENE_IDX: 无法获取场景名，跳过"
        ((FAILED++)) || true
        continue
    fi
    
    # 输出路径 (绝对路径)
    OUTPUT_PATH="${PROJECT_DIR}/outputs/preprocessing/nuscenes/${SEQ}"
    MODEL_PATH="${PROJECT_DIR}/outputs/models/nuscenes/${SEQ}"
    EXPORT_PATH="${PROJECT_DIR}/assets/scenes/nuscenes/${SEQ}"
    
    echo ""
    echo "############################################################"
    echo "#  场景 $((SCENE_IDX - START_IDX + 1))/$((END_IDX - START_IDX + 1)): $SEQ"
    echo "#  全局索引: $SCENE_IDX / $TOTAL_SCENES"
    echo "#  时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"
    
    # =========================================================================
    # Phase 0: 恢复之前被错误跳过 rig BA 的场景
    # =========================================================================
    # 之前的流水线错误地跳过了 rig_bundle_adjuster，导致位姿未优化。
    # 如果检测到 .rig_ba_skipped 标记，需要清理 COLMAP 及所有下游产物，
    # 强制从 COLMAP 开始重新处理（这次会正确运行 rig BA）。
    # -------------------------------------------------------------------------
    if [ -f "${OUTPUT_PATH}/.rig_ba_skipped" ]; then
        echo "[修复] 检测到 $SEQ 之前跳过了 rig BA，清理全部下游产物"
        
        # 删除 COLMAP 输出（保留 images/masks/semantics/depth）
        rm -rf "${OUTPUT_PATH}/colmap_sparse_ba"
        rm -rf "${OUTPUT_PATH}/colmap_sparse_tri"
        rm -f "${OUTPUT_PATH}/database.db"*
        rm -rf "${OUTPUT_PATH}/prior"
        rm -f "${OUTPUT_PATH}/sparse_ba.ply"
        
        # 恢复原始 meta_data.json（如果 meta_data_init.json 存在）
        if [ -f "${OUTPUT_PATH}/meta_data_init.json" ]; then
            cp "${OUTPUT_PATH}/meta_data_init.json" "${OUTPUT_PATH}/meta_data.json"
            rm -f "${OUTPUT_PATH}/meta_data_init.json"
        fi
        
        # 清理依赖位姿的下游产物
        rm -f "${OUTPUT_PATH}/points3d.ply"
        rm -f "${OUTPUT_PATH}/ground_points3d.ply"
        rm -f "${OUTPUT_PATH}/ground_param.pkl"
        
        # 清理训练和导出
        if [ -d "${MODEL_PATH}" ]; then
            rm -rf "${MODEL_PATH}/ckpts"
            rm -rf "${MODEL_PATH}/save_train"
            rm -rf "${MODEL_PATH}/ground"
            rm -f "${MODEL_PATH}/results.json"
            rm -f "${MODEL_PATH}/cfg.yaml"
        fi
        rm -f "${EXPORT_PATH}/scene.pth"
        rm -f "${EXPORT_PATH}/cfg.yaml"
        rm -f "${EXPORT_PATH}/meta_data.json"
        rm -f "${EXPORT_PATH}/ground_param.pkl"
        
        rm -f "${OUTPUT_PATH}/.rig_ba_skipped"
        ((FIXED++)) || true
        echo "[修复] $SEQ 清理完成，将从 COLMAP 开始重新处理（含 rig BA）"
    fi
    
    # 检查是否已完成最终导出
    if [ -f "${EXPORT_PATH}/scene.pth" ]; then
        echo "[跳过] 场景 $SEQ 已完成全部流程"
        ((SKIPPED++)) || true
        continue
    fi
    
    # 创建输出目录
    mkdir -p "$OUTPUT_PATH"
    mkdir -p "$MODEL_PATH"
    mkdir -p "$EXPORT_PATH"
    
    # =========================================================================
    # 第一部分: 数据预处理 (步骤 1-10)
    # =========================================================================
    echo ""
    echo "===== 第一部分: 数据预处理 ====="
    
    # 步骤 1: 加载数据
    echo ""
    echo "--- 步骤 1/13: 加载数据并提取图像 ---"
    if [ -f "${OUTPUT_PATH}/meta_data.json" ]; then
        echo "[跳过] meta_data.json 已存在"
    else
        cd "$DATA_DIR"
        # 截取前 180 帧 (~15s)，与作者开源场景保持一致
        # 更多帧会稀释训练信号且使 COLMAP BA 更不稳定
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
    # 检查 semantics 目录是否存在且有6个相机子目录
    # 使用 find 代替 ls 避免 "integer expression expected" 错误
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
    # 检查 masks 目录是否存在且有内容
    if [ -d "${OUTPUT_PATH}/masks" ] && [ "$(ls -A "${OUTPUT_PATH}/masks/CAM_FRONT" 2>/dev/null)" ]; then
        echo "[跳过] masks 目录已存在且有内容"
    else
        cd "$DATA_DIR"
        python "${DATA_DIR}/utils/create_dynamic_mask.py" \
            --data_path "$OUTPUT_PATH" \
            --data_type nuscenes
        echo "[完成]"
    fi
    
    # 步骤 5: COLMAP 稀疏重建
    echo ""
    echo "--- 步骤 5/13: COLMAP 稀疏重建 ---"
    # 验证方式: 用 MD5 哈希比较 images.bin 内容是否不同
    # (images.bin 是固定大小格式，rig BA 改变 pose 值但不改变文件大小，所以不能比大小)
    COLMAP_VALID=false
    if [ -d "${OUTPUT_PATH}/colmap_sparse_ba" ] && [ "$(ls -A "${OUTPUT_PATH}/colmap_sparse_ba" 2>/dev/null)" ]; then
        if [ -f "${OUTPUT_PATH}/colmap_sparse_ba/images.bin" ] && [ -f "${OUTPUT_PATH}/colmap_sparse_tri/images.bin" ]; then
            BA_MD5=$(md5sum "${OUTPUT_PATH}/colmap_sparse_ba/images.bin" | cut -d' ' -f1)
            TRI_MD5=$(md5sum "${OUTPUT_PATH}/colmap_sparse_tri/images.bin" | cut -d' ' -f1)
            if [ "$BA_MD5" != "$TRI_MD5" ]; then
                COLMAP_VALID=true
                echo "[跳过] colmap_sparse_ba 已存在且 rig BA 已成功 (MD5 不同)"
            else
                echo "[警告] colmap_sparse_ba 存在但内容与 tri 相同 (rig BA 可能失败)"
                echo "       将重新运行 COLMAP..."
            fi
        else
            echo "[警告] colmap_sparse_ba 或 colmap_sparse_tri 缺少 images.bin，将重新运行"
        fi
    fi
    
    if [ "$COLMAP_VALID" = false ]; then
        cd "$DATA_DIR"
        # 恢复 meta_data.json 到 load.py 生成的原始版本（必须在删除 init 之前）
        if [ -f "${OUTPUT_PATH}/meta_data_init.json" ]; then
            cp "${OUTPUT_PATH}/meta_data_init.json" "${OUTPUT_PATH}/meta_data.json"
            echo "  恢复 meta_data.json 到原始版本"
        fi
        # 清理 COLMAP 产物和所有依赖位姿的下游产物
        rm -rf "${OUTPUT_PATH}/colmap_sparse"* 2>/dev/null || true
        rm -f "${OUTPUT_PATH}/database.db"* 2>/dev/null || true
        rm -rf "${OUTPUT_PATH}/prior" 2>/dev/null || true
        rm -f "${OUTPUT_PATH}/sparse_ba.ply" 2>/dev/null || true
        rm -f "${OUTPUT_PATH}/meta_data_init.json" 2>/dev/null || true
        rm -f "${OUTPUT_PATH}/points3d.ply" 2>/dev/null || true
        rm -f "${OUTPUT_PATH}/ground_points3d.ply" 2>/dev/null || true
        rm -f "${OUTPUT_PATH}/ground_param.pkl" 2>/dev/null || true
        # 位姿变化后，模型和导出也需要重新生成
        if [ -d "${MODEL_PATH}" ]; then
            rm -rf "${MODEL_PATH}/ckpts" "${MODEL_PATH}/save_train" "${MODEL_PATH}/save_test" \
                   "${MODEL_PATH}/ground" "${MODEL_PATH}/results.json" "${MODEL_PATH}/cfg.yaml" \
                   "${MODEL_PATH}/point_cloud_vis" "${MODEL_PATH}/unicycle" \
                   "${MODEL_PATH}/input.ply" "${MODEL_PATH}/meta_data.json" \
                   "${MODEL_PATH}/ground_param.pkl" 2>/dev/null || true
            echo "  清理模型训练产物"
        fi
        if [ -d "${EXPORT_PATH}" ]; then
            rm -rf "${EXPORT_PATH}" 2>/dev/null || true
            mkdir -p "$EXPORT_PATH"
            echo "  清理导出产物"
        fi
        
        echo "  COLMAP 版本: $COLMAP_VERSION"
        echo "  Qt 平台: $QT_QPA_PLATFORM"
        
        # 运行 COLMAP 预处理
        # 注意: prepare_colmap.py 使用 idx%6+1 分配相机 ID (与上游一致)
        # 注意: colmap.py 使用 SiftExtraction.use_gpu 和 SiftMatching.use_gpu (3.9.1 兼容)
        python "${DATA_DIR}/nusc/prepare_colmap.py" -i "$OUTPUT_PATH" 2>&1
        
        # 验证 rig BA 是否成功：比较 colmap_sparse_ba 和 colmap_sparse_tri 的 images.bin
        if [ ! -d "${OUTPUT_PATH}/colmap_sparse_ba" ] || [ -z "$(ls -A "${OUTPUT_PATH}/colmap_sparse_ba" 2>/dev/null)" ]; then
            echo "[错误] COLMAP 稀疏重建失败，colmap_sparse_ba 目录为空或不存在"
            ((FAILED++)) || true
            continue
        fi
        
        # 检查 rig BA 是否真正成功优化了位姿 (用 MD5 哈希比较内容)
        if [ -f "${OUTPUT_PATH}/colmap_sparse_ba/images.bin" ] && [ -f "${OUTPUT_PATH}/colmap_sparse_tri/images.bin" ]; then
            BA_MD5=$(md5sum "${OUTPUT_PATH}/colmap_sparse_ba/images.bin" | cut -d' ' -f1)
            TRI_MD5=$(md5sum "${OUTPUT_PATH}/colmap_sparse_tri/images.bin" | cut -d' ' -f1)
            if [ "$BA_MD5" = "$TRI_MD5" ]; then
                echo "[警告] rig_bundle_adjuster 可能失败 (ba/tri images.bin 内容相同)"
            else
                echo "[成功] rig BA 已优化位姿 (images.bin 内容不同)"
            fi
        fi
        echo "[完成]"
    fi
    
    # 步骤 6: 转换为 PLY 格式
    echo ""
    echo "--- 步骤 6/13: 转换 COLMAP 模型为 PLY ---"
    if [ -f "${OUTPUT_PATH}/sparse_ba.ply" ]; then
        echo "[跳过] sparse_ba.ply 已存在"
    else
        # 使用 colmap_sparse_tri（与原始 HUGSIM run.sh 一致）
        # 位姿优化结果通过 update_campose.py 从 colmap_sparse_ba 读取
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
    
    # =========================================================================
    # 第二部分: 模型训练 (步骤 11-13)
    # =========================================================================
    echo ""
    echo "===== 第二部分: 模型训练 ====="
    
    # 验证预处理完成
    if [ ! -f "${OUTPUT_PATH}/ground_points3d.ply" ] || [ ! -f "${OUTPUT_PATH}/points3d.ply" ]; then
        echo "[错误] 预处理未完成，跳过训练!"
        ((FAILED++)) || true
        continue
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
    
    echo ""
    echo "[场景 $SEQ 处理完成!]"
    ((COMPLETED++)) || true
    
done

# =============================================================================
# 清理临时文件
# =============================================================================
if [ -d "$JOB_TMPDIR" ]; then
    rm -rf "$JOB_TMPDIR"
    echo "[清理] 已删除临时目录: $JOB_TMPDIR"
fi

# =============================================================================
# 汇总
# =============================================================================
echo ""
echo "=============================================="
echo "作业 $SLURM_ARRAY_TASK_ID 处理完成!"
echo "=============================================="
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Master 端口: $MASTER_PORT"
echo ""
echo "统计:"
echo "  处理范围: 场景 $START_IDX - $END_IDX"
echo "  修复: $FIXED 个 (rig 几何)"
echo "  完成: $COMPLETED 个"
echo "  跳过: $SKIPPED 个 (已存在)"
echo "  失败: $FAILED 个"
echo "=============================================="
