#!/bin/bash
# =============================================================================
# 清理错误处理的场景，为使用正确 rig BA 重新处理做准备
# =============================================================================
#
# 保留（耗时产物）:
#   - images/        原始图片
#   - semantics/     InverseForm 语义分割 (~3.6G/场景)
#   - depth/         UniDepth 深度估计 (~1.5G/场景)
#   - masks/         动态物体蒙版
#   - meta_data.json 恢复为 load.py 生成的原始版本
#   - front_info.json, cam_rigid_config.json, ground_lidar.ply
#   - view.mp4, vis_bbox/
#
# 删除（位姿相关产物）:
#   - colmap_sparse_ba/, colmap_sparse_tri/, database.db, prior/
#   - sparse_ba.ply, points3d.ply, ground_points3d.ply, ground_param.pkl
#   - meta_data_init.json, .rig_ba_skipped
#   - outputs/models/nuscenes/<scene>/     全部训练产物
#   - assets/scenes/nuscenes/<scene>/      全部导出产物
#
# =============================================================================

set -e

PROJECT_DIR="/home/huakanghui/code/HUGSIM"
PREPROCESS_DIR="${PROJECT_DIR}/outputs/preprocessing/nuscenes"
MODELS_DIR="${PROJECT_DIR}/outputs/models/nuscenes"
ASSETS_DIR="${PROJECT_DIR}/assets/scenes/nuscenes"

DRY_RUN=false
if [ "$1" = "--dry-run" ]; then
    DRY_RUN=true
    echo "[DRY RUN] 仅显示将要执行的操作，不实际删除"
    echo ""
fi

TOTAL_SCENES=0
CLEANED_PREPROCESS=0
CLEANED_MODELS=0
CLEANED_ASSETS=0
RESTORED_META=0

echo "=============================================="
echo "清理错误处理的场景（保留耗时产物）"
echo "=============================================="
echo ""

# -------------------------------------------------------------------------
# 1. 清理 preprocessing 中间产物
# -------------------------------------------------------------------------
echo "--- 第一步: 清理 preprocessing 中的位姿相关产物 ---"
if [ -d "$PREPROCESS_DIR" ]; then
    for scene_dir in "${PREPROCESS_DIR}"/scene-*/; do
        [ -d "$scene_dir" ] || continue
        scene=$(basename "$scene_dir")
        ((TOTAL_SCENES++)) || true

        # 检查是否有 COLMAP 产物需要清理
        if [ ! -d "${scene_dir}/colmap_sparse_ba" ] && [ ! -f "${scene_dir}/sparse_ba.ply" ]; then
            continue
        fi

        echo "  清理: $scene"

        # 恢复原始 meta_data.json
        if [ -f "${scene_dir}/meta_data_init.json" ]; then
            if [ "$DRY_RUN" = false ]; then
                cp "${scene_dir}/meta_data_init.json" "${scene_dir}/meta_data.json"
            fi
            echo "    恢复 meta_data.json (从 meta_data_init.json)"
            ((RESTORED_META++)) || true
        fi

        # 删除 COLMAP 产物
        items_to_delete=(
            "${scene_dir}/colmap_sparse_ba"
            "${scene_dir}/colmap_sparse_tri"
            "${scene_dir}/database.db"
            "${scene_dir}/database.db-shm"
            "${scene_dir}/database.db-wal"
            "${scene_dir}/prior"
            "${scene_dir}/sparse_ba.ply"
            "${scene_dir}/meta_data_init.json"
            "${scene_dir}/points3d.ply"
            "${scene_dir}/ground_points3d.ply"
            "${scene_dir}/ground_param.pkl"
            "${scene_dir}/.rig_ba_skipped"
        )

        for item in "${items_to_delete[@]}"; do
            if [ -e "$item" ]; then
                if [ "$DRY_RUN" = false ]; then
                    rm -rf "$item"
                fi
                echo "    删除: $(basename "$item")"
            fi
        done

        ((CLEANED_PREPROCESS++)) || true
    done
fi

echo ""
echo "--- 第二步: 删除全部训练产物 ---"
if [ -d "$MODELS_DIR" ]; then
    for scene_dir in "${MODELS_DIR}"/scene-*/; do
        [ -d "$scene_dir" ] || continue
        scene=$(basename "$scene_dir")
        echo "  删除模型: $scene"
        if [ "$DRY_RUN" = false ]; then
            rm -rf "$scene_dir"
        fi
        ((CLEANED_MODELS++)) || true
    done
fi

echo ""
echo "--- 第三步: 删除全部导出场景 ---"
if [ -d "$ASSETS_DIR" ]; then
    for scene_dir in "${ASSETS_DIR}"/scene-*/; do
        [ -d "$scene_dir" ] || continue
        scene=$(basename "$scene_dir")
        echo "  删除导出: $scene"
        if [ "$DRY_RUN" = false ]; then
            rm -rf "$scene_dir"
        fi
        ((CLEANED_ASSETS++)) || true
    done
fi

echo ""
echo "=============================================="
echo "清理完成"
echo "=============================================="
echo "  preprocessing 场景总数: $TOTAL_SCENES"
echo "  清理 COLMAP/位姿产物: $CLEANED_PREPROCESS 个场景"
echo "  恢复 meta_data.json:  $RESTORED_META 个场景"
echo "  删除训练模型:         $CLEANED_MODELS 个场景"
echo "  删除导出场景:         $CLEANED_ASSETS 个场景"
if [ "$DRY_RUN" = true ]; then
    echo ""
    echo "[DRY RUN] 以上操作未实际执行"
    echo "确认无误后，不带 --dry-run 重新运行即可"
fi
echo "=============================================="
