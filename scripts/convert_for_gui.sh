#!/bin/bash
#SBATCH --job-name=hugsim_convert
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM

# HUGSIM 转换脚本 - 将所有车辆和场景转换为GUI格式
# 用法: sbatch scripts/convert_for_gui.sh

set -e

# 使用固定的项目根目录（避免SLURM环境下路径解析问题）
PROJECT_DIR="/home/huakanghui/code/HUGSIM"
cd "$PROJECT_DIR"

echo "=========================================="
echo "HUGSIM GUI 资源转换"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "项目目录: $PROJECT_DIR"
echo "当前工作目录: $(pwd)"
echo "=========================================="

# 设置 CUDA 环境
export PATH="/usr/local/cuda-11.8/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda-11.8"

# 设置 Python 环境 - 将 pixi Python 放在 PATH 最前面
export PATH="$PROJECT_DIR/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

echo ""
echo "环境信息:"
echo "   Python: $(which python)"
echo "   Python版本: $(python --version 2>&1)"
echo "   CUDA: $CUDA_HOME"
echo ""

# 资源路径
VEHICLE_PATH="$PROJECT_DIR/assets/3DRealCar"
SCENES_BASE="$PROJECT_DIR/assets/scenes"

# # ==================== 转换车辆 ====================
# echo ""
# echo "[1/2] 转换车辆模型..."
# echo "车辆路径: $VEHICLE_PATH"

# if [ -d "$VEHICLE_PATH" ]; then
#     python eval_render/convert_vehicles.py --vehicle_path "$VEHICLE_PATH"
#     echo "车辆转换完成！输出目录: $VEHICLE_PATH/converted"
# else
#     echo "警告: 车辆目录不存在: $VEHICLE_PATH"
# fi

# ==================== 转换场景 ====================
echo ""
echo "[2/2] 转换场景..."

# 统计
total_scenes=0
converted_scenes=0
failed_scenes=0

# 目录结构: assets/scenes/{dataset}/{scene_name}/
# 遍历四个数据集
for dataset in nuscenes waymo kitti360 pandaset; do
    dataset_path="$SCENES_BASE/$dataset"
    
    if [ ! -d "$dataset_path" ]; then
        echo "跳过不存在的数据集: $dataset"
        continue
    fi
    
    echo ""
    echo "处理数据集: $dataset"
    echo "----------------------------------------"
    
    # 遍历该数据集下的所有场景目录
    for scene_dir in "$dataset_path"/*/; do
        [ -d "$scene_dir" ] || continue
        
        scene_name=$(basename "$scene_dir")
        
        # 检查是否有 scene.pth 文件
        if [ ! -f "$scene_dir/scene.pth" ]; then
            echo "  跳过 $scene_name (无 scene.pth)"
            continue
        fi
        
        total_scenes=$((total_scenes + 1))
        
        # 检查是否已转换
        if [ -f "$scene_dir/vis/scene.splat" ]; then
            echo "  跳过 $scene_name (已转换)"
            converted_scenes=$((converted_scenes + 1))
            continue
        fi
        
        echo "  转换 $scene_name ..."
        if python eval_render/convert_scene.py --model_path "$scene_dir"; then
            converted_scenes=$((converted_scenes + 1))
            echo "    完成!"
        else
            failed_scenes=$((failed_scenes + 1))
            echo "    失败!"
        fi
    done
done

# ==================== 汇总 ====================
echo ""
echo "=========================================="
echo "转换完成!"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "----------------------------------------"
echo "场景统计:"
echo "  总计: $total_scenes"
echo "  成功: $converted_scenes"
echo "  失败: $failed_scenes"
echo ""
echo "车辆输出: $VEHICLE_PATH/converted/"
echo "场景输出: 各场景目录下的 vis/ 文件夹"
echo "=========================================="
