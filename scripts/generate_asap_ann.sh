#!/bin/bash
#SBATCH --job-name=asap_ann_gen
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM

# ASAP 12Hz 标注生成脚本
# 用法: sbatch scripts/generate_asap_ann.sh
# 输出: assets/nuscenes/interp_12Hz_trainval/

set -e

# 使用固定的项目根目录（避免SLURM环境下路径解析问题）
PROJECT_DIR="/home/huakanghui/code/HUGSIM"
ASAP_DIR="$PROJECT_DIR/ASAP"
NUSCENES_DIR="$PROJECT_DIR/assets/nuscenes"
OUTPUT_DIR="$NUSCENES_DIR/interp_12Hz_trainval"

echo "=========================================="
echo "ASAP 12Hz 标注生成"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "项目目录: $PROJECT_DIR"
echo "ASAP目录: $ASAP_DIR"
echo "输出目录: $OUTPUT_DIR"
echo "=========================================="

# 初始化 conda（直接使用确定的路径，避免 SLURM 环境问题）
CONDA_SH="/home/huakanghui/miniconda3/etc/profile.d/conda.sh"
if [ -f "$CONDA_SH" ]; then
    source "$CONDA_SH"
else
    echo "错误: 找不到 conda 初始化脚本: $CONDA_SH"
    exit 1
fi

# 激活 ASAP 环境（注意：环境名是大写 ASAP）
echo ""
echo "激活 conda 环境: ASAP"

# 在激活前，先从 PATH 中移除 pixi 相关路径（避免冲突）
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v ".pixi" | tr '\n' ':' | sed 's/:$//')

conda activate ASAP

# 验证环境激活成功
if [ "$CONDA_DEFAULT_ENV" != "ASAP" ]; then
    echo "错误: conda 环境激活失败!"
    echo "当前环境: $CONDA_DEFAULT_ENV"
    exit 1
fi

# 强制确保 conda 环境的 bin 目录在 PATH 最前面
CONDA_ENV_BIN="$CONDA_PREFIX/bin"
export PATH="$CONDA_ENV_BIN:$PATH"
echo "已设置 PATH 优先使用 conda 环境: $CONDA_ENV_BIN"

echo ""
echo "环境信息:"
echo "   Python: $(which python)"
echo "   Python版本: $(python --version 2>&1)"
echo "   Conda环境: $CONDA_DEFAULT_ENV"
echo ""

# 切换到 ASAP 目录
cd "$ASAP_DIR"
echo "当前工作目录: $(pwd)"
echo ""

# 检查 nuscenes 数据目录
echo "数据目录检查:"
if [ -L "$ASAP_DIR/data/nuscenes" ]; then
    LINK_TARGET=$(readlink -f "$ASAP_DIR/data/nuscenes")
    echo "   软链接: $ASAP_DIR/data/nuscenes -> $LINK_TARGET"
elif [ -d "$ASAP_DIR/data/nuscenes" ]; then
    echo "   目录: $ASAP_DIR/data/nuscenes"
else
    echo "错误: nuscenes 数据目录不存在!"
    echo "请先建立软链接: ln -s $NUSCENES_DIR $ASAP_DIR/data/nuscenes"
    exit 1
fi

# 检查必需的数据文件
echo ""
echo "必需文件检查:"
for dir in "v1.0-trainval" "samples" "sweeps"; do
    if [ -d "$ASAP_DIR/data/nuscenes/$dir" ]; then
        echo "   $dir: OK"
    else
        echo "   $dir: 缺失!"
        exit 1
    fi
done
echo ""

# 验证关键依赖
echo "依赖检查:"
python -c "import nuscenes; print('   nuscenes-devkit: OK')" || { echo "错误: nuscenes-devkit 未安装"; exit 1; }
python -c "import torch; print('   torch:', torch.__version__)" || { echo "错误: torch 未安装"; exit 1; }
python -c "import mmcv; print('   mmcv:', mmcv.__version__)" || { echo "错误: mmcv 未安装"; exit 1; }
python -c "import numpy; print('   numpy:', numpy.__version__)" || { echo "错误: numpy 未安装"; exit 1; }
python -c "from pyquaternion import Quaternion; print('   pyquaternion: OK')" || { echo "错误: pyquaternion 未安装"; exit 1; }
echo ""

# ==================== 生成 12Hz 标注 ====================
echo "=========================================="
echo "开始生成 12Hz 标注 (interp 策略)"
echo "=========================================="

# 设置 PYTHONPATH
export PYTHONPATH="$ASAP_DIR:$PYTHONPATH"

# 创建输出目录（如果需要）
mkdir -p "$ASAP_DIR/out"

# 运行标注生成
# ann_generator.sh 会将输出写入 data/nuscenes/interp_12Hz_trainval/
# 由于软链接，实际输出到 assets/nuscenes/interp_12Hz_trainval/
bash scripts/ann_generator.sh 12 --ann_strategy 'interp'

echo ""
echo "=========================================="
echo "标注生成完成!"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""
echo "输出文件位置: $OUTPUT_DIR"
if [ -d "$OUTPUT_DIR" ]; then
    echo "输出内容:"
    ls -la "$OUTPUT_DIR"
fi
echo "=========================================="
