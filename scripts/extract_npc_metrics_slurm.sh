#!/bin/bash
#SBATCH --job-name=npc_metrics
#SBATCH --output=logs/npc_metrics_%j.out
#SBATCH --error=logs/npc_metrics_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM

# =============================================================================
# NPC 指标提取 - SLURM 提交脚本
# =============================================================================
#
# 用法:
#   sbatch scripts/extract_npc_metrics_slurm.sh
#
# 功能:
#   遍历 outputs/simulation 下所有闭环仿真目录(含 iteropt_baseline 等深层目录)，
#   提取 NPC 指标并写入每个 eval.json 的 npc_metrics 字段。
#
# =============================================================================

set -e

PROJECT_DIR="/home/huakanghui/code/HUGSIM"
cd "$PROJECT_DIR"

mkdir -p logs

export PATH="$PROJECT_DIR/.pixi/envs/default/bin:$PATH"
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export NUMEXPR_MAX_THREADS=128

echo "=============================================="
echo "NPC 指标提取 - SLURM 任务"
echo "=============================================="
echo "作业 ID:  $SLURM_JOB_ID"
echo "节点:     $SLURM_NODELIST"
echo "CPU:      $SLURM_CPUS_PER_TASK"
echo "内存:     $SLURM_MEM_PER_NODE"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Python:   $(which python)"
echo "=============================================="

python -u scripts/extract_npc_metrics.py \
    --base outputs/simulation \
    --force

echo ""
echo "=============================================="
echo "NPC 指标提取完成!"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
