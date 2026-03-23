#!/bin/bash
# =============================================================================
# 预下载所有需要的模型 - 在提交作业前运行此脚本
# =============================================================================
# 
# 此脚本会下载:
# 1. UniDepth V2 模型 (从 HuggingFace 镜像)
# 2. DINOv2 backbone 预训练权重 (从 Facebook CDN)
#
# 运行方式:
#   bash scripts/predownload_models.sh
#
# =============================================================================

set -e

PROJECT_DIR="/home/huakanghui/code/HUGSIM"
cd "$PROJECT_DIR"

# 设置环境
source "${PROJECT_DIR}/scripts/activate_hugsim.sh" 2>/dev/null || {
    export PATH="/usr/local/cuda-11.8/bin:$PATH"
    export PATH="${PROJECT_DIR}/.pixi/envs/default/bin:$PATH"
    export PYTHONPATH="${PROJECT_DIR}:${PROJECT_DIR}/data:$PYTHONPATH"
}

# 设置缓存目录
export HF_HOME="${PROJECT_DIR}/.cache/huggingface"
export TORCH_HOME="${PROJECT_DIR}/.cache/torch"
export HF_ENDPOINT="https://hf-mirror.com"

mkdir -p "$HF_HOME" "$TORCH_HOME"

echo "=============================================="
echo "预下载所有模型"
echo "=============================================="
echo "HuggingFace 缓存: $HF_HOME"
echo "PyTorch 缓存: $TORCH_HOME"
echo "HuggingFace 镜像: $HF_ENDPOINT"
echo "=============================================="

# =============================================================================
# 1. 下载 UniDepth V2 模型
# =============================================================================
echo ""
echo ">>> [1/2] 下载 UniDepth V2 模型 (lpiccinelli/unidepth-v2-vitl14)..."
echo "    使用 HuggingFace 镜像: $HF_ENDPOINT"

python3 -c "
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = '${HF_HOME}'

print('正在下载 UniDepth V2 模型...')
from unidepth.models import UniDepthV2
model = UniDepthV2.from_pretrained('lpiccinelli/unidepth-v2-vitl14')
print('✓ UniDepth V2 模型下载完成!')
del model
import torch
torch.cuda.empty_cache() if torch.cuda.is_available() else None
"

if [ $? -eq 0 ]; then
    echo "✓ UniDepth V2 下载成功"
else
    echo "✗ UniDepth V2 下载失败"
    exit 1
fi

# =============================================================================
# 2. 验证 DINOv2 backbone (如果需要从 CDN 下载)
# =============================================================================
echo ""
echo ">>> [2/2] 检查 DINOv2 backbone 权重..."

DINOV2_CACHE="${TORCH_HOME}/hub/checkpoints"
DINOV2_FILE="dinov2_vitl14_pretrain.pth"
DINOV2_URL="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"

mkdir -p "$DINOV2_CACHE"

if [ -f "${DINOV2_CACHE}/${DINOV2_FILE}" ]; then
    echo "✓ DINOv2 backbone 已存在: ${DINOV2_CACHE}/${DINOV2_FILE}"
else
    echo "  DINOv2 backbone 不存在，尝试下载..."
    echo "  URL: $DINOV2_URL"
    
    # 尝试下载 (可能需要代理)
    if wget -q --show-progress -O "${DINOV2_CACHE}/${DINOV2_FILE}" "$DINOV2_URL" 2>/dev/null; then
        echo "✓ DINOv2 backbone 下载成功"
    elif curl -L -o "${DINOV2_CACHE}/${DINOV2_FILE}" "$DINOV2_URL" 2>/dev/null; then
        echo "✓ DINOv2 backbone 下载成功 (via curl)"
    else
        echo ""
        echo "=============================================="
        echo "⚠️  DINOv2 backbone 下载失败!"
        echo "=============================================="
        echo "请手动下载以下文件:"
        echo "  URL: $DINOV2_URL"
        echo "  保存到: ${DINOV2_CACHE}/${DINOV2_FILE}"
        echo ""
        echo "可以尝试:"
        echo "  1. 在可访问外网的机器上下载，然后传输到此服务器"
        echo "  2. 使用代理下载"
        echo "=============================================="
        exit 1
    fi
fi

# =============================================================================
# 验证下载
# =============================================================================
echo ""
echo "=============================================="
echo "验证下载结果"
echo "=============================================="

# 检查 HuggingFace 模型
echo ""
echo ">>> HuggingFace 缓存:"
ls -la "${HF_HOME}/hub/" 2>/dev/null | grep -E "lpiccinelli|unidepth" || echo "  (待验证)"

# 检查 PyTorch hub 缓存
echo ""
echo ">>> PyTorch hub 缓存:"
ls -la "${TORCH_HOME}/hub/checkpoints/" 2>/dev/null | head -10

# 最终验证
echo ""
echo "=============================================="
echo "最终测试: 加载 UniDepth 模型"
echo "=============================================="

python3 -c "
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = '${HF_HOME}'
os.environ['TORCH_HOME'] = '${TORCH_HOME}'

print('测试加载 UniDepth V2 模型...')
from unidepth.models import UniDepthV2
import torch

# 加载模型 (应该从缓存加载，不需要网络)
model = UniDepthV2.from_pretrained('lpiccinelli/unidepth-v2-vitl14')
if torch.cuda.is_available():
    model = model.to('cuda')
    print('✓ 模型已成功加载到 GPU')
else:
    print('✓ 模型已成功加载 (CPU)')

print('✓ 所有模型预下载完成!')
"

echo ""
echo "=============================================="
echo "预下载完成!"
echo "=============================================="
echo "现在可以提交作业: sbatch scripts/nuscenes_pipeline_multi.sh"
echo "=============================================="
