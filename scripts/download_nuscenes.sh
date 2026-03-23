#!/bin/bash
# =============================================================================
# nuScenes 数据集下载脚本 - HUGSIM 专用
# =============================================================================
# 
# 用法:
#   1. 精简下载 (推荐): ./download_nuscenes.sh slim
#   2. 完整下载: ./download_nuscenes.sh full
#   3. 最小下载 (仅测试): ./download_nuscenes.sh mini
#   4. 指定目录: ./download_nuscenes.sh slim /custom/path
#
# 注意: 
#   - 完整下载约 314GB (相机+LiDAR+Radar)
#   - 精简下载约 280GB (推荐，相机+LiDAR，HUGSIM不需要Radar)
#   - 最小下载约 4GB (仅 mini 集，用于测试)
#
# 默认下载到: HUGSIM/assets/nuscenes
# =============================================================================

set -e

# 获取脚本所在目录，计算默认下载路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
DEFAULT_DOWNLOAD_DIR="${PROJECT_ROOT}/assets/nuscenes"

# 检查参数
if [ $# -lt 1 ]; then
    echo "用法: $0 <模式: full|slim|mini> [下载目录]"
    echo ""
    echo "模式说明:"
    echo "  slim - 精简下载 (~280GB): 相机+LiDAR (推荐，HUGSIM不需要Radar)"
    echo "  full - 完整下载 (~314GB): 相机+LiDAR+Radar"
    echo "  mini - 最小下载 (~4GB): 仅 mini 集用于测试"
    echo ""
    echo "默认下载目录: ${DEFAULT_DOWNLOAD_DIR}"
    exit 1
fi

MODE=$1
DOWNLOAD_DIR=${2:-${DEFAULT_DOWNLOAD_DIR}}
S3_BASE="s3://motional-nuscenes/public/v1.0"

# 创建下载目录
mkdir -p ${DOWNLOAD_DIR}
cd ${DOWNLOAD_DIR}

echo "=============================================="
echo "nuScenes 下载脚本 - HUGSIM"
echo "=============================================="
echo "下载目录: ${DOWNLOAD_DIR}"
echo "下载模式: ${MODE}"
echo "=============================================="

# 检查 AWS CLI
if ! command -v aws &> /dev/null; then
    echo "错误: 需要安装 AWS CLI"
    echo "安装命令: pip install awscli"
    exit 1
fi

download_file() {
    local file=$1
    local desc=$2
    echo ""
    echo ">>> 下载: ${desc}"
    echo "    文件: ${file}"
    
    if [ -f "${file}" ]; then
        echo "    [跳过] 文件已存在"
    else
        aws s3 cp ${S3_BASE}/${file} . --no-sign-request
        echo "    [完成]"
    fi
}

# ===================== 下载元数据 (所有模式都需要) =====================
echo ""
echo "========== 步骤 1/4: 下载元数据 =========="
download_file "v1.0-trainval_meta.tgz" "训练集+验证集元数据 (~440MB)"

# ===================== 下载地图 (所有模式都需要) =====================
echo ""
echo "========== 步骤 2/4: 下载地图数据 =========="
download_file "nuScenes-map-expansion-v1.3.zip" "HD地图扩展包 (~380MB)"

# ===================== 根据模式下载数据 =====================
case ${MODE} in
    "mini")
        echo ""
        echo "========== 步骤 3/4: 下载 Mini 数据集 =========="
        download_file "v1.0-mini.tgz" "Mini数据集 (~4GB)"
        echo ""
        echo "========== 步骤 4/4: 跳过 (Mini模式) =========="
        ;;
        
    "slim")
        echo ""
        echo "========== 步骤 3/4: 下载相机数据 (无Radar) =========="
        for i in $(seq -f "%02g" 1 10); do
            download_file "v1.0-trainval${i}_blobs_camera.tgz" "相机数据 Part ${i}/10"
        done
        
        echo ""
        echo "========== 步骤 4/4: 下载LiDAR数据 =========="
        for i in $(seq -f "%02g" 1 10); do
            download_file "v1.0-trainval${i}_blobs_lidar.tgz" "LiDAR数据 Part ${i}/10"
        done
        ;;
        
    "full")
        echo ""
        echo "========== 步骤 3/4: 下载完整数据 =========="
        for i in $(seq -f "%02g" 1 10); do
            download_file "v1.0-trainval${i}_blobs.tgz" "完整数据 Part ${i}/10"
        done
        
        echo ""
        echo "========== 步骤 4/4: 跳过 (已包含在完整数据中) =========="
        ;;
        
    *)
        echo "错误: 未知模式 '${MODE}'"
        echo "可选模式: full, slim, mini"
        exit 1
        ;;
esac

echo ""
echo "=============================================="
echo "下载完成!"
echo "=============================================="
echo ""
echo "下一步操作:"
echo ""
echo "1. 解压元数据:"
echo "   cd ${DOWNLOAD_DIR}"
echo "   tar -xzf v1.0-trainval_meta.tgz"
echo ""
echo "2. 解压地图:"
echo "   unzip nuScenes-map-expansion-v1.3.zip -d maps"
echo ""

if [ "${MODE}" == "mini" ]; then
    echo "3. 解压 Mini 数据:"
    echo "   tar -xzf v1.0-mini.tgz"
else
    echo "3. 解压数据文件 (需要较长时间):"
    echo "   for f in v1.0-trainval*_blobs*.tgz; do tar -xzf \$f; done"
fi

echo ""
echo "4. 使用 ASAP 提升帧率 (2Hz → 12Hz):"
echo "   参考: https://github.com/JeffWang987/ASAP"
echo ""
echo "5. 更新配置文件中的数据路径:"
echo "   编辑 configs/sim/nuscenes_base_local.yaml"
echo "   设置 HD_map.path 为: ${DOWNLOAD_DIR}"
echo ""
echo "=============================================="
