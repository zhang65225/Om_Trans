#!/usr/bin/env bash
# 在板端宿主启动转换容器，检查 TinyCD 和 YOLO 的原始权重，结果写入宿主 logs/。
# 默认核对文件摘要和结构（5.1），--networks 验证两套网络能否严格加载权重（5.2）。
# 两种模式都只读挂载权重，不执行推理或生成 OM。
set -euo pipefail
mode=check_weights
items=(config/weights.json core/weights.py stages/check_weights.py)
args=(-S -m stages.check_weights)
if [[ $# == 1 && $1 == --networks ]]; then
    # 严格加载仅挂载网络定义和加载逻辑。使用镜像的 Torch，禁用设备后端自动发现。
    mode=check_networks
    items=(config/weights.json core/networks.py models/tinycd/network.py
           models/yolo/blocks.py models/yolo/network.py models/yolo/checkpoint.py stages/check_networks.py)
    args=(-m stages.check_networks)
elif (( $# )); then
    echo '用法：bash stages/check_weights.sh [--networks]' >&2
    exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
weights=$(dirname -- "$project")/Assets/models
source "$project/deploy/converter_image.sh"
# 不挂载整个 Assets 或工程目录，避免暴露其他模型或遮住镜像内的入口和依赖。
mounts=()
for item in "${items[@]}"; do
    mounts+=(--mount "type=bind,src=$project/$item,dst=/opt/om_converter/$item,readonly")
done
# 只采用受版本控制的配置列出的文件，配置解析失败时不启动容器。
files=$(cd -- "$project" && python3 -B -S -m stages.check_weights --list-files)
while IFS= read -r item; do
    mounts+=(--mount "type=bind,src=$weights/$item,dst=/weights/$item,readonly")
done <<< "$files"

# 每次生成独立日志，包含版本和检查结果。pipefail 保留 Docker 或写日志的错误。
mkdir -p -- "$project/logs"
log=$(mktemp "$project/logs/${mode}_XXXXXXXX.log")
echo "日志 $log"
{
    echo "IMAGE $actual"
    "${engine[@]}" run --rm --pull=never --network none --read-only \
        "${mounts[@]}" --tmpfs /tmp:rw,nosuid,nodev,size=128m -e HOME=/tmp -e OMP_NUM_THREADS=1 \
        "$expected" python3 "${args[@]}"
} 2>&1 | tee "$log"
