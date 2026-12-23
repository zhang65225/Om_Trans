#!/usr/bin/env bash
# 第 5.1 步，在板端宿主执行。只读挂载本阶段代码、配置和两份权重，保留容器退出码。
set -euo pipefail
if (( $# )); then
    echo '用法：bash stages/check_weights.sh' >&2
    exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
weights=$(dirname -- "$project")/Assets/models
source "$project/deploy/converter_image.sh"
# 不挂载整个 Assets 或工程目录，避免暴露其他模型或遮住镜像内的入口和依赖。
mounts=()
for item in config/weights.json core/weights.py stages/check_weights.py; do
    mounts+=(--mount "type=bind,src=$project/$item,dst=/opt/om_converter/$item,readonly")
done
# 只采用受版本控制的配置列出的文件，配置解析失败时不启动容器。
files=$(cd -- "$project" && python3 -B -S -m stages.check_weights --list-files)
while IFS= read -r item; do
    mounts+=(--mount "type=bind,src=$weights/$item,dst=/weights/$item,readonly")
done <<< "$files"

# 每次生成独立日志，包含版本和检查结果。pipefail 保留 Docker 或写日志的错误。
mkdir -p -- "$project/logs"
log=$(mktemp "$project/logs/check_weights_XXXXXXXX.log")
echo "日志 $log"
{
    echo "IMAGE $actual"
    "${engine[@]}" run --rm --pull=never --network none --read-only \
        "${mounts[@]}" "$expected" python3 -S -m stages.check_weights
} 2>&1 | tee "$log"
