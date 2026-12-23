#!/usr/bin/env bash
# 在板端宿主启动禁网容器，将自测小图或已导出的单个 ONNX 编译为 OM 并保存日志。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../deploy/stage_common.sh"
if [[ $# == 1 && $1 == smoke ]]; then
    model=smoke
    version=smoke
elif [[ $# == 2 ]] && valid_target "$1" "$2"; then
    model=$1
    version=$2
else
    echo '用法：bash stages/atc.sh smoke | {tinycd|yolo} <版本>' >&2
    exit 2
fi
stage_init
driver=/usr/local/Ascend/driver/lib64
[[ -r $driver/libascend_hal.so ]] || { echo "缺少宿主 HAL 库 $driver" >&2; exit 1; }
mounts+=(--mount "type=bind,src=$driver,dst=$driver,readonly")
mount_sources core/artifacts.py core/atc.py core/onnx_graph.py stages/run_atc.py
if [[ $model == smoke ]]; then
    mkdir -p -- "$project/outputs"
    output=$(mktemp -d "$project/outputs/atc_smoke_XXXXXXXX")
    mounts+=(--mount "type=bind,src=$output,dst=/output")
else
    mount_sources config/onnx.json config/weights.json
    mount_onnx "$model" "$version"
    output="$project/outputs/om/$version/$model"
    create_output "$output" /output
fi
# 编译缓存与日志只写入本轮目录，不映射 NPU。
run_stage "atc_$model" 512m /output -m stages.run_atc "$model" "$expected" "$version"
