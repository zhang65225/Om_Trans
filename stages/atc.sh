#!/usr/bin/env bash
# 在板端宿主启动禁网转换容器，将自测小图或已导出的单个 ONNX 编译为 OM 并保存日志。
# 只读挂载驱动库，不映射 NPU，不执行 OM。自测与正式编译的目录互相独立。
set -euo pipefail
if [[ $# == 1 && $1 == smoke ]]; then
    model=smoke
    version=smoke
elif [[ $# == 2 && $1 =~ ^(tinycd|yolo)$ && $2 =~ ^[a-z0-9][a-z0-9._-]{0,62}$ ]]; then
    model=$1
    version=$2
else
    echo '用法：bash stages/atc.sh smoke | {tinycd|yolo} <版本>' >&2
    exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$project/deploy/converter_image.sh"
driver=/usr/local/Ascend/driver/lib64
[[ -r $driver/libascend_hal.so ]] || { echo "缺少宿主 HAL 库 $driver" >&2; exit 1; }
mounts=(--mount "type=bind,src=$driver,dst=$driver,readonly")
items=(core/atc.py core/onnx_graph.py stages/run_atc.py)
mkdir -p -- "$project/logs" "$project/outputs"
if [[ $model == smoke ]]; then
    output=$(mktemp -d "$project/outputs/atc_smoke_XXXXXXXX")
else
    folder="$project/outputs/onnx/$version/$model"
    [[ -f $folder/export.json && -f $folder/$model.onnx ]] || {
        echo "缺少导出结果 $folder" >&2
        exit 1
    }
    items+=(config/onnx.json config/weights.json)
    mounts+=(--mount "type=bind,src=$folder,dst=/artifact,readonly")
    output="$project/outputs/om/$version/$model"
    mkdir -p -- "$(dirname -- "$output")"
    mkdir -- "$output" || { echo "无法新建 $output，保留原有文件" >&2; exit 1; }
fi
for item in "${items[@]}"; do
    mounts+=(--mount "type=bind,src=$project/$item,dst=/opt/om_converter/$item,readonly")
done
log=$(mktemp "$project/logs/atc_${model}_XXXXXXXX.log")
echo "日志 $log"
{
    echo "IMAGE $actual"
    echo "产物 $output"
    # 编译器缓存和日志写入本次独立目录，避免写入只读镜像或工程源码。
    "${engine[@]}" run --rm --pull=never --network none --read-only \
        "${mounts[@]}" --mount "type=bind,src=$output,dst=/output" \
        --tmpfs /tmp:rw,nosuid,nodev,size=512m -e HOME=/output -e OMP_NUM_THREADS=1 \
        "$expected" python3 -m stages.run_atc "$model" "$expected" "$version"
} 2>&1 | tee "$log"
