#!/usr/bin/env bash
# 在板端宿主启动隔离转换容器，执行 ONNX 工具自测、单模型导出或已有文件的静态检查。
# 仅导出模式写 outputs/onnx/<版本>/<模型>/。日志按次保存在 logs/，全部模式均不映射 NPU。
set -euo pipefail
usage() {
    echo '用法：bash stages/onnx.sh selftest | {export|check} {tinycd|yolo} <版本>' >&2
    exit 2
}
action=${1-}
model=${2-}
version=${3-}
case "$action" in
    selftest) [[ $# == 1 ]] || usage ;;
    export|check)
        [[ $# == 3 && $model =~ ^(tinycd|yolo)$ && $version =~ ^[a-z0-9][a-z0-9._-]{0,62}$ ]] || usage
        ;;
    *) usage ;;
esac
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$project/deploy/converter_image.sh"
items=(core/onnx_graph.py config/onnx.json)
mounts=()
if [[ $action == selftest ]]; then
    # 自测只挂载测试脚本、接口配置和公共工具，不提供原始模型或输出目录。
    items+=(tests/test_onnx.py)
    args=(-m unittest discover -s tests -p test_onnx.py -v)
else
    items+=(stages/run_onnx.py config/weights.json)
    args=(-m stages.run_onnx "$action" "$model" "$expected" "$version")
    folder="$project/outputs/onnx/$version/$model"
    if [[ $action == export ]]; then
        items+=(core/networks.py models/tinycd/network.py models/yolo/blocks.py
                models/yolo/network.py models/yolo/checkpoint.py)
        item=$(cd -- "$project" && python3 -B -S -m stages.check_weights --list-files --model "$model")
        weight="$(dirname -- "$project")/Assets/models/$item"
        [[ -f $weight ]] || { echo "缺少权重 $weight" >&2; exit 1; }
        # 用独占创建的目录隔离不同版本及并发任务，失败时保留目录，不自动覆盖或清理。
        mkdir -p -- "$(dirname -- "$folder")"
        mkdir -- "$folder" || { echo "无法新建 $folder，请检查权限或改用新版本" >&2; exit 1; }
        mounts+=(--mount "type=bind,src=$weight,dst=/weights/$item,readonly"
                 --mount "type=bind,src=$folder,dst=/artifact")
    else
        [[ -f $folder/export.json && -f $folder/$model.onnx ]] || {
            echo "缺少导出清单或模型 $folder" >&2
            exit 1
        }
        mounts+=(--mount "type=bind,src=$folder,dst=/artifact,readonly")
    fi
    echo "产物 $folder"
fi
for item in "${items[@]}"; do
    mounts+=(--mount "type=bind,src=$project/$item,dst=/opt/om_converter/$item,readonly")
done
mkdir -p -- "$project/logs"
log=$(mktemp "$project/logs/onnx_${action}_${model:-tools}_XXXXXXXX.log")
echo "日志 $log"
{
    echo "IMAGE $actual ACTION $action MODEL ${model:--} VERSION ${version:--}"
    "${engine[@]}" run --rm --pull=never --network none --read-only \
        "${mounts[@]}" --tmpfs /tmp:rw,nosuid,nodev,size=256m -e HOME=/tmp -e OMP_NUM_THREADS=1 \
        "$expected" python3 "${args[@]}"
} 2>&1 | tee "$log"
if [[ $action == selftest ]]; then
    # unittest 在测试被跳过时也可能返回 0，必须确认两份接口实际通过。
    for name in tinycd yolo; do
        grep -Fq "ONNX_INTERFACE_OK $name " "$log" || { echo "缺少 $name 接口自测结果" >&2; exit 1; }
    done
    echo ONNX_SELFTEST_OK | tee -a "$log"
fi
