#!/usr/bin/env bash
# 在板端宿主启动隔离转换容器，执行 ONNX 工具自测、单模型导出或已有文件的静态检查。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../deploy/stage_common.sh"
usage() {
    echo '用法：bash stages/onnx.sh selftest | {export|check} {tinycd|yolo} <版本>' >&2
    exit 2
}
action=${1-}
model=${2-}
version=${3-}
case "$action" in
    selftest) [[ $# == 1 ]] || usage ;;
    export|check) [[ $# == 3 ]] && valid_target "$model" "$version" || usage ;;
    *) usage ;;
esac
stage_init
mount_sources core/artifacts.py core/onnx_graph.py config/onnx.json
stage_detail=" ACTION $action MODEL ${model:--} VERSION ${version:--}"
if [[ $action == selftest ]]; then
    mount_sources tests/test_onnx.py
    run_stage onnx_selftest_tools 256m /tmp -m unittest discover -s tests -p test_onnx.py -v
    # unittest 跳过测试也可能返回 0，必须确认两种接口实际通过。
    for name in tinycd yolo; do
        grep -Fq "ONNX_INTERFACE_OK $name " "$log" || { echo "缺少 $name 接口自测结果" >&2; exit 1; }
    done
    echo ONNX_SELFTEST_OK | tee -a "$log"
else
    mount_sources stages/run_onnx.py config/weights.json
    folder="$project/outputs/onnx/$version/$model"
    if [[ $action == export ]]; then
        mount_networks "$model"
        mount_weights --model "$model"
        create_output "$folder" /artifact
    else
        mount_onnx "$model" "$version"
    fi
    echo "产物 $folder"
    run_stage "onnx_${action}_$model" 256m /tmp -m stages.run_onnx "$action" "$model" "$expected" "$version"
fi
