#!/usr/bin/env bash
# 在板端宿主启动转换容器，静态检查两份权重或严格加载网络，结果写入 logs/。
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../deploy/stage_common.sh"
if (( $# == 0 )); then
    mode=check_weights
    mount_sources core/weights.py
    args=(-S -m stages.check_weights)
elif [[ $# == 1 && $1 == --networks ]]; then
    mode=check_networks
    mount_networks tinycd yolo
    args=(-m stages.check_networks)
else
    echo '用法：bash stages/check_weights.sh [--networks]' >&2
    exit 2
fi
stage_init
mount_sources config/weights.json core/artifacts.py "stages/$mode.py"
mount_weights
run_stage "$mode" 128m /tmp "${args[@]}"
