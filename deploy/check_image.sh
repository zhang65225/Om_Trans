#!/usr/bin/env bash
# 在板端宿主核对已导入的转换镜像 ID，再启动临时容器检查 ATC、ONNX 和 TorchVision。
# 第 4.12 步只验证工具能否使用，不读取模型权重或生成 OM。
set -euo pipefail
if (( $# )); then
    echo '用法：bash deploy/check_image.sh' >&2
    exit 2
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/converter_image.sh"
# 直接使用镜像内的入口和固化依赖，不覆盖代码、不挂权重或设备。仅 ATC 需要只读驱动库。
driver=/usr/local/Ascend/driver/lib64
exec "${engine[@]}" run --rm --pull=never --network none --read-only \
    --mount "type=bind,src=$driver,dst=$driver,readonly" \
    --tmpfs /tmp:rw,nosuid,nodev,size=256m -e HOME=/tmp "$expected"
