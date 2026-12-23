#!/usr/bin/env bash
# 第 4.12 步。宿主只核验已导入的候选镜像，不拉取、不导入、不覆盖标签。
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
