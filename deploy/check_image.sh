#!/usr/bin/env bash
# 第 4.12 步。宿主只核验已导入的候选镜像，不拉取、不导入、不覆盖标签。
set -euo pipefail
if (( $# )); then
    echo '用法：bash deploy/check_image.sh' >&2
    exit 2
fi
# ID 取自本轮已复核的镜像配置，完整 ID 同时限定了架构、层摘要顺序和入口。
tag=om-converter:8.5.1-rc1
expected=sha256:a0ef85f6536b8bd01b224422e820b8e3178fda49c2a9510dc10a6167163d15b9
engine=(docker --host unix:///var/run/docker.sock)
actual=$("${engine[@]}" image inspect --format '{{.Id}}' "$tag")
if [[ $actual != "$expected" ]]; then
    echo "镜像 $tag 的 ID 不符，实际为 $actual，停止检查。" >&2
    exit 1
fi
echo "CONVERTER_ID_OK $actual"
# 直接使用镜像内的入口和固化依赖，不覆盖代码、不挂权重或设备。仅 ATC 需要只读驱动库。
driver=/usr/local/Ascend/driver/lib64
exec "${engine[@]}" run --rm --pull=never --network none --read-only \
    --mount "type=bind,src=$driver,dst=$driver,readonly" \
    --tmpfs /tmp:rw,nosuid,nodev,size=256m -e HOME=/tmp "$expected"
