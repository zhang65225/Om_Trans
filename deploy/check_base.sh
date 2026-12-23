#!/usr/bin/env bash
# 第 4.9 步在板端宿主运行。仅检查本机已导入的 ARM64 基础镜像，不拉取或构建镜像。
set -euo pipefail
if (( $# )); then
    echo '用法：bash deploy/check_base.sh' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# 固定 14 层基础镜像 ID，不使用独立 MindIE 服务镜像，也不受标签重新指向的影响。
image=sha256:0e7a79ee79783f60c1ec661a47ecd96234b4c62c3a264a3a8f357cb15e865992
engine=(docker --host unix:///var/run/docker.sock)
platform=$("${engine[@]}" image inspect --format '{{.Os}}/{{.Architecture}}' "$image")
if [[ $platform != linux/arm64 ]]; then
    echo "基础镜像平台异常 $platform" >&2
    exit 1
fi
echo "BASE_IMAGE $platform $image"
# 容器不接入网络或设备，不挂宿主目录。仅给工具缓存预留 256 MiB 临时空间。
# 禁用 Torch 设备后端自动加载，检查导出工具时不初始化 NPU。前台退出码直接传回。
exec "${engine[@]}" run --rm -i --pull=never --network none --read-only \
    --workdir /tmp --tmpfs /tmp:rw,nosuid,nodev,size=256m \
    -e HOME=/tmp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    --entrypoint python3 "$image" -B -u - < "$here/check_base.py"
