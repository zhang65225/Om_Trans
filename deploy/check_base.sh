#!/usr/bin/env bash
# 在板端宿主启动临时容器，检查 ARM64 基础镜像能否提供模型转换所需的工具。
# 默认检查 ATC、OPP 和 ONNX，--export-deps 检查离线 TorchVision 与导出接口。
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --export-deps ]]; then
    echo '用法：bash deploy/check_base.sh [--export-deps]' >&2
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
# 两项检查分别挂载所需输入，均不开放设备、网络、权重或宿主源码。
tmpfs=/tmp:rw,nosuid,nodev,size=256m
if [[ ${1-} == --export-deps ]]; then
    # 仅挂一个已登记的 ARM64 离线包，在容器临时目录中解压，不改宿主或镜像。
    wheel="$(dirname -- "$(dirname -- "$here")")"/Assets/offline/mindie_3_0_0/wheels/torchvision-0.24.0-cp311-cp311-manylinux_2_28_aarch64.whl
    mount="type=bind,src=$wheel,dst=/torchvision.whl,readonly"
    # 仅此模式需要从容器私有临时目录加载已校验的 TorchVision 原生扩展 _C.so。
    tmpfs+=,exec
    script=check_export_deps.py
else
    # atc.bin 启动即依赖本板 HAL 及同目录的动态库，保留镜像内的 CANN 8.5.1。
    driver=/usr/local/Ascend/driver/lib64
    mount="type=bind,src=$driver,dst=$driver,readonly"
    script=check_base.py
fi
# 禁用 Torch 设备后端自动加载，检查导出工具时不初始化 NPU。前台退出码直接传回。
exec "${engine[@]}" run --rm -i --pull=never --network none --read-only \
    --mount "$mount" \
    --workdir /tmp --tmpfs "$tmpfs" \
    -e HOME=/tmp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    --entrypoint python3 "$image" -B -u - < "$here/$script"
