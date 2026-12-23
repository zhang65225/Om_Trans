#!/usr/bin/env bash
# 供宿主检查与转换阶段 source。调用方启用 set -e，核对成功后用完整 ID 启动。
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
