#!/usr/bin/env bash
# 在板端宿主按版本核对双 OM 文件并记录日志，只有 publish 会写入共享 Assets。
# check 核对转换输出，verify 复查已发布版本。三个模式均不启动容器、不占用 NPU。
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^(check|publish|verify)$ || ! $2 =~ ^[a-z0-9][a-z0-9._-]{0,62}$ ]]; then
    echo '用法：bash stages/release.sh {check|publish|verify} <版本>' >&2
    exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p logs
log=$(mktemp "logs/release_${1}_XXXXXXXX.log")
echo "日志 $PWD/$log"
python3 -B -S -m stages.release "$@" 2>&1 | tee "$log"
