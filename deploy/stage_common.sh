#!/usr/bin/env bash
# 供板端宿主的转换脚本加载，统一选择挂载文件、隔离输出并保存容器日志。
# 调用方先启用 set -euo pipefail，解析参数后再调用 stage_init 核验镜像。
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mounts=()
stage_detail=
output=

valid_target() {
    [[ $1 =~ ^(tinycd|yolo)$ && $2 =~ ^[a-z0-9][a-z0-9._-]{0,62}$ ]]
}

stage_init() {
    source "$project/deploy/converter_image.sh"
    mkdir -p -- "$project/logs"
}

mount_sources() {
    local item
    for item in "$@"; do
        mounts+=(--mount "type=bind,src=$project/$item,dst=/opt/om_converter/$item,readonly")
    done
}

mount_networks() {
    local model
    mount_sources core/networks.py
    for model in "$@"; do
        case "$model" in
            tinycd) mount_sources models/tinycd/network.py ;;
            yolo) mount_sources models/yolo/blocks.py models/yolo/network.py models/yolo/checkpoint.py ;;
        esac
    done
}

mount_weights() {
    local files item root
    root="$(dirname -- "$project")/Assets/models"
    # 先验证整份路径列表，配置解析失败时不启动容器。
    files=$(cd -- "$project" && python3 -B -S -m stages.check_weights --list-files "$@")
    while IFS= read -r item; do
        [[ -f $root/$item ]] || { echo "缺少权重 $root/$item" >&2; return 1; }
        mounts+=(--mount "type=bind,src=$root/$item,dst=/weights/$item,readonly")
    done <<< "$files"
}

mount_onnx() {
    local folder="$project/outputs/onnx/$2/$1"
    [[ -f $folder/export.json && -f $folder/$1.onnx ]] || {
        echo "缺少导出清单或模型 $folder" >&2
        return 1
    }
    mounts+=(--mount "type=bind,src=$folder,dst=/artifact,readonly")
}

create_output() {
    # 原子创建末级目录，既防止并发覆盖，也保留失败现场。
    mkdir -p -- "$(dirname -- "$1")"
    mkdir -- "$1" || { echo "无法新建 $1，请检查权限或改用新版本" >&2; return 1; }
    mounts+=(--mount "type=bind,src=$1,dst=$2")
}

run_stage() {
    local label=$1 tmp_size=$2 home=$3
    shift 3
    log=$(mktemp "$project/logs/${label}_XXXXXXXX.log")
    echo "日志 $log"
    {
        echo "IMAGE $expected$stage_detail"
        if [[ -n $output ]]; then
            echo "产物 $output"
        fi
        "${engine[@]}" run --rm --pull=never --network none --read-only \
            "${mounts[@]}" --tmpfs "/tmp:rw,nosuid,nodev,size=$tmp_size" \
            -e "HOME=$home" -e OMP_NUM_THREADS=1 "$expected" python3 "$@"
    } 2>&1 | tee "$log"
}
