#!/usr/bin/env bash
# 独立转换容器的前台入口。默认只检查工具链，不读取模型、不访问设备、不启动服务。
set -euo pipefail
here=/opt/om_converter/deploy
case "${1-}" in
    check)
        [[ $# == 1 ]] || { echo 'check 不接受额外参数' >&2; exit 2; }
        python3 -B -u "$here/check_base.py"
        python3 -B -u "$here/check_export_deps.py" --installed
        echo CONVERTER_IMAGE_OK
        ;;
    atc)
        # 只有 ATC 命令需要宿主板厂 HAL。保持 Python 导出环境的动态库路径不变。
        driver=/usr/local/Ascend/driver/lib64
        [[ -r $driver/libascend_hal.so ]] || { echo "缺少只读驱动库 $driver" >&2; exit 1; }
        export LD_LIBRARY_PATH="$driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        exec "$@"
        ;;
    python3)
        # 后续各阶段用同一解释器执行，禁用字节码写入，保留调用方参数边界和退出码。
        shift
        exec python3 -B -u "$@"
        ;;
    *) echo '可用命令为 check、atc、python3' >&2; exit 2 ;;
esac
