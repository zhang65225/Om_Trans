#!/usr/bin/env bash
# 在板端宿主启动转换容器，运行依赖 Torch、ONNX 和原始权重的回归测试并保存日志。
# 业务网络只做严格加载，导出使用测试图，ATC 调用由测试模拟。
set -euo pipefail
if (( $# )); then
    echo '用法：bash tests/run_container.sh' >&2
    exit 2
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/../deploy/stage_common.sh"
stage_init
mount_sources config/weights.json config/onnx.json core/artifacts.py core/onnx_graph.py \
    core/atc.py stages/run_atc.py tests/test_networks.py tests/test_onnx.py tests/test_atc.py
mount_networks tinycd yolo
mount_weights
run_stage container_tests 256m /tmp -m unittest discover -s tests -v
# unittest 对跳过用例仍返回零，容器内应完整执行所有挂载的测试。
grep -qx 'OK' "$log" && grep -Eq '^Ran [1-9][0-9]* tests? in ' "$log" || {
    echo "容器回归未完整执行，请查看 $log" >&2
    exit 1
}
echo CONTAINER_TESTS_OK | tee -a "$log"
