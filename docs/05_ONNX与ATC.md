# ONNX 导出、静态检查与 ATC 编译

以下命令在板端宿主 `/data/Board/Om_Converter` 用 Bash 执行。各入口核对转换镜像的完整 ID，临时容器禁网、根目录只读，不映射 NPU。5.3 和 5.4 使用小型测试图。真实权重只在第 6 阶段导出时按模型只读挂载。

## 5.3 ONNX 接口自测

```bash
cd /data/Board/Om_Converter
bash stages/onnx.sh selftest
printf 'exit=%s\n' "$?"
```

2026-12-23 已通过，见 `logs/onnx_selftest_tools_5FdQqfwx.log`。Torch 2.9.0+cpu、ONNX 1.21.0，两个 `ONNX_INTERFACE_OK`、5 项测试通过、`ONNX_SELFTEST_OK`，退出码 0。测试图只存于容器临时目录。Torch 的旧导出接口弃用提示已记录，当前镜像沿用 `dynamo=False`。

[配置](../config/onnx.json)按模型指定 `opset`、`inputs`、`outputs`。首版选择 opset 13，沿用原 YOLO 导出器的版本，两个网络的实际兼容性分别验证。输入输出均为静态 FP32 NCHW，字段排列顺序对应网络的位置参数、输出顺序和 ATC 输入顺序。

| 模型 | 输入 | 输出 |
|---|---|---|
| TinyCD | `t1`、`t2` 各为 `[1,3,512,512]` | `probability` 为 `[1,1,512,512]` |
| YOLO26s-OBB | `images` 为 `[1,3,1024,1024]` | `p3`、`p4`、`p5` 均为 20 通道，空间大小分别为 128×128、64×64、32×32 |

[接口测试](../tests/test_onnx.py)用无参数的双输入差分图和三输出池化图验证导出器与检查器。检查覆盖有序接口、数据类型、维度、输入连接、文件摘要和清单来源。真实模型的算子支持、数值和性能另验。

## 5.4 ATC 小图编译

2026-12-23 用户已在板端执行通过。脚本用 [ONNX 小图生成器](../stages/run_atc.py) 创建单个 ReLU 节点，输入 `image` 和输出 `result` 都是 `[1,3,16,16]`。通过静态检查后，调用镜像内的 ATC 编译成 `smoke.om`。无需业务权重、影像数据、常驻服务或设备锁。

```bash
cd /data/Board/Om_Converter
bash stages/atc.sh smoke
printf 'exit=%s\n' "$?"
```

- 预期依次出现 `CONVERTER_ID_OK`、`ATC_INPUT_OK smoke`、`ATC_START smoke`、`ATC_SMOKE_OK smoke bytes=… sha256=…`，退出码 0。
- 宿主每次新建 `outputs/atc_smoke_XXXXXXXX/`，其中保存 `smoke.onnx`、`atc.log`、`smoke.om` 和成功后生成的 `compile.json`。终端显示的 `logs/atc_smoke_*.log` 记录整体流程。
- 若失败，保留输出目录，查看终端第一条错误与本次 `atc.log`。出现 HAL 加载错误时先核对[驱动库挂载](01_基础环境.md)。编译器退出非零、文件缺失或为空都会阻止写入成功清单。小图通过只证明工具链能完成该图的编译。
- [板端实测记录](../evidence/atc_smoke_20261223.json)显示容器 `60df797e69f5` 于 22:22:29 启动，22:24:13 以 0 退出并销毁。输出目录 `outputs/atc_smoke_lgc82NFe/`，输入 ONNX 为 111 字节，OM 为 14,802 字节，两个摘要与清单逐项一致。未执行 OM。
- 无设备挂载下，`atc.log` 含 205 行 DRV 和 1 行 ATRACE 错误，涉及设备打开及平台信息查询。末尾记录 `ATC run success`。保留诊断和现有挂载条件，正式编译时仍须检查本轮返回码、日志和产物。

## 第 6 阶段按模型转换

首轮选择版本 `v1`。先完成 TinyCD 的导出、独立静态检查和编译，再按相同顺序处理 YOLO。每步核对成功标志及退出码后再执行下一步。版本号由小写字母或数字开头，可包含点、下划线和连字符，最长 63 个字符。两个模型可使用同一版本号，产物分目录存放。

| 操作 | TinyCD | YOLO26s-OBB | 成功标志 |
|---|---|---|---|
| 导出 | `bash stages/onnx.sh export tinycd v1` | `bash stages/onnx.sh export yolo v1` | `ONNX_EXPORT_OK` |
| 静态检查 | `bash stages/onnx.sh check tinycd v1` | `bash stages/onnx.sh check yolo v1` | `ONNX_CHECK_OK` |
| 编译 | `bash stages/atc.sh tinycd v1` | `bash stages/atc.sh yolo v1` | `ATC_COMPILE_OK` |

1. [导出](../stages/onnx.sh)重新核对权重摘要，严格加载本地网络。Torch 导出器使用零值占位张量跟踪前向，生成单文件 ONNX。没有额外的样本推理或计时。输出在 `outputs/onnx/<版本>/<模型>/`，含 `<模型>.onnx` 和 `export.json`，记录环境、接口、原件信息和摘要。
2. [静态检查](../core/onnx_graph.py)只读挂载导出目录，核对清单及摘要，使用 ONNX 完整检查和形状推导，检查每个输出到各输入的连接，打印节点数和算子统计。不运行 ONNX Runtime。
3. [编译](../stages/atc.sh)开始前再次检查同一份 ONNX。[ATC 参数](../core/atc.py)固定 ONNX 框架编号 5、NCHW、FP32 输出和 Ascend310P1，输入形状从配置生成。双输入通过一个 `--input_shape` 参数传递。只读挂载宿主驱动库，沿用镜像入口为 ATC 子进程设置 HAL 搜索路径。产物在 `outputs/om/<版本>/<模型>/`，包括 OM、编译日志和含参数及文件摘要的 `compile.json`。

每次导出和编译独占新目录，失败保留现场。导出失败时用新版本重做，检查可只读重复执行。编译失败需保留原目录并安排新的转换版本。导出和编译清单均记录版本号。两个模型都编译完成后再进行[版本发布与复核](06_双模型版本发布.md)。真机推理验收由 RDC300I 执行。

### 6.1 TinyCD v1 导出实测

2026-12-23 用户在板端宿主执行 `bash stages/onnx.sh export tinycd v1`。容器 `40e8ba1d827d` 于 22:30:09 启动，22:30:19 以 0 退出并销毁。宿主核对原始 PTH、检查日志、镜像 ID、5.2 权重记录、接口配置和导出清单，均与[本轮记录](../evidence/tinycd_v1_export.json)一致。文件 `outputs/onnx/v1/tinycd/tinycd.onnx` 为 1,240,984 字节，SHA256 为 `10f44ad34febb6051633f0b3b2f7b8d110dc7a424d107a64a056acd3903810fd`。

**归一化警告。** 本次在同一镜像中检查 Torch 2.9.0+cpu 的 `_apply_instance_norm` 和传统导出器的 `symbolic_opset9.instance_norm`。前者将 `self.training or not self.track_running_stats` 传给归一化算子，后者将这个 `use_input_stats` 标志传给训练模式检查。[TinyCD](../models/tinycd/network.py) 的 10 个 `InstanceNorm2d` 层都使用 `track_running_stats=False`，评估时仍按当前输入计算均值和方差，因此出现 `instance_norm ... train=True` 提示。网络保持评估模式。

只读解析本次模型，确认 10 个 `InstanceNormalization` 节点的通道数、缩放 1、偏置 0 和 FP32 精度下的 epsilon 1e-5 符合网络设置。两个输入均为 `[1,3,512,512]`，输出为 `[1,1,512,512]`。保留 v1 和警告记录，无需改变归一化行为或重新导出。算子在 ATC 上的兼容性及 OM 推理效果分别留到编译和业务验收验证。

### 6.2 TinyCD v1 静态检查

2026-12-23 用户在宿主执行 `bash stages/onnx.sh check tinycd v1`，得到 `ONNX_CHECK_OK tinycd`。22:33:45 Docker 事件确认容器 `762673dbe381` 以 0 退出并销毁。[检查记录](../evidence/tinycd_v1_check.json)与 6.1 的 ONNX、导出清单及配置一致。完整图检查与形状推导通过，两期输入均连接到输出 `probability`。15 类算子合计 497 个节点，其中包括 120 个 Conv、10 个 InstanceNormalization 和 3 个 Resize。该结果只覆盖静态图。

### 6.3 TinyCD v1 编译

在板端宿主执行 `bash stages/atc.sh tinycd v1`。脚本只读挂载 `outputs/onnx/v1/tinycd/`，再次核对摘要和接口。编译目标为 Ascend310P1，按 NCHW 顺序传入单个双输入参数 `--input_shape=t1:1,3,512,512;t2:1,3,512,512`，输出类型为 FP32。

看到 `ATC_START` 后，详细输出写入 `outputs/om/v1/tinycd/atc.log`。完成时应有 `ATC_COMPILE_OK tinycd`、退出码 0、非空的 `tinycd.om` 和 `compile.json`。失败时保留整个目录及宿主日志，先核查第一条编译异常，避免重复创建同名目录。该步骤不执行 OM。

**2026-12-23 板端编译通过。** 容器 `2b77b27bd8be` 于 22:36:09 启动，22:38:04 以 0 退出并销毁。宿主复核 `outputs/om/v1/tinycd/tinycd.om` 为 3,458,352 字节，SHA256 为 `95c470d1bd3040e664a2c867c90c78bacfd1b2faf50012d805021145e427610e`。输入摘要、算子统计、接口和参数与 [6.1](../evidence/tinycd_v1_export.json)、[6.2](../evidence/tinycd_v1_check.json) 及预期编译配置一致。详见[编译记录](../evidence/tinycd_v1_compile.json)。

编译容器未映射 NPU。`atc.log` 中有 206 行 DRV 和 1 行 ATRACE 错误，涉及设备管理节点、HDC 和平台信息查询。日志末尾为 `ATC run success`，成功清单与文件一致。已保留诊断，尚未验证 OM 在 NPU 上的加载、执行或效果。

### 6.4 YOLO26s-OBB v1 导出

在板端宿主执行 `bash stages/onnx.sh export yolo v1`。只读挂载 `Assets/models/yolo/38dbd72ef680/yolo26s-obb.pt`。首轮指定 opset 13，输入 `images` 为 `[1,3,1024,1024]`，预期输出依次为 `p3`、`p4`、`p5`，空间尺寸分别为 128×128、64×64、32×32，每路 20 个通道。导出器使用占位输入跟踪前向，无需真实影像。

成功标志为 `ONNX_EXPORT_OK yolo` 和退出码 0。保留 `outputs/onnx/v1/yolo/yolo.onnx` 与 `export.json`，下一步再做独立静态检查。若失败，保留本轮目录并核对终端给出的 `logs/onnx_export_yolo_*.log`，不要用历史 ONNX 替换本次导出。

**2026-12-23 板端导出通过。** 容器 `fcb54dcdfa86` 于 22:40:30 启动，22:40:41 以 0 退出并销毁。宿主复核 `outputs/onnx/v1/yolo/yolo.onnx` 为 39,108,913 字节，SHA256 为 `011bbc3312c0b69a7e6e2ac7e1a982776a1104c61209004cb4de3cbd0c36f8aa`。原始 PT 摘要与 5.2 加载记录一致，导出清单、接口配置和日志相符。历史参考 ONNX 和 TinyCD OM 的摘要均未变化。详见[导出记录](../evidence/yolo_v1_export.json)。

### 6.5 YOLO26s-OBB v1 静态检查

在板端宿主执行 `bash stages/onnx.sh check yolo v1`。脚本只读挂载本次导出目录，将模型实际接口与配置比对，并执行 ONNX 结构检查和形状推导。确认 `images` 连接到 `p3`、`p4`、`p5` 各路输出，输出顺序、数据类型和尺寸均符合约定。成功时出现 `ONNX_CHECK_OK yolo` 和退出码 0。该步骤不运行推理。若失败，保留日志、ONNX 和清单供排查，暂缓 ATC 编译。

**2026-12-23 板端检查通过。** 22:48:10 Docker 事件确认容器 `748dba186f6b` 以 0 退出并销毁。[静态检查记录](../evidence/yolo_v1_check.json)与 6.4 导出清单、原文件和接口配置一致。输入 `images`、按序输出 `p3`、`p4`、`p5` 均通过形状和类型检查，三路输出均连接到输入。图中 13 类算子共 393 个节点，含 111 个 Conv、4 个 MatMul、2 个 Softmax 和 2 个 Resize。

### 6.6 YOLO26s-OBB v1 编译

在板端宿主执行 `bash stages/atc.sh yolo v1`。ATC 目标为 Ascend310P1，输入为 `images:1,3,1024,1024`，布局 NCHW，输出类型 FP32。脚本将本轮文件独立写入 `outputs/om/v1/yolo/`，保留 TinyCD 目录。

看到 `ATC_START yolo` 后，详细输出写入本轮 `atc.log`。成功时应出现 `ATC_COMPILE_OK yolo`，退出码为 0，目录中应有非空的 `yolo.om` 和 `compile.json`。失败时保留日志和目录。通过后再执行[双模型发布前检查](06_双模型版本发布.md#发布前检查)，不自动发布或切换业务配置。

**2026-12-23 板端编译通过。** 容器 `a9dbf39e3455` 在 22:51:35 启动，22:53:30 以 0 退出并销毁。宿主复核 `outputs/om/v1/yolo/yolo.om` 为 21,475,331 字节，SHA256 为 `efafd34be786a963a3b194f664294ed4a78ea8b93d498471c7005278d5334e28`。输入清单、参数和摘要与 6.4 导出、6.5 静态检查及本轮配置一致。详见[编译记录](../evidence/yolo_v1_compile.json)。

编译时未映射设备。与 TinyCD 编译相同，日志中有 206 行 DRV 和 1 行 ATRACE 错误，涉及设备和平台信息查询。末尾记录 `ATC run success`。保留本轮诊断，未执行 OM 加载或推理。两份 OM 均已通过[发布前检查](06_双模型版本发布.md#发布前检查)。
