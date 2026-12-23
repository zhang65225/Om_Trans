# ONNX 导出、静态检查与 ATC 编译

以下命令在板端宿主 `/data/Board/Om_Converter` 用 Bash 执行。各入口核对转换镜像的完整 ID，临时容器禁网、根目录只读，不映射 NPU。5.3 和 5.4 使用小型测试图。真实权重只在第 6 阶段导出时按模型只读挂载。

## 5.3 ONNX 接口自测

```bash
cd /data/Board/Om_Converter
bash stages/onnx.sh selftest
printf 'exit=%s\n' "$?"
```

2026-12-23 已通过，见 `logs/onnx_selftest_tools_5FdQqfwx.log`。Torch 2.9.0+cpu、ONNX 1.21.0，两个 `ONNX_INTERFACE_OK`、5 项测试通过、`ONNX_SELFTEST_OK`，退出码 0。测试图只存于容器临时目录。Torch 的旧导出接口弃用提示已记录，当前镜像沿用 `dynamo=False`。

[配置](../config/onnx.json)按模型指定 `opset`、`inputs`、`outputs`。首版选择 opset 13，沿用原 YOLO 导出器的版本，两个网络均已按此配置导出和编译。输入输出均为静态 FP32 NCHW，字段排列顺序对应网络的位置参数、输出顺序和 ATC 输入顺序。

| 模型 | 输入 | 输出 |
|---|---|---|
| TinyCD | `t1`、`t2` 各为 `[1,3,512,512]` | `probability` 为 `[1,1,512,512]` |
| YOLO26s-OBB | `images` 为 `[1,3,1024,1024]` | `p3`、`p4`、`p5` 均为 20 通道，空间大小分别为 128×128、64×64、32×32 |

[接口测试](../tests/test_onnx.py)用无参数的双输入差分图和三输出池化图验证导出器与检查器。检查覆盖有序接口、数据类型、维度、输入连接、文件摘要和清单来源。两套实际网络的编译结果见下文。

## 5.4 ATC 小图编译

2026-12-23 板端实测通过。脚本用 [ONNX 小图生成器](../stages/run_atc.py) 创建单个 ReLU 节点，输入 `image` 和输出 `result` 都是 `[1,3,16,16]`。通过静态检查后，调用镜像内的 ATC 编译成 `smoke.om`。无需业务权重、影像数据、常驻服务或设备锁。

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

两套模型的实际命令与新版本操作见[转换教程](07_转换教程.md)。以下记录对应 2026-12-23 的 v1，全部导出与编译目录已存在。

1. [导出](../stages/onnx.sh)重新核对权重摘要，严格加载本地网络。Torch 导出器使用零值占位张量跟踪前向，生成单文件 ONNX。没有额外的样本推理或计时。输出在 `outputs/onnx/<版本>/<模型>/`，含 `<模型>.onnx` 和 `export.json`，记录环境、接口、原件信息和摘要。
2. [静态检查](../core/onnx_graph.py)只读挂载导出目录，核对清单及摘要，使用 ONNX 完整检查和形状推导，检查每个输出到各输入的连接，打印节点数和算子统计。不运行 ONNX Runtime。
3. [编译](../stages/atc.sh)开始前再次检查同一份 ONNX。[ATC 参数](../core/atc.py)固定 ONNX 框架编号 5、NCHW、FP32 输出和 Ascend310P1，输入形状从配置生成。双输入通过一个 `--input_shape` 参数传递。只读挂载宿主驱动库，沿用镜像入口为 ATC 子进程设置 HAL 搜索路径。产物在 `outputs/om/<版本>/<模型>/`，包括 OM、编译日志和含参数及文件摘要的 `compile.json`。

每次导出和编译独占新目录，失败保留现场。导出失败时用新版本重做，检查可只读重复执行。编译失败需保留原目录并安排新的转换版本。导出和编译清单均记录版本号。两个模型都编译完成后再进行[版本发布与复核](06_双模型版本发布.md)。真机推理验收由 RDC300I 执行。

### 6.1 TinyCD v1 导出实测

[导出记录](../evidence/tinycd_v1_export.json)确认 TinyCD 生成 1,240,984 字节的单文件 ONNX。原件、镜像 ID、接口与导出清单一致。

**归一化警告。** 本次在同一镜像中检查 Torch 2.9.0+cpu 的 `_apply_instance_norm` 和传统导出器的 `symbolic_opset9.instance_norm`。前者将 `self.training or not self.track_running_stats` 传给归一化算子，后者将这个 `use_input_stats` 标志传给训练模式检查。[TinyCD](../models/tinycd/network.py) 的 10 个 `InstanceNorm2d` 层都使用 `track_running_stats=False`，评估时仍按当前输入计算均值和方差，因此出现 `instance_norm ... train=True` 提示。网络保持评估模式。

只读解析本次模型，确认 10 个 `InstanceNormalization` 节点的通道数、缩放 1、偏置 0 和 FP32 精度下的 epsilon 1e-5 符合网络设置。两个输入均为 `[1,3,512,512]`，输出为 `[1,1,512,512]`。该图已通过静态检查与 ATC 编译。保留原有归一化行为，数值效果留给业务验收。

### 6.2 TinyCD v1 静态检查

2026-12-23 在宿主执行 `bash stages/onnx.sh check tinycd v1`，得到 `ONNX_CHECK_OK tinycd`。22:33:45 Docker 事件确认容器 `762673dbe381` 以 0 退出并销毁。[检查记录](../evidence/tinycd_v1_check.json)与 6.1 的 ONNX、导出清单及配置一致。完整图检查与形状推导通过，两期输入均连接到输出 `probability`。15 类算子合计 497 个节点，其中包括 120 个 Conv、10 个 InstanceNormalization 和 3 个 Resize。该结果只覆盖静态图。

### 6.3 TinyCD v1 编译

[编译记录](../evidence/tinycd_v1_compile.json)中两期输入共用一个参数 `--input_shape=t1:1,3,512,512;t2:1,3,512,512`。OM 为 3,458,352 字节，输入摘要与导出记录一致。

### 6.4 YOLO26s-OBB v1 导出

[导出记录](../evidence/yolo_v1_export.json)确认从指定 PT 严格加载并导出 39,108,913 字节的单文件 ONNX。历史 ONNX 仅供参考。导出保留三路一对一分支原始输出。

### 6.5 YOLO26s-OBB v1 静态检查

[静态检查记录](../evidence/yolo_v1_check.json)显示 `images` 连接到 `p3`、`p4`、`p5` 全部三路输出。顺序、形状与类型均符合配置。图中 13 类算子共 393 个节点，含 111 个 Conv、4 个 MatMul、2 个 Softmax 和 2 个 Resize。

### 6.6 YOLO26s-OBB v1 编译

[编译记录](../evidence/yolo_v1_compile.json)确认输入为 `images:1,3,1024,1024`，OM 为 21,475,331 字节，编译命令、输入摘要和配置一致。

### 如何判断编译是否成功

两次正式编译均未映射设备，每份 `atc.log` 中各有 206 行 DRV 和 1 行 ATRACE 错误，涉及设备和平台信息查询。日志末尾均记录 `ATC run success`，容器退出码为 0，OM 非空且与 `compile.json` 的大小和摘要一致。遇到类似日志时，应核对当次返回码、成功清单和对应文件，不能只凭一条日志判断。

两份 OM 均已通过[发布与独立复核](06_双模型版本发布.md)，未在本工程执行推理。
