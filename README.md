# Om_Converter · 昇腾离线模型转换

在 Atlas 200I Pro 上按需启动 ARM64 转换容器，将 TinyCD 和 YOLO26s-OBB 的原始权重分别转换为面向 Ascend 310P1 的 OM。RDC300I 负责加载 OM、运行推理和验收精度与性能。

[工程文件与功能](#宿主工程结构) · [环境搭建流程](#转换环境搭建流程) · [镜像与挂载](#镜像与挂载) · [本板复查](#本板复查) · [模型转换流程](#转换方法)

> **当前进度 · 2026-12-23**　TinyCD 和 [YOLO26s-OBB](docs/05_ONNX与ATC.md#66-yolo26s-obb-v1-编译) 的 v1 OM 均已编译，[双模型发布前检查](evidence/release_v1_check.json)通过。下一步为 6.7 写入共享目录并独立复核。尚未发布或执行 OM 推理。

## 宿主工程结构

从 [stages/check_weights.sh](stages/check_weights.sh) 运行阶段检查，修改网络看 [models/](models/)，复建镜像看 [deploy/](deploy/)。下图按用途列出仓库文件，省略空目录占位文件 `.gitkeep`。

```text
/data/Board/Om_Converter/
├── README.md                           项目导航、搭建流程与当前进度
├── AGENTS.md                           本仓库脚本说明规范
├── .gitignore                          排除权重、依赖、运行日志和生成物
├── stages/                             板端分步入口
│   ├── check_weights.sh                宿主调度容器、只读挂载、保存日志并传递退出码
│   ├── check_weights.py                5.1 列出挂载文件并静态检查两份权重
│   ├── check_networks.py               5.2 构建两个网络，严格加载并报告参数量
│   ├── onnx.sh                         宿主按模型调度导出、静态检查和接口自测
│   ├── run_onnx.py                     容器内选择导出或检查并打印结果
│   ├── atc.sh                          宿主挂载驱动库，隔离自测和正式编译目录
│   ├── run_atc.py                      容器内生成自测图或检查正式输入并编译
│   ├── release.sh                      宿主调度双模型发布、检查和日志记录
│   └── release.py                      选择核验模式并打印每份 OM 摘要
├── config/                             输入版本配置
│   ├── weights.json                    两份权重的相对路径、SHA256 和结构标记
│   └── onnx.json                       ONNX 算子集版本和有序输入输出规格
├── core/                               两个模型共用的检查与加载逻辑
│   ├── weights.py                      核对文件摘要、ZIP 存储块和 pickle 指令标记
│   ├── networks.py                     构建网络，核对状态字典并严格加载参数
│   ├── onnx_graph.py                   导出单文件图并核对清单、结构和接口
│   ├── atc.py                          生成 ATC 参数、检查 OM 并保存编译清单
│   └── release.py                      复核两条转换记录并交付新版本到 Assets
├── models/                             可编辑的网络实现
│   ├── tinycd/                         双时相变化检测
│   │   └── network.py                  共享 B4 骨干、双时相特征混合、掩膜解码
│   └── yolo/                           单时相旋转框检测
│       ├── blocks.py                   卷积、残差、特征融合与注意力模块
│       ├── network.py                  24 个顶层模块、层间连接和 OBB26 检测头
│       └── checkpoint.py               映射历史类型，核对层结构、类别和步长
├── deploy/                             离线构建、宿主调度与容器自检
│   ├── check_base.sh                   宿主选择基础检查或离线依赖检查
│   ├── check_base.py                   容器内检查 CANN、ATC 和 ONNX 静态图
│   ├── check_export_deps.py            核对 TorchVision 来源、原生扩展和导出接口
│   ├── build_image.py                  由基础归档和 wheel 构建、逐层核验镜像包
│   ├── converter_image.sh              供宿主脚本共用，校验标签对应的完整镜像 ID
│   ├── check_image.sh                  宿主启动已导入镜像，验证默认入口
│   └── entry.sh                        容器入口，支持 check、python3 和 atc
├── tests/                              宿主离线测试与容器内回归测试
│   ├── test_build_image.py             验证离线构建、归档一致性和镜像启动参数
│   ├── test_check_base.py              模拟 ATC 与 Docker，验证基础环境检查
│   ├── test_check_weights.py           验证权重标记、挂载边界、日志和失败退出码
│   ├── test_networks.py                容器内验证原件加载、B4 结构和异常拒绝
│   ├── test_onnx.py                    用无参数测试图验证导出和静态检查
│   ├── test_onnx_stage.py              模拟宿主调度，验证挂载、退出码和版本隔离
│   ├── test_atc.py                     验证自测图及模拟编译的成功和失败处理
│   └── test_release.py                 验证双模型交付、防覆盖、中断恢复及复核
├── evidence/                           纳入版本管理的实测记录
│   ├── converter_8.5.1-rc1.json        镜像 ID、归档摘要、层信息和板端自检结果
│   ├── weights_20261223.json           两份权重的摘要、结构标记和容器退出记录
│   ├── networks_20261223.json          严格加载实测、参数量和容器退出记录
│   ├── atc_smoke_20261223.json         ReLU 小图的编译参数、日志和 OM 摘要
│   ├── tinycd_v1_export.json           TinyCD v1 导出记录、摘要和归一化节点核对
│   ├── tinycd_v1_check.json            TinyCD v1 静态检查、接口和算子统计
│   ├── tinycd_v1_compile.json          TinyCD v1 编译记录、OM 摘要和设备探测诊断
│   ├── yolo_v1_export.json             YOLO v1 导出记录、原始权重和产物摘要
│   ├── yolo_v1_check.json              YOLO v1 静态检查、三路输出和算子统计
│   ├── yolo_v1_compile.json            YOLO v1 编译记录、OM 摘要和设备探测诊断
│   └── release_v1_check.json           双模型发布前检查结果及目标相对路径
├── docs/                               分步操作手册
│   ├── 00_目录说明.md                  资产路径和输入版本
│   ├── 01_基础环境.md                  4.9～4.10 基础工具、导出依赖与排错
│   ├── 02_转换镜像.md                  4.11～4.12 构建、复核、导入与自检
│   ├── 03_权重检查.md                  5.1 权重静态检查与结果判读
│   ├── 04_网络结构与加载.md            5.2 网络来源、结构差异与严格加载
│   ├── 05_ONNX与ATC.md                 5.3～5.4 工具检查及后续分模型转换命令
│   └── 06_双模型版本发布.md            5.5 转换结果核验及版本交付命令
├── releases/8.5.1-rc1/                 本地离线发布目录，不入 Git
│   ├── converter.tar                   可供 Docker 导入的完整镜像归档
│   └── image.json                      构建时生成的配套摘要与版本清单
├── logs/                               宿主按次保存检查日志，不入 Git
└── outputs/                            存放编译自测、ONNX 和 OM 产物，不入 Git
```

原始权重和离线安装包保存在与工程同级的 `/data/Board/Assets/`，见[输入版本与路径](docs/00_目录说明.md)。首次检出可在工程根目录执行 `mkdir -p outputs logs`。

## 转换环境搭建流程

本次复用已有 ARM64 基础镜像中的 CANN、Torch 和 ONNX，将验证过的 TorchVision 和三个容器脚本加入第 15 层。宿主保留板厂驱动，用 Bash 和 Docker 29.10.2 调度容器，用 Python 3.9 或更高版本的标准库打包。转换环境可单独导入，运行时无需启动 MindIE 或业务服务。

| 环节 | 本次操作 | 验证结果 |
|---|---|---|
| 准备离线输入 | 核对 `Assets/checksums.sha256`。从 `Assets/offline/mindie_3_0_0/` 取 `mindie3.0.0-arm64.docker.tar` 和 `wheels/` 中的 TorchVision 0.24.0 ARM64 包 | 已导入的基础镜像为 `tinycd-qwen3vl:mindie3.0.0-arm64`，ID 前缀 `0e7a79ee7978` |
| [4.9 基础工具](docs/01_基础环境.md) | `bash deploy/check_base.sh` 检查平台、CANN 路径、OPP、ATC 帮助和单节点 ONNX 图 | `ATC_HELP_OK`、`ONNX_CHECK_OK`、`CONVERTER_BASE_OK` |
| [4.10 导出依赖](docs/01_基础环境.md#410-导出依赖检查) | `bash deploy/check_base.sh --export-deps` 临时解压已校验的 wheel，检查原生扩展、B4 构建入口和传统 ONNX 导出接口 | `TORCHVISION_OPS_OK`、`EXPORT_DEPS_OK` |
| [4.11 离线构建](docs/02_转换镜像.md#411-离线构建与核验) | 用宿主 `deploy.build_image` 读取原始 tar，复用 14 层，追加独立转换层，生成 `converter.tar` 和 `image.json`，逐字节复核 | `CONVERTER_ARCHIVE_OK`，共 15 层 |
| [4.12 导入自检](docs/02_转换镜像.md#412-宿主导入与自检) | 首次用 `docker image load` 导入，随后运行 `bash deploy/check_image.sh` 核对完整 ID 和镜像默认入口 | `CONVERTER_IMAGE_OK`，退出码 0，临时容器已销毁 |
| [5.1 权重检查](docs/03_权重检查.md) | 只读挂载两份原件，核对 SHA256、存储块和模型标记 | `WEIGHTS_OK models=2`，退出码 0 |
| [5.2 严格加载](docs/04_网络结构与加载.md) | 用本地网络核对参数名、形状和 YOLO 层间连接，不执行前向 | 板端通过，TinyCD 279 个状态项，YOLO 792 个状态项，退出码 0 |
| [5.3 ONNX 自测](docs/05_ONNX与ATC.md#53-onnx-接口自测) | 无参数测试图验证双输入和三输出接口、摘要及异常处理 | 5 项通过，`ONNX_SELFTEST_OK` |
| [5.4 ATC 小图](docs/05_ONNX与ATC.md#54-atc-小图编译) | 编译目标为 Ascend310P1 的单节点 ReLU 图 | `ATC_SMOKE_OK`，14,802 字节，退出码 0 |
| [5.5 版本发布](docs/06_双模型版本发布.md) | 核对两个模型的转换记录，按版本交付到 Assets | 临时目录模拟发布及 v1 实际产物检查通过，待正式发布 |

### 本次排错记录

| 现场现象 | 原因与处理 |
|---|---|
| ONNX 检查通过，ATC 子进程仍以 127 退出 | `atc.bin` 缺少 `libascend_hal.so`。将宿主 `/usr/local/Ascend/driver/lib64` 只读挂载到容器同一路径，仅给 ATC 子进程前置该库路径，保留镜像内的 CANN。复测通过 |
| 基础镜像显示 TorchVision 0.16.0，试用 0.24.0 时注册 `torchvision::nms` 失败 | 临时目录限制了 `_C.so` 加载。仅在 4.10 为私有 `/tmp` 允许执行，保留 `nosuid,nodev` 和 256 MiB 上限。独立镜像直接从 `vendor/` 加载核验过的 0.24.0 |
| 未安装 `onnxscript` 和 `onnx-ir` | 无参数测试图已用传统导出接口通过自测。当前导出显式指定 `dynamo=False`，两套模型的实际导出与编译仍需验证 |

## 镜像与挂载

**已验证镜像**　`om-converter:8.5.1-rc1` · `linux/arm64` · CANN 8.5.1 · Python 3.11.6 · Torch 2.9.0+cpu · TorchVision 0.24.0 · ONNX 1.21.0。

```text
/opt/om_converter/                      容器工作目录
├── deploy/                             第 15 层固化的入口与自检程序
│   ├── entry.sh
│   ├── check_base.py
│   └── check_export_deps.py
├── vendor/                             第 15 层固化的 TorchVision 及配套动态库
├── config/                             只读挂载权重版本配置
├── core/                               只读挂载本阶段使用的公共模块
├── stages/                             只读挂载本阶段的 Python 入口
└── models/                             严格加载和导出时只读挂载网络实现

/weights/                               检查或导出时只读挂载所需原件
/artifact/                              导出写入，检查和编译只读挂载
/output/                                ATC 独立编译目录，挂载到宿主 outputs/
```

开发时修改网络和阶段代码后，下次启动即可读取。不要把整个仓库挂到 `/opt/om_converter`，以免遮住镜像入口和依赖。修改固化脚本或依赖时需发布新镜像版本并同步更新[镜像 ID 校验](deploy/converter_image.sh)。

完整离线包约 **6.23 GiB**。板端 Docker 已有相同基础层，导入后共享约 19.04 GB，独占约 **7.823 MB**。共享空间和独占空间均由 `docker system df -v` 统计，离线包另占宿主磁盘。详见[镜像实测记录](evidence/converter_8.5.1-rc1.json)。

## 本板复查

**当前下一步 · 6.7**　已得到 `RELEASE_CHECK_OK v1`。以下命令由用户在宿主执行，先将两份 OM 和发布清单写入 `/data/Board/Assets/models/`，成功后独立复核。预期出现 `RELEASE_PUBLISH_OK v1`、`RELEASE_VERIFY_OK v1` 且退出码为 0。若已发布，仅运行 [verify](docs/06_双模型版本发布.md#独立复核)。

```bash
cd /data/Board/Om_Converter
bash stages/release.sh publish v1 && bash stages/release.sh verify v1
printf 'exit=%s\n' "$?"
```

<details>
<summary>已通过的环境与工具检查，按需复查</summary>


```bash
cd /data/Board/Om_Converter

# 4.12 复查已导入镜像的默认入口
bash deploy/check_image.sh

# 5.1 仅检查权重文件，结果见 evidence/weights_20261223.json
bash stages/check_weights.sh

# 5.2 严格加载，预期 NETWORKS_OK models=2 strict=1 forward=0
bash stages/check_weights.sh --networks

# 5.3 ONNX 接口自测，预期 ONNX_SELFTEST_OK
bash stages/onnx.sh selftest

# 5.4 编译独立小图，预期 ATC_SMOKE_OK smoke
bash stages/atc.sh smoke
printf 'exit=%s\n' "$?"
```

</details>

<details>
<summary>首次离线构建、复核与导入命令</summary>

在宿主工程根目录操作。准备好同版本源码、基础 tar 和 wheel 后，仅在目标版本目录不存在时执行 `build`。已有归档可直接执行 `verify`，核验通过后再检查本地标签。

```bash
cd /data/Board/Om_Converter
# 首次构建，拒绝覆盖已有版本
python3 -B -m deploy.build_image build 8.5.1-rc1
# 用相同输入复核已有归档和清单
python3 -B -m deploy.build_image verify 8.5.1-rc1
docker image ls --no-trunc om-converter:8.5.1-rc1
```

将本地 ID 与[镜像记录](evidence/converter_8.5.1-rc1.json)中的 `image` 字段比对。同名同 ID 可跳过导入，同名不同 ID 时先保留现场并核对版本。仅在标签缺失且归档已验证时执行以下命令。

```bash
docker image load -i releases/8.5.1-rc1/converter.tar
bash deploy/check_image.sh
```

</details>

## 转换方法

TinyCD 使用双输入和单通道变化概率输出，YOLO 使用单输入和三路旋转框检测输出。两个模型共用[导出、静态检查和 ATC 编译入口](docs/05_ONNX与ATC.md#第-6-阶段按模型转换)，并通过[双模型发布工具](docs/06_双模型版本发布.md)交付。历史 YOLO ONNX 仅供参考。

```mermaid
flowchart TB
    T["TinyCD · PTH"] --> T1["严格加载 TinyCD"] --> A["双输入 ONNX"]
    Y["YOLO26s-OBB · PT"] --> Y1["严格加载 YOLO"] --> B["多输出 ONNX"]
    A --> C["分模型检查图结构和输入输出规格"]
    B --> C
    C --> D["ATC 分别编译 · CANN 8.5.1"]
    D --> E["按版本交付两份 OM、参数与摘要"]
    E --> F["RDC300I · 完整 NPU 流水线验收"]
```
