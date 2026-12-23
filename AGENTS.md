# Om_Converter 脚本规范

新增或修改脚本时，开头第一句用中文写清脚本的主要作用，让读者知道它处理什么、执行后能得到什么。涉及宿主机与容器分工时写明运行位置。按需补充不同模式、输出位置和设备占用等影响。

Shell 在 shebang 后紧接中文注释，Python 在导入前使用模块文档字符串。用途变化时同步更新说明。示例见 [权重检查入口](stages/check_weights.sh) 和 [网络加载检查](stages/check_networks.py)。
