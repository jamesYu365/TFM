# 项目底座与首个严格推理基线

日期：2026-12-09，Asia/Shanghai。

## 实施状态

- 已建立根目录 AGENTS.md、uv 项目和锁文件、NVMe/数据盘分层。最初使用资源软链接，后按单人项目需求将 data、models、outputs 改为项目内实体目录，历史基线测量记录保持原样。
- 本地 Ruff、格式检查、pre-commit 大文件检查通过；14 项测试通过。
- 正式 uv 环境安装完成，Blackwell GPU 小矩阵检查通过。
- 5 个模型家族的资源 revision 已固定；当前实际下载并运行的是 TabICL。
- TabArena 套件 457 的 51 个任务列表已验证；BeyondArena 首个真实任务已准备；TALENT 下载计划已验证，组装器通过本地测试。

## 环境

| 项目 | 实际值 |
| --- | --- |
| Python / uv | 3.12.3 / 0.13.13 |
| PyTorch / CUDA runtime | 2.7.1+cu128 / 12.8 |
| TabICL / Triton | 2.2.1 / 3.3.1 |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition，GPU 0 |
| NVIDIA 驱动 | 580.196.07 |
| 本机 nvcc / g++ | CUDA Toolkit 13.0 / GCC 13.3.0 |

推理环境已验证。本机 Toolkit 13.0 与 Torch runtime 12.8 分别记录；后续编译自定义 CUDA 扩展前需要匹配工具链或使用独立环境，当前结果不作为扩展编译兼容性的证明。

## 正式基线

源码提交：[8d29508](https://github.com/jamesYu365/TFM/commit/8d29508fab82e5adb45da70b23a531cc9e221e5e)。

运行：baseline-tabicl-v2-001/20261209-122432_e6182d26。
该运行使用 --strict，metadata 中工作区状态为空，status 为 completed。完整产物位于 TFM_OUTPUT_DIR 下对应目录。

任务为 BeyondArena blood_transfusion，官方 repeat 0 / fold 0；训练形状 498×4，查询形状 250×4。TabICLv2 分类 checkpoint、8 个 ensemble、FP32、TF32 关闭、AMP 关闭、FA3 关闭、KV cache 关闭、Torch 线程数 4。重复使用同一查询表，预热 3 次后记录 20 次独立同步 wall-clock 测量。Profiler 另采一次，不计入延迟数组。

| 指标 | 结果 |
| --- | ---: |
| 上下文准备（含权重加载） | 470.09 ms |
| 首次完整预测 | 389.56 ms |
| 稳定预测中位耗时 | 51.32 ms / 250 行 |
| 稳定预测 p95 | 51.98 ms |
| 查询吞吐量 | 4,871 行/s |
| 稳定预测峰值 allocated | 248.29 MiB |
| 稳定预测峰值 reserved | 286.00 MiB |
| Accuracy | 0.792 |
| AUROC | 0.786184 |
| Log Loss | 0.454405 |

与此前同配置探索运行的最大概率绝对差为 4.77e-7，任务指标一致。这是重复运行检查，尚不构成优化前后效果对比。

## 产物与可追溯信息

运行目录包含 config.yaml、metadata.json、metrics.json、timings.json（20 次原始测量）、predictions.npy、Chrome trace 和算子表。Trace 约 7.8 MB，保留在数据盘。

- checkpoint SHA256：bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0。
- 数据表 SHA256：3c6b662f1c9d29395ff3315eabd66447141b483d2690f36099933edb657c9b22。
- uv.lock SHA256：7fd0e6e9d48a7663250b63148b1a301ede8b5d553dca6cbdf419d99a6addadba。

内部 preprocess、H2D、forward、D2H、postprocess 暂未单独插桩，timings 中保留 null。算子表包含嵌套主机算子和设备事件，百分比不能跨这些层级直接加总；进一步分析应结合 trace 时间轴并区分主机算子与 GPU kernel。

本结果仅用于证明单模型、单任务的工程链路成立。后续按配置准备 tier0 候选表，扩展分类/回归验证与计算形状，再选择实际瓶颈开展优化。三套完整基准及另外四个模型的推理适配仍按垂直切片逐项接入。

## 安装记录

安装期间遇到本地代理失效和大型响应截断。CUDA wheel 按锁文件 URL 分段续传并完成 SHA256 校验，再通过 uv 安装；最终 uv sync --locked 成功。本次未修改系统代理设置。已安装环境与已准备资源可用于离线基线；后续联网下载需保证配置的代理或目标站点直连可用。
