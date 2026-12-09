# TFM

面向表格基础模型（Tabular Foundation Models）的单人推理优化研究项目。

先建立真实模型的推理基线与性能分析，再根据测量结果开展缓存、内存布局、执行调度或算子优化；后续按需扩展训练与蒸馏研究。

## 项目状态

已完成最小可运行底座和 TabICLv2 + BeyondArena 单任务严格基线，见 [实施与基线报告](reports/bootstrap-baseline.md)。5 个模型家族的权重与三套完整基准已下载，见 [资源准备报告](reports/resources.md)。主环境已升级为 Python 3.12、PyTorch 2.14.1+cu130，五模型分类与回归适配已通过初步真实任务验证；历史基线仍保留原环境记录。通用效果评测通过 `tfm-evaluate` 调用，局部与全量共用入口、配置和运行目录，见 [运行说明](docs/development.md#通用效果评测)。

- Python 环境与依赖：uv，依赖定义与锁文件均提交。
- 代码版本管理：Git 与 GitHub，日常在 main 推进，关键基线打 tag。
- 存储：NVMe 保存环境、编译缓存和临时文件；数据盘保存数据、权重和实验产物。
- 验证：算子数值、模型预测与任务指标、端到端性能分层验证。

## 架构与后续工作

完整规划见 [单人项目架构 v0.2](docs/architecture.md)。文档中的目录和命令描述目标约定，后续随最小可运行实验逐步落实。

代理工作约定见 [AGENTS.md](AGENTS.md)。训练、蒸馏及其他模型适配按需添加。
日常操作与故障处理见 [本机开发与运行](docs/development.md)。

外部源码放在 Git 忽略的 external/，来源、commit 与 reference/editable 模式见 [仓库配置](configs/repositories.yaml)。Kumo 和 LimiX 通过 uv 固定 Git commit 安装，external 源码用于参考。

## 本机初始化

先安装 uv（本次部署版本为 0.13.13），使用以下标准库脚本建立存储与路径配置。环境和缓存默认放在 /nvme/<当前用户>；data、models、outputs 默认是当前项目内的实体目录，也可通过参数覆盖资源根目录。

```bash
python3 scripts/bootstrap.py
source .env
uv sync --locked
uv run --locked pre-commit install
```

脚本不会覆盖不同内容的 .env，也不会替换已有目录。data、models、outputs 由 Git 忽略，资源通过配置或项目内默认路径访问。每个新 shell 运行 uv 前都需 source .env。

## 首个真实数据切片

准备命令默认展示下载清单，显式 --execute 后才下载。模型和基准的 revision 固定在 configs/resources.yaml。

```bash
source .env
uv run --locked tfm-prepare models tabicl --execute
uv run --locked tfm-prepare datasets beyondarena --task blood_transfusion --execute
uv run --locked tfm-prepare catalog
# 先检查 GPU 占用，选择空闲卡；这里的 0 只是示例。
export CUDA_VISIBLE_DEVICES=0
uv run --locked tfm-benchmark --profile
```

默认探索模式保存代码补丁和必要未跟踪源码。正式基线先提交代码，再加 --strict；--no-track 仅用于无产物调试，不能与 --strict 或 --profile 组合。完整结果位于 outputs/<sweep_id>/<run_id>。尚无内部计时探针的阶段记录 null，fit 暂含 checkpoint 加载，profiling 与正常延迟采集分开。

## 本地验证

```bash
source .env
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

## 文件管理

仓库保存代码、实验配置、环境锁文件、文档及筛选后的结果摘要。数据集、权重和完整实验产物分别放在项目内 data/、models/、outputs/ 实体目录，均由 Git 忽略；环境和缓存位于 NVMe。本机 .env 不提交。
