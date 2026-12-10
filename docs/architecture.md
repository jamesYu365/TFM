# TFM 单人研究项目架构 v0.2

更新日期：2026-12-09。本文是目标架构与后续实施约定，未标记为已验证的内容均不代表已经落地。

## 1. 定位与工作方式

这是单人研究项目，使用 uv 管理 Python 依赖，GitHub 托管代码。近期目标是跑通真实 TFM 的推理基线、定位性能瓶颈并验证优化；后续支持算子开发、微调、训练和蒸馏。

保留冷热存储分层、环境隔离、薄模型适配层以及正确性与性能验证。日常直接在 main 推进，有意义的改动提交，关键基线打 tag；高风险重构再开临时分支。初期不设置 PR 审批、GitHub Actions、手工逐数据集清单或独立实验管理服务。

以半天左右的最小底座为起点，尽早完成“一个真实模型 → 一个真实数据集 → 一次预测 → 一份 profiling 结果”的垂直切片。根据实际数据流补充模块，不把基础设施全部完成作为接入模型的前提。

## 2. 最小目录与模块职责

```text
TFM/
├── README.md
├── AGENTS.md                      # 代理工作边界与验证约定
├── pyproject.toml                 # 项目依赖、工具配置与构建配置
├── uv.lock                        # 提交 Git
├── .python-version                # 选定并验证的 Python 版本
├── .env.example                   # 路径环境变量示例，提交 Git
├── .env                           # 本机 shell 环境配置，忽略
├── .gitignore
├── .pre-commit-config.yaml         # 本地 Ruff 与大文件检查
├── configs/experiments/            # 每个实验一份完整 YAML
├── configs/repositories.yaml       # 外部仓库地址、固定 commit 与用途
├── src/tfm/
│   ├── paths.py                   # 统一路径解析
│   ├── data/                      # 加载、划分、预处理
│   ├── models/                    # TabICL / TabPFN 薄适配层
│   ├── inference/                 # 实测需要的执行策略
│   ├── evaluation/                # 数值、任务与性能评价
│   └── tracking/                  # 运行目录、元数据与代码快照
├── scripts/                       # 数据准备、运行和结果汇总入口
├── tests/                         # 有针对性的正确性验证
├── notebooks/                     # 探索与分析
├── docs/architecture.md
├── reports/                       # 筛选后的指标、图表与结论
├── environments/                  # 有依赖冲突时才创建
│   └── <backend>/                 # 独立 pyproject.toml 与 uv.lock
├── external/                      # 开源源码克隆，独立 .git，主仓库忽略
├── data/                          # 项目内实体目录，忽略
├── models/                        # 项目内实体目录，忽略
└── outputs/                       # 项目内实体目录，忽略
```

目录按需创建，开始时不要求全部存在。训练或蒸馏开始后增加 `src/tfm/training/`；确定需要专用算子后增加 `src/tfm/kernels/`。不提前引入插件系统、通用训练框架或多层配置继承。

模型适配层统一加载、上下文准备、概率预测与配置记录入口，保留模型特有配置。性能分析需要进入内部阶段时允许模型专用探针，不强求所有模型具备完全相同的阶段接口。评测阶段显式调用 predict_proba，避免重复预测。

脚本保持薄入口；成熟逻辑放入 src，notebook 负责探索和展示。外部模型优先使用固定版本的包；必须改源码时才维护固定 commit 的源码副本或 fork，并记录补丁。

为阅读、复现或修改而下载的外部仓库放在项目内 external/<仓库名>，保留其 .git，由主仓库忽略。configs/repositories.yaml 使用 path、upstream_url、fork_url、rev、mode、purpose 字段；editable 接入另需 package 字段供安装来源校验。不直接复制上游源码进 src/tfm。需要保留修改时在外部仓库建分支或维护 fork；主项目适配代码仍放 src/tfm。

源码克隆与安装的依赖分开管理：reference 只用于查阅或独立参考，不作为本地依赖加入主项目；无需修改的未发布包可直接用固定 commit 的 Git 依赖，不必额外克隆。editable 则显式在 tool.uv.sources 配置本地 path 与 editable=true，更新锁文件并同步环境，替换原安装来源。禁止临时修改 PYTHONPATH/sys.path 来替换包。

新机器先用 scripts/sync_external.py 拉取配置中的源码，再 uv sync。脚本默认展示计划，--execute 才拉取；已有同 commit 的源码保留修改和分支，遇到不同 HEAD 或不符的来源则停止，不自动 reset/clean。仅初次检出固定 commit 时采用 detached HEAD，需要修改时先建本地分支。

tracking 根据实际导入模块路径识别 external 源码，不主动导入或检查未使用的参考仓库。已加载源码必须同时匹配配置中的 editable 模式、pyproject 的本地源和已安装包的 editable 元数据，防止导入串台。探索快照记录外部 HEAD、Git 状态、二进制兼容补丁及必要未跟踪源码；严格模式要求外部工作区干净且 HEAD 等于配置 rev。模型构造、fit、首次预测和预热后的检查位于计时窗口外；运行结束再次检查懒加载模块。

外部正式修改用于 --strict 基线前，需自行提交并推送到个人 Fork，更新 fork_url/rev 并提交主项目配置。主仓库不会备份 external 内的分支。当前运行检查不自动创建 Fork、推送或联网验证远端可达性；元数据明确记录 remote_verification=not_checked，远端备份由上述操作保证。

## 3. 存储与路径

| 内容 | 当前服务器建议路径 | 保留方式 |
| --- | --- | --- |
| 项目代码 | `/data/yubin/projects/TFM` | GitHub 同步 |
| 主环境 | `/nvme/yubin/envs/tfm` | 可重建 |
| uv 缓存与 Python | `/nvme/yubin/uv/{cache,python}` | 可重建 |
| 编译缓存与临时文件 | `/nvme/yubin/scratch/TFM` | 可清理 |
| 数据 | `/data/yubin/projects/TFM/data` | 长期保存 |
| 预训练模型 | `/data/yubin/projects/TFM/models` | 按版本保存 |
| 实验产物 | `/data/yubin/projects/TFM/outputs` | 分级保留 |

data、models、outputs 直接位于项目内，是实体目录，并由 Git 忽略。资源可通过项目相对路径访问，环境变量用于覆盖默认位置。清理缓存前确认没有任务正在使用；完整资源和结果需要另行备份，GitHub 只备份已提交内容。

该单人项目没有跨项目共享资源的需求，直接放在项目内更便于定位和搬迁。NVMe 继续承担环境与临时缓存，不为资源目录增加软链接。

本机 `.env` 使用可信 shell 配置格式，示例：

```bash
export UV_PROJECT_ENVIRONMENT=/nvme/yubin/envs/tfm
export UV_CACHE_DIR=/nvme/yubin/uv/cache
export UV_PYTHON_INSTALL_DIR=/nvme/yubin/uv/python
export TFM_DATA_DIR=/data/yubin/projects/TFM/data
export TFM_MODEL_DIR=/data/yubin/projects/TFM/models
export TFM_OUTPUT_DIR=/data/yubin/projects/TFM/outputs
export TFM_SCRATCH_DIR=/nvme/yubin/scratch/TFM
export TMPDIR=/nvme/yubin/scratch/TFM/tmp
export TORCH_EXTENSIONS_DIR=/nvme/yubin/scratch/TFM/torch-2.14.1-cu130/torch-extensions
export TRITON_CACHE_DIR=/nvme/yubin/scratch/TFM/torch-2.14.1-cu130/triton
export TORCHINDUCTOR_CACHE_DIR=/nvme/yubin/scratch/TFM/torch-2.14.1-cu130/inductor
```

这些目录应先创建，再加载配置：

```bash
source .env
uv sync --locked
uv run --locked <运行入口>
```

`.env` 文件存在并不会自动影响当前 shell。供 uv 选择环境的变量必须在 uv 启动前导出；单纯在 Python 程序中加载 dotenv 已经太晚。也可使用 direnv，但不是必需依赖，项目级变量不要全局应用到所有仓库。

`paths.py` 优先读取 TFM_* 环境变量，缺省时回退到项目根目录下对应路径，不依赖当前工作目录。启动时记录解析后的绝对路径，并检查输入资源是否存在。

## 4. uv 环境与编译依赖

主项目保留一套 pyproject.toml、uv.lock 和 Python 版本约定。通过 uv add/remove 修改依赖，常规运行使用锁文件；依赖升级与具体性能优化分开提交。主环境不借用其他项目的 site-packages。

明确固定 PyTorch 的 CUDA wheel 来源与版本，验证 Blackwell 硬件兼容性。驱动、wheel 内 CUDA runtime 和本机用于编译扩展的 CUDA Toolkit 分别记录，不能从 nvidia-smi 显示值推断全部工具链。同时记录 uv、Python、Torch、Triton、编译器和必要的构建参数。

存在 Torch、CUDA 扩展或后端依赖冲突时，在 environments/<backend>/ 建立独立 uv 项目、锁文件和专用 NVMe 环境。进入该项目前覆盖 UV_PROJECT_ENVIRONMENT，不能继承主项目环境路径。编译缓存按环境与构建配置区分；变更工具链后确认是否需要重新编译。

纯 Python 外部源码可在多个环境间共享；含 C++/CUDA 扩展时不在共享 external 源码树执行 --inplace，避免遗留 .so 被其他环境导入。将构建和 Torch/Triton/Inductor 缓存放入各环境专用目录；后端不能指定独立构建输出时，为该环境建立独立源码 checkout，不共享原地产物。

GPU 扩展缺失构建期 torch 时，先考虑声明额外构建依赖并与运行期版本匹配；只有必要时才对具体包关闭构建隔离，不能全局关闭。支持静态元数据的包可采用以下模式：

```toml
# 仅为后续接入扩展时的示例，不代表现在需要安装 flash-attn。
[tool.uv.extra-build-dependencies]
flash-attn = [{ requirement = "torch", match-runtime = true }]
```

不适用时再考虑 `[tool.uv] no-build-isolation-package = ["具体包名"]`，并显式声明所需构建依赖及验证安装顺序。动态元数据、编译参数和工具链兼容性仍需逐包验证。

以上配置依据 [uv 项目配置](https://docs.astral.sh/uv/concepts/projects/config/) 和 [PyTorch 集成指南](https://docs.astral.sh/uv/guides/integration/pytorch/)。环境构建以实际验证结果为准。

## 5. 数据、模型与实验配置

本次目标扩展为 TabICLv2、Causilo 1.5、Kumo-Tabular、TabPFN-3.5、LimiX-2 与 TALENT、TabArena、BeyondArena。固定资源来源集中放在单个 configs/resources.yaml，实验参数仍使用 configs/experiments 中的完整文件。接入顺序、下载边界和评测分级见 [模型与公开基准](models-and-data.md)，模型资源声明与可运行适配层分开标记。

早期每个实验使用一份可直接阅读的 YAML，不拆成多级配置。记录模型来源、数据标识、划分、推理参数、测量参数和随机种子。运行时保存应用命令行覆盖后的最终配置。

局部与全量效果评测共用 configs/experiments/tiers.yaml、tfm-evaluate 和 outputs/evaluation。
默认续跑同一 run，不为 smoke 或每个模型任务建立专用目录；results.jsonl 顺序追加完整结果，
summary.csv 可重建。运行历史与新任务范围保存在 metadata.json，原始结果不覆盖。
任务按源码、锁文件、资源版本及参数指纹复用，软件或配置改变后重新计算。每张 GPU
最多四个常驻工作进程，让独立任务的 CPU 准备和 GPU 推理重叠；单进程内部顺序执行，
同模型多折优先连续调度。复用冻结权重和有界原始表缓存，每折重新准备上下文。
按历史显存峰值选择 1/2/4 个进程；并行任务 OOM 时排空同卡任务，释放缓存后
单进程重试，该组合后续使用单进程，切换到其他组合可恢复并行。一个协调进程收集结果，
共享设备时在同卡本项目进程停止后统一按剩余显存分配预算，扣除 4 GiB 余量后只分摊一次。
单进程每个任务开始前按实时空闲显存加自身已保留显存、减去 4 GiB 余量刷新总额度，
不再受启动时的旧预算限制。多进程保留协调器分配的份额，并按实时可用量收紧，避免抢占同伴
尚未使用的预算；不会对剩余显存再次除以进程数。
LimiX 当前每卡单进程、四卡并行；其他模型仍按峰值选择 1/2/4 个进程。
效果评测默认 timeout_seconds=null，不自动截断慢任务。数值对照通过后可显式复用旧执行的成功结果，保留原来源。

模型配置固定 repo_id、具体 revision commit 和 checkpoint 文件名。实际下载程序必须使用该 revision；模型适配层支持本地 checkpoint 时，由准备步骤先下载，再显式传入路径。已有本地文件至少记录来源与文件校验值，来源不明时不能声称已固定上游版本。

数据通过准备脚本固定来源与版本，例如 OpenML data_id、数据版本及任务划分标识。保留划分索引或种子与生成方法。下载完成时校验一次；评测不重复扫描数据/权重计算哈希，不重新比对压缩包，也不强制独立资源审计。来源、路径与已有收据摘要仅用于记录。必要的输入/输出正确性检查保留。无需手写每张表的独立清单，但来源变更时要更新配置或脚本。

数据目录按需包含 raw、processed、splits；原始文件不覆盖，预处理状态随实验保存。下游准确率评测中，预处理只在训练集上拟合。

训练 checkpoint 保存在产生它的实验目录，记录原始预训练 checkpoint、训练配置、优化器及恢复状态，不与上游权重混放。

## 6. sweep 与运行产物

性能形状至少覆盖四个轴：N_train × N_test × F × N_ensemble。优先选少量代表点，再围绕瓶颈扩展，避免直接启动完整笛卡尔积。

使用两级目录，单次运行也放入一个单点 sweep：

```text
outputs/<sweep_id>/
├── sweep.yaml                    # 测量网格与公共设置
├── summary.jsonl                 # 每次尝试的状态与关键指标
└── <run_id>/
    ├── config.yaml               # 最终生效配置
    ├── metadata.json             # 代码、环境、硬件、资源版本
    ├── metrics.json
    ├── timings.json              # 原始测量数组、单位与测量口径
    ├── logs/
    ├── code_snapshot/            # 有修改时保存
    ├── profiles/                 # 启用 profiling 时保存
    ├── predictions/              # 数值对比需要时保存
    └── checkpoints/              # 训练时保存
```

sweep_id 使用时间与实验名，run_id 使用配置短标识和唯一后缀。重跑生成新尝试，不覆盖旧结果。失败与 OOM 也记录状态，不能静默丢弃。

初期 summary.jsonl 由主进程顺序追加；并行后由一个协调进程写入，或收集各 run 的结果后统一汇总，避免多进程同时写文件。每个 run 的结果文件是事实来源，汇总表可以重建。Parquet 作为后续分析导出格式，初期不实现原地追加。

## 7. TFM 性能测量协议

分别报告一次性批量预测和固定 context 的重复预测。固定权重、输入、预处理、精度、ensemble、attention 语义及缓存策略，显式区分 context 准备成本与后续 query 成本。

第一轮至少保留以下计时字段：

| 字段 | 口径 |
| --- | --- |
| model_load_ms | 权重加载与设备初始化范围单独说明 |
| context_prepare_ms | fit、上下文预处理与缓存构建，记录具体包含项 |
| first_predict_ms | 首次完整预测，注明是否包含 JIT 编译 |
| predict_e2e_ms | 从输入表格到最终输出的同步 wall-clock 原始数组 |
| preprocess_ms | query 特征变换、编码和置换构建 |
| h2d_transfer_ms | 主机到设备的数据搬运 |
| forward_ms | 模型骨干执行 |
| d2h_transfer_ms | 输出返回主机的数据搬运 |
| postprocess_ms | ensemble 聚合、标签映射和输出处理 |

分阶段字段来自真实边界探针；暂时无法分离的阶段填写 null 并说明，不能填 0。聚合若在设备上执行，标明其位置，不能同时计入 forward 和 postprocess。

端到端时间使用计时前后设备同步的主机时钟；可独立界定的设备阶段使用 CUDA events 或 profiler。逐阶段同步会改变执行行为，诊断测量与正式端到端测量分开。异步重叠或不同测量批次下，各阶段时间不保证相加等于端到端时间。

Profiler 单独采集，不把 profiling 开销混入延迟结果。记录预热次数、重复次数、同步方法、CPU 线程数、query 内容及其是否在重复间变化。缓存、编译和初始化的“冷”指什么必须明确；需要对比启动成本时以新进程和受控缓存状态测量，不能直接使用固定顺序的单次 fit 时间估算可靠回本点。

原始时间数组用于计算中位数、分位数和波动；小样本 p95 只作为描述性统计。重要对比多次重复并交替顺序，记录 GPU 型号、卡号、共享负载与显存状态。设备占用百分比只是辅助指标，不能直接解释为 SM 或 Tensor Core 的计算利用效率。

显存区分 resident、peak allocated、peak reserved，注明测量窗口；缓存优化需要同时报告缓存构建成本、常驻显存与稳定预测收益。吞吐量说明 query 行数和并发口径，训练 context 行数不计入每秒预测行数。

## 8. 正确性与可复现模式

优化按实际改动验证三层：算子与参考实现数值对齐；模型输出概率和真实标签指标一致性；端到端延迟、吞吐或显存收益。容差在正式比较前按 dtype 和任务约定，保留最大概率误差、类别一致率及 AUROC / Log Loss 等任务指标。

只改缓存或执行调度时，直接验证完整模型；开发算子时再增加算子层测试。硬件调度与浮点归约顺序变化不保证逐位一致。数据、mask、随机状态、精度或 ensemble 配置变化不能直接归因为算子优化收益。

### 探索模式（默认）

允许脏工作区。记录 HEAD、Git 状态、最终配置和环境。用相对 HEAD 的二进制兼容补丁保存全部已跟踪修改，覆盖已暂存与未暂存内容；仅使用默认 git diff 会遗漏暂存区。

另外列出未跟踪且未忽略的源码与配置，保存必要文件及校验值。补丁不能包含这些文件，因此只保存 uncommitted.patch 不足以还原运行代码。排除数据、输出、环境和密钥；外部可编辑依赖或 fork 另行记录 commit 与修改状态。

快照应在运行前完成，运行期间不修改同一份代码；高频修改时使用独立进程与明确的源码快照。无法采集 Git 元数据时明确标记 unversioned，不能伪装成完整可复现记录。

### 基线模式（--strict）

要求存在可读取的 Git HEAD、已跟踪文件无修改、无未跟踪且未忽略的源码或配置，并使用有效锁文件与可追溯数据和权重。检查实际使用的独立后端源码及其锁文件。干净工作区是必要条件，不能替代工具链和资源版本记录。

### 临时模式（--no-track）

只用于快速调试，可输出到终端而不建立正式 run 目录。与 --strict 互斥，此类测量不作为正式基线或报告数据。

## 9. GitHub 与本地检查

提交源码、完整实验配置、准备脚本、uv.lock、文档和筛选后的 reports。忽略环境、data、models、outputs、编译缓存与 .env。Notebook 清理大块输出。

仅配置本地 pre-commit：固定版本的 Ruff 检查及格式化；check-added-large-files 默认阈值 10240 KiB。它针对新增大文件，不替代提交前检查和忽略规则。初期不启用 LFS，也不把 GitHub 作为模型或数据备份。

日常 main 提交，重要基线打 tag，例如 baseline-tabicl-v2-001。探索实验可不立即提交，但正式报告使用 --strict 的记录；报告引用 run_id、sweep_id、commit 和环境版本。出现值得保留的高风险实现再使用临时分支。

## 10. 推进顺序与当前状态

最小底座与真实模型切片已经完成。下一步根据 TabICL 的实际 profiling 选择一个优化点，保持输入、官方划分和精度口径一致。训练框架、多后端自动调度和复杂任务调度按实际需求增加。

2026-12-09 已实现 AGENTS.md、uv 项目与锁文件、路径初始化、资源准备入口、五模型薄适配层和通用评测队列。data/models/outputs 均为项目内实体目录。5 个模型家族及三套完整基准已准备，见 [资源报告](../reports/resources.md)。主环境升级到 PyTorch 2.14.1+cu130，已完成五模型、8 个任务的 40 项严格效果评测，见 [评测报告](../reports/evaluation.md)。早期 GPU smoke test 和 TabICL 单任务性能基线见 [实施报告](../reports/bootstrap-baseline.md)。GitHub 仓库为 [jamesYu365/TFM](https://github.com/jamesYu365/TFM)。完整基准扩展及推理优化按后续研究需要推进。
