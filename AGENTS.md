# TFM 项目工作约定

这是单人 TFM 推理优化研究项目。用户的明确指令优先；完整设计见
[docs/architecture.md](docs/architecture.md)。保持实现小而直接，先跑通真实模型，按需求扩展。

## 环境与文件

- 使用 uv；pyproject.toml 与 uv.lock 一起维护。日常使用 `source .env` 后的
  `uv sync --locked`、`uv run --locked ...`。未加载环境变量前不要创建项目环境。
- 环境、Python、下载与编译缓存位于 NVMe；数据、权重和实验产物位于数据盘。
  `.env` 是本机可信 shell 配置，不提交。`.env.example` 是模板。
- 资源默认直接放在项目内 data/、models/、outputs/ 实体目录，由 Git 忽略；不要为这些
  目录额外建立软链接。路径变量仅用于覆盖默认位置。
- 外部代码克隆到 external/<仓库名>，保留独立 .git，主仓库忽略 external；来源、固定
  commit、reference/editable 模式与用途记录在 configs/repositories.yaml。安装依赖通过
  uv 与锁文件管理，禁止用 PYTHONPATH/sys.path 切换来源。新机器先运行 sync_external
  再 uv sync。tracking 只检查实际导入的外部源码，并保存其 Git 状态、补丁和未跟踪源码。
- 外部修改用于正式基线时，先提交并推送个人 Fork，更新配置 rev/fork_url；主仓库不备份
  外部提交。含 C++/CUDA 扩展的共享源码树禁止 --inplace，构建缓存按环境和工具链隔离。
- Hub 资源优先使用用户选择的 HF 镜像，保持固定 revision 和上游内容校验；限制总并发，
  缓存不可变元数据，遇到 429 要遵守退避要求。数据下载可以并行，不代表授权使用子代理。
- 不借用其他项目 site-packages，不混用 Conda/pip 修改主环境。依赖冲突后端使用独立
  uv 项目、锁文件和环境路径，不复用主环境的 UV_PROJECT_ENVIRONMENT。
  多个 Git worktree 也使用各自环境路径，避免 editable 安装指向另一个 checkout。
- 不上传数据、权重、完整 profiler trace、环境或服务器指南。不要自动删除或覆盖已有资源。
- 目录按需创建。暂不添加云端 CI、PR 审批、多层配置继承或未使用的框架。
- 尽量复用目录、配置与入口。局部和全量效果评测共用 outputs/evaluation，并优先续跑同一
  run；不为 smoke 单建工程或逐任务目录。成功结果按代码、环境及任务指纹复用，不覆盖旧记录。
- 全量评测默认每卡常驻工作进程，复用冻结权重及有界原始表缓存，每折重建上下文；执行优化
  需先做跨折预测对照，确认没有状态残留。显式复用旧执行结果时保留原始 execution 来源。

## 研究与验证

- 模型经薄适配层调用；脚本只提供入口，成熟逻辑进入 src/tfm。
- 实验用 configs/experiments 中的完整配置；固定 checkpoint revision、数据划分、种子、
  精度、ensemble 与 attention 语义。优化收益必须有实际测量依据。
- 输出位于 outputs/<sweep_id>/<run_id>，保留原始计时数组、最终配置、代码与环境元数据。
- 分离首次预测、稳定预测、上下文准备和 profiler。CUDA 端到端计时明确同步，阶段无法
  单独测量时记录 null，不能用 0 伪装已测量，也不假设阶段时间之和等于端到端时间。
- 验证与改动匹配：算子数值、模型概率及下游指标、端到端性能。GPU 按当前剩余显存调度，
  允许与其他任务共享设备；显式选择 GPU，设置本项目进程显存上限，避免显存溢出。
- 校验保持精简：数据/权重下载后校验一次；评测直接使用已准备文件，不反复扫描 SHA256、
  比对压缩包或强制全资源审计。保留来源版本记录和预测形状、有限值、官方划分等基本正确性检查。
- 探索允许脏工作区，保存 tracked diff（含暂存区）及必要未跟踪代码。
  --strict 要求可追溯且干净的代码；--no-track 不生成正式结果，二者互斥。

## Git 与完成检查

- 日常在 main 推进，关键基线打 tag；高风险重构可用临时分支，不要求自审 PR。
- 不强推、不重写已有历史。提交前检查文件清单，保证不包含本机资料和大文件。
- 运行 `uv run --locked ruff check .`、`uv run --locked ruff format --check .` 和相关测试。
  本地 pre-commit 包含 Ruff 与 10 MiB 新增文件限制。
- 文档明确区分已实现、已验证和后续计划。报告实际验证结果及尚未解决的限制。
- 没有明确要求时不使用子代理，不自动扩大到训练、蒸馏或新算子开发。
