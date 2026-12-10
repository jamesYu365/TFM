# 本机开发与运行

## 环境

每个新 shell 先 source .env。环境路径由 UV_PROJECT_ENVIRONMENT 控制，不使用根目录 .venv，也不依赖激活其他 Conda 环境。

数据集、模型和实验产物直接放在项目的 data、models、outputs 实体目录，默认路径不依赖软链接。历史运行元数据保留运行当时的绝对路径；迁移后用当前 TFM_OUTPUT_DIR 加相同 sweep/run 名定位产物，不回写历史测量记录。

```bash
source .env
uv sync --locked
uv run --locked python scripts/doctor.py
```

doctor 会检查版本、路径和 CUDA 能力；调用前先检查 nvidia-smi 并显式设置 CUDA_VISIBLE_DEVICES 为闲置卡。它只运行很小的矩阵计算，不下载模型。

日常修改依赖使用 uv add/remove；提交 pyproject.toml 和 uv.lock。不要用 uv pip 临时加包后漏掉依赖定义。冲突后端使用 environments/<backend> 的独立项目、锁文件和环境路径。不同 Git worktree 同样不能同时共享可被 uv sync 改写的环境。

2026-12-09 主环境已升级为 PyTorch 2.14.1+cu130、CUDA runtime 13.0；本机驱动
580.196.07 与 CUDA Toolkit 13.0 保持不变。CUDA Attention 和 torch.compile 已在空闲
Blackwell GPU 上实测通过。选择该版本是因为 [PyTorch 2.15 已不再提供 cu130 构建](https://github.com/pytorch/pytorch/blob/main/RELEASE.md#release-compatibility-matrix)。
普通包经 uv 的华为 proxy-index 下载，锁文件保留官方 PyPI 来源和原始 SHA256；Torch 使用
官方 cu130 索引。`.env` 为镜像配置项目级直连。编译缓存使用 torch-2.14.1-cu130 子目录，
升级工具链时同步更换缓存路径，不删除旧缓存。

## 开发检查

```bash
source .env
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
uv run --locked pre-commit install
```

钩子从当前 shell 继承 uv 路径与环境变量，因此提交前也要 source .env。新测试围绕数据划分、资源来源、代码快照或真实数值行为，不为了目录占位增加测试。

## 外部源码与 Kumo 包

外部仓库放在项目内 external，保留独立 Git 历史，主仓库忽略其内容。固定来源见 configs/repositories.yaml。Kumo 的官方实现为 NVIDIA/structured-data-models，安装包名 structured-data-models，导入名 sdm。

新机器先拉取配置中的源码，再同步依赖。脚本可在主项目安装前使用 uv 临时环境运行：

```bash
source .env
uv run --no-project --with 'pyyaml>=6,<7' python scripts/sync_external.py --execute
uv sync --locked
uv run --locked python -c 'import sdm; print(sdm.__file__)'
```

脚本不带 --execute 时只展示和检查。已有同 commit 的目录保留本地分支及修改；HEAD 不同则停止，需先保存修改并手工更新配置或切换版本，不自动覆盖。

当前主环境通过固定 Git commit 安装普通包副本，版本由 uv.lock 锁定；external/structured-data-models 的 mode=reference，修改它不会影响已安装包。当前安装版为 0.3.1.dev123+g3141ce963；源码和包均固定到 3141ce963b26751f3ecad6a008089e963f624c35。首次安装时完成 CPU TableTensor 检查，随后在升级后的 Torch 2.14.1+cu130 上通过真实分类、回归预测。LimiX 同样通过锁定 Git commit 安装，源码为 reference。

需要插探针或修改实现时，先在外部仓库建分支，把对应 mode 改为 editable，再通过 uv 显式替换安装来源，例如：

```bash
source .env
git -C external/structured-data-models switch -c profiling
uv add --editable ./external/structured-data-models
```

此时 tool.uv.sources 应为 `structured-data-models = { path = "external/structured-data-models", editable = true }`，并更新 uv.lock。不要用 PYTHONPATH/sys.path 临时换源。无需改源码的包继续使用发布版或固定 Git 依赖；只有参考源码无需加本地依赖。

探索运行只对实际已导入的外部仓库保存 code_snapshot/external/<目录名>，包括 git.json、source.json、uncommitted.patch 和必要的 untracked 源码。懒加载在模型构造、fit、首次预测、预热后和运行结束处补查，探针位于计时之外；已使用的源码在运行期间不要修改。--strict 只拦截实际加载的外部仓库，要求其工作区干净且 HEAD 等于配置 rev。

外部修改用于正式基线前，先提交并推送自己的 Fork，将 fork_url/rev 更新到配置，再提交主项目。主仓库推送不备份 external 的任何提交；tracking 不自动推送或联网验证远端，metadata 会明确标记远端未检查。若依赖冲突，建立独立 uv 项目与 NVMe 环境。

不要在上游仓库直接运行继承主环境路径的 uv sync，否则会按上游依赖重新同步主环境。上游完整 dev 组含其他模型与 GPU 数据框架，不作为本项目默认依赖。已有 Kumo 权重位于 models/kumo_tabular/c5893d41；效果评测和正式稳态性能基线分别记录。

含 C++/CUDA 扩展时不在共享源码树执行 --inplace。为每个环境分别设置 TORCH_EXTENSIONS_DIR、TRITON_CACHE_DIR、TORCHINDUCTOR_CACHE_DIR 与构建目录；构建工具无法隔离产物时使用该环境独立的源码 checkout，避免跨 PyTorch/CUDA ABI 复用 .so。

## 通用效果评测

局部和全量评测共用 `tfm-evaluate`、configs/experiments/tiers.yaml 和 outputs/evaluation。
默认选择配置中的 8 个 BeyondArena 任务、5 个模型、首 repeat/fold；每个模型使用 8 次集成。
LimiX 使用固定上游配置的前 8 条 pipeline，Kumo 使用 large，并将回归分位数均值作为点预测。
Kumo 的特征类型只在训练集推断，查询集复用该映射；回归目标始终声明为数值类型。
类别词表只在训练集上拟合；三套基准保留官方划分，TALENT 验证集不默认并入训练。

```bash
source .env
# 按当前剩余显存调度，允许共享已有任务的卡。
uv run --locked tfm-evaluate --gpus 0,1,2,3
# 仍在相同运行目录续跑，选择 TabArena 全部任务和全部官方外层划分。
uv run --locked tfm-evaluate --gpus 0,1 --suite tabarena --all --all-splits
```

不指定 --gpus 时使用当前有足够剩余显存的卡，允许共享设备。workers_per_gpu 当前配置上限为 4，
不按利用率或其他进程存在与否拦截。gpu_memory_reserve_gib 默认 4；协调器在同卡本项目进程
全部释放后，以当时空闲显存减去余量，再按进程数一次性分配预算。工作进程不得将已经减少的
剩余显存再次除以进程数；仅在其他任务新增占用时按实时可用量收紧。LimiX 通过
model_workers_per_gpu 固定每卡一个工作进程，四卡仍并行，能够使用该卡剩余显存扣除余量后的预算。
第三方库分配不完全受 PyTorch 上限控制，OOM 明确记录。
已测 peak allocated 超过 parallel_max_peak_gib（当前 32 GiB）的模型/表组合使用单进程，
超过一半（16 GiB）时至多双进程，其余使用配置上限；
未知组合并行时若 OOM，等待同卡在途任务结束，释放缓存后单进程重试，原始 OOM 记录保留。
该组合后续单进程处理，其他组合仍可恢复并行。并发是效果评测的吞吐策略，不是单请求延迟基准。
同模型的多折任务连续调度，复用导入、冻结权重与原始表；每折重新 fit，重建编码、置换和上下文。
每个进程只保留一套当前模型；切换模型或类别特征配置时释放上一套模型。TabPFN 使用官方
内存模型缓存，TabICL 保留冻结网络并跳过重复权重加载，Causilo 使用原生 refit 重置上下文。
timeout_seconds=null 表示没有自动运行时限，默认不再因运行超过 30 分钟而杀掉任务。
只有显式设置正数秒数才启用超时；进程异常或 OOM 仍会回收该工作进程及其子进程。
persistent_workers=false 可恢复逐任务独立进程，便于数值与性能对照。共享卡耗时不作为独占稳态性能结论。

TabICL 的 preprocess_jobs=32 只并行拟合独立的 Yeo–Johnson 列参数，保留 sklearn 原始
常数列处理、变换及标准化，少于 1,024 列仍串行，避免进程启动成本。每个子进程内部只用一个
数值库线程；每个 GPU 的工作进程均分 64 个列拟合进程配额，单工作进程最多 32 个，四卡
最多启动 256 个列拟合进程，实际按表宽触发。model.effective_preprocess_jobs 记录实际值。
threads=4 仍用于模型等
原有线程设置。该适配依赖 uv.lock 固定的 sklearn 1.9.1 私有接口，升级 sklearn 时须重新验证。
纯数值表按 Pandas 内存块整体转为 float，避免逐列写回；原始表仍保持有界缓存和划分隔离。

TabPFN 在实验配置中显式设置 ignore_pretraining_limits=true，与 TabArena/TALENT 的官方
适配器一致；这是跳过预训练范围检查，不代表任意规模都已验证或扩大显存预算。
显式 n_estimators=8 在当前锁定版本中保持 E8，不自动增加。保留 checkpoint 原生的
每成员特征预算（当前 768）及子采样方式，记录 effective_n_estimators 和
max_features_per_estimator。E8 在极宽表上不能覆盖全部特征；这不是本次修正新增的裁剪。

LimiX 原生分类上限为 10；超过 10 类采用 TabArena 同款 tabpfn-extensions
ManyClassClassifier（alphabet_size=10，随机种子固定），输出仍覆盖原始所有类别。
ECOC 子问题顺序执行，每个子问题调用完整 E8，共享冻结预测网络但重新准备各自上下文。
model 记录 classification_strategy、ecoc_code_rows、native_ensemble_members。
禁止上游资源回退跳过 pipeline 或删减变换；CUDA OOM 包装成 RuntimeError 时同样归类为 oom，
排空同卡任务后以单进程预算重试。历史 OOM 或 retry_single_worker 事件让对应模型/表组合
续跑时直接使用单进程。旧结果若日志确认少跑成员，追加 invalidated 事件并补跑，原始结果不删除。

默认续跑最近的 outputs/evaluation/<run_id>，也可 --resume 指定该目录；只有 --new-run
才主动新开运行目录。入口用单一锁避免两个协调进程同时写入，结果由协调进程顺序追加到
results.jsonl（含概率/预测和原始计时），共用 workers.log 和派生 summary.csv，不逐任务建目录。
每 25 个新结果刷新现有 metrics.json 与 summary.csv，可在全量结束前查看进度。
扩大任务范围可续跑；代码、模型配置、资源版本或 uv.lock 改变后，指纹不同的任务重新运行，
旧结果仍保留。metadata.json 保存历次配置与代码记录，必要源码快照按执行尝试保存。
config.yaml 保留首次执行配置；续跑后的当前生效配置位于 metadata.json 的 config，历史记录位于 history。
只做执行调度优化且已验证预测一致时，可显式传 --reuse-execution <旧指纹> 复用旧成功记录。
汇总保留每条记录的原始 execution，不改写旧结果；未传此参数仍按当前源码指纹判断是否需要重算。

这一路径首先评价预测质量，每折只测量一次预测；常驻模式复用权重和进程，因此不称为进程冷启动，
也不将其解释为固定上下文的稳态性能或论文完整排名。timing 记录 worker_mode，model 记录 weights_reused。
--all 默认遍历全部任务的首 repeat/fold；完整官方外层协议需同时传 --all-splits。
模型的任务类型、类别数或输入规模限制仍可能导致失败；汇报覆盖率，不静默删除失败任务。
BeyondArena 按发布者 dtypes 识别输入：有符号/无符号数值正常接入；string 列使用随数据已下载的
tabarena_text_cache_Qwen3-Embedding-8B-d32-r1.parquet，按官方文本标准化后查找 32 维语义向量，
不把自由文本直接当类别，也不临时下载或运行文本编码模型。缺少缓存或条目时明确报错，不删列降级。
日期采用官方相同的 skrub DatetimeEncoder(add_weekday=True, periodic_encoding="circular")，
TableVectorizer 只在本折训练数据拟合，测试集只 transform。记录输入列、缓存版本、日期处理方式。
这是复用官方的文本/日期输入变换，未声称复现其整个 AutoGluon 预处理、模型专用 PCA、分组聚合或内层验证协议。
Kumo 对 (N, 1) 的单目标标签仅去除长度为 1 的轴，不改标签值、训练行或集成次数。
正式对比在代码提交且干净后使用 --strict。
要暂停队列并保存当前在途结果，可向协调进程发送 SIGUSR1；它会停止领取任务，收完当前结果后退出。

全量沿用同一入口与目录：`uv run --locked tfm-evaluate --gpus 0,1,2,3 --all --all-splits --strict`。
当前共 24,300 个候选任务：TabArena 的 816 个官方外层划分、BeyondArena 的 3,722 个官方
划分、TALENT 的 322 个固定 train/test 任务，各运行五模型。TALENT val 独立保留且不加载。
升级后旧 execution 的 unsupported 不再作为可复用结果；被误拦及新增支持的任务重新进入队列。

评测直接读取已准备的资源，不重复读取文件计算 SHA256、不重新比对压缩包、不强制资源审计。
仅记录固定 revision、路径和下载收据里的摘要（标记 download_sha256）。下载仍校验一次；
`scripts/verify_resources.py` 仅在怀疑文件损坏时手动运行。预测形状、有限值及概率和等基本检查保留。

## 资源准备

tfm-prepare 默认打印文件列表与体积，--execute 才下载。prepare 完成后写入实际 revision 和 SHA256 收据；不完整下载不会写入成功收据。连接中断可重跑，固定资源会复用已下载文件。

大文件下载不得关闭哈希或证书校验。若网络会提前截断大响应，可按原始 URL 分段续传，但必须校验 Content-Range、最终文件长度及完整 SHA256，再交给 uv 或资源加载器。

本机下载使用 HF_ENDPOINT 指定的镜像，并关闭 Xet 以使用 HTTP 断点续传。TFM_DOWNLOAD_DIRECT=1 让 tfm-prepare 仅在自身进程中忽略继承的代理，避免失效的本地代理阻断镜像与 OpenML；不会更改系统或调用 shell。若其他机器必须经代理下载，可不设置该变量。

TALENT 原始压缩包与提取目录分离；unpack-talent 校验下载收据并拒绝覆盖既有目录。不要手工合并 train/val/test。catalog 只描述已经准备的数据，不代表整个套件已经就绪。

## 实验

探索：tfm-benchmark 默认保存脏工作区补丁和必要未跟踪源码；--sweep-id 可把相关单点结果归在一起。当前汇总写入是单进程设计，不从多个独立进程同时写同一个 sweep。

正式基线：提交代码，确认 git status 干净后运行 --strict。资源收据、模型 revision、官方划分、运行配置和原始计时随结果关联。--profile 额外采集一次独立 trace，不把 profiler 的时间混入正常延迟数组。

完整产物在 outputs/<sweep_id>/<run_id>，只将筛选后的指标与结论写入 reports。报告必须注明任务、repeat/fold、输入形状、ensemble、dtype、硬件和测量口径。首个切片不能代表整个基准的精度或性能。
