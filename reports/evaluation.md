# 五模型效果评测

日期：2026-12-09。8 个 BeyondArena 任务 × 5 个模型，严格模式完成 **40/40**。

本轮按每个任务的官方主指标比较：二分类 AUROC 越高越好，多分类 Log Loss 与回归 RMSE 越低越好。每个任务分别排序后等权平均，得到本轮平均名次；并列使用平均名次。

## 主指标

| 任务 | 指标 | TabICLv2 | Causilo 1.5 | Kumo-Tabular large | TabPFN-3.5 | LimiX-2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| blood_transfusion | AUROC ↑ | 0.786096 | 0.788991 | 0.791184 | 0.794693 | **0.803465** |
| credit_g | AUROC ↑ | 0.802415 | 0.812692 | **0.814915** | 0.814487 | 0.809872 |
| qsar_biodeg | AUROC ↑ | 0.941681 | 0.943124 | 0.944314 | 0.937281 | **0.944422** |
| cardiotocography | Log Loss ↓ | 0.303725 | **0.261888** | 0.279922 | 0.272225 | 0.286949 |
| maternal_health_risk | Log Loss ↓ | 0.296731 | 0.299900 | 0.292671 | 0.303508 | **0.287262** |
| concrete_compressive_strength | RMSE ↓ | 3.623136 | **3.268051** | 3.403810 | 3.560066 | 3.462327 |
| airfoil_self_noise | RMSE ↓ | 1.228936 | **0.949495** | 0.985958 | 1.078018 | 0.963810 |
| forest_fires | RMSE ↓ | 1.366850 | 1.363780 | 1.358316 | 1.358557 | **1.354393** |

## 本轮汇总

| 模型 | 平均名次 ↓ | 主指标最优任务数 |
| --- | ---: | ---: |
| LimiX-2 | 2.125 | 4 |
| Kumo-Tabular large | 2.250 | 1 |
| Causilo 1.5 | 2.625 | 3 |
| TabPFN-3.5 | 3.375 | 0 |
| TabICLv2 | 4.625 | 0 |

LimiX-2 与 Kumo 本轮平均名次接近；Causilo 在两个回归任务及 cardiotocography 上取得最优主指标。forest_fires 上五个模型的 R² 均为负，应保留该困难任务进一步分析。

这是一轮工程与质量基线：仅 8 个任务、一个种子、每个任务的首个官方 repeat/fold。上述名次描述本轮观测，不代表三套完整基准排名，也不构成模型差异的显著性结论。

## 协议与环境

- 数据：固定 BeyondArena revision，官方 repeat=0 / fold=0；不随机重划分，评测层不额外截断训练集，模型内部处理遵循所记录的原生配置。
- 种子：42。五模型均 E8；Kumo 使用 large，LimiX 使用锁定官方配置的前 8 条 pipeline。不同模型的每次集成计算量不同。
- 类别词表仅在训练集拟合，查询新类别记为缺失。Kumo 特征类型在训练集推断后固定复用，回归目标显式为数值；Kumo 回归输出按上游基准取分位数均值。
- 精度：TabICL 启用 AMP，Kumo 使用 FP16 autocast，其他模型保留固定版本包的原生精度策略；关闭 TF32。
- 硬件：两张 RTX PRO 6000 Blackwell Server Edition，每张约 96 GB，使用 GPU 0、1。GPU 2、3 当时有其他任务，未参与。每卡一个独立任务。
- 主环境：Python 3.12.3、PyTorch 2.14.1+cu130、CUDA runtime 13.0；驱动 580.196.07，系统 CUDA Toolkit 13.0。Attention 与 torch.compile 实测通过。
- 仅测量一次新进程下的首次预测，保留原始计时；磁盘编译缓存可复用。这些耗时包含公共 API 的预处理及懒加载成本，不作为稳态推理性能结论。

| 模型 | 运行包版本 | 权重 revision |
| --- | --- | --- |
| TabICLv2 | 2.2.1 | `4dcd344ece2c00be9e831fdd35bed57b5ad83e19` |
| Causilo 1.5 | 1.5.1 | `44bd17de30a947b53d5e2a4f3824b892cf4b10b2` |
| Kumo-Tabular large | 0.3.1.dev123+g3141ce963 | `c5893d418e162b9f841ae179dc767afefff73831` |
| TabPFN-3.5 | 10.3.0 | `06bf2ba35c80a92a3b9abb436b99cf49e7a0365e` |
| LimiX-2 | 2.0.0 | `de07b679e74a41b50b9de18251a8fa245e537440` |

主配置见 [tiers.yaml](../configs/experiments/tiers.yaml)，权重来源见 [resources.yaml](../configs/resources.yaml)。软件依赖由 uv.lock 锁定。

## 输入规模

| 任务 | 训练行数 | 查询行数 | 特征数 |
| --- | ---: | ---: | ---: |
| blood_transfusion | 498 | 250 | 4 |
| credit_g | 666 | 334 | 20 |
| qsar_biodeg | 702 | 352 | 41 |
| cardiotocography | 1254 | 872 | 23 |
| maternal_health_risk | 676 | 338 | 6 |
| concrete_compressive_strength | 686 | 344 | 8 |
| airfoil_self_noise | 1002 | 501 | 5 |
| forest_fires | 344 | 173 | 12 |

## 完整指标

| 任务 | 模型 | Accuracy | AUROC / OVR macro | Log Loss | RMSE | MAE | R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blood_transfusion | TabICLv2 | 0.792000 | 0.786096 | 0.454380 | — | — | — |
| blood_transfusion | Causilo 1.5 | 0.784000 | 0.788991 | 0.457461 | — | — | — |
| blood_transfusion | Kumo-Tabular large | 0.780000 | 0.791184 | 0.454223 | — | — | — |
| blood_transfusion | TabPFN-3.5 | 0.800000 | 0.794693 | 0.448404 | — | — | — |
| blood_transfusion | LimiX-2 | 0.828000 | 0.803465 | 0.433986 | — | — | — |
| credit_g | TabICLv2 | 0.787425 | 0.802415 | 0.486322 | — | — | — |
| credit_g | Causilo 1.5 | 0.790419 | 0.812692 | 0.471892 | — | — | — |
| credit_g | Kumo-Tabular large | 0.781437 | 0.814915 | 0.470239 | — | — | — |
| credit_g | TabPFN-3.5 | 0.787425 | 0.814487 | 0.470842 | — | — | — |
| credit_g | LimiX-2 | 0.793413 | 0.809872 | 0.480065 | — | — | — |
| qsar_biodeg | TabICLv2 | 0.886364 | 0.941681 | 0.292883 | — | — | — |
| qsar_biodeg | Causilo 1.5 | 0.889205 | 0.943124 | 0.284305 | — | — | — |
| qsar_biodeg | Kumo-Tabular large | 0.889205 | 0.944314 | 0.282824 | — | — | — |
| qsar_biodeg | TabPFN-3.5 | 0.875000 | 0.937281 | 0.300473 | — | — | — |
| qsar_biodeg | LimiX-2 | 0.877841 | 0.944422 | 0.283989 | — | — | — |
| cardiotocography | TabICLv2 | 0.876147 | 0.961673 | 0.303725 | — | — | — |
| cardiotocography | Causilo 1.5 | 0.897936 | 0.969866 | 0.261888 | — | — | — |
| cardiotocography | Kumo-Tabular large | 0.895642 | 0.967573 | 0.279922 | — | — | — |
| cardiotocography | TabPFN-3.5 | 0.888761 | 0.969150 | 0.272225 | — | — | — |
| cardiotocography | LimiX-2 | 0.889908 | 0.966316 | 0.286949 | — | — | — |
| maternal_health_risk | TabICLv2 | 0.875740 | 0.976530 | 0.296731 | — | — | — |
| maternal_health_risk | Causilo 1.5 | 0.890533 | 0.977202 | 0.299900 | — | — | — |
| maternal_health_risk | Kumo-Tabular large | 0.890533 | 0.977674 | 0.292671 | — | — | — |
| maternal_health_risk | TabPFN-3.5 | 0.884615 | 0.978423 | 0.303508 | — | — | — |
| maternal_health_risk | LimiX-2 | 0.896450 | 0.976216 | 0.287262 | — | — | — |
| concrete_compressive_strength | TabICLv2 | — | — | — | 3.623136 | 2.207832 | 0.951216 |
| concrete_compressive_strength | Causilo 1.5 | — | — | — | 3.268051 | 1.914991 | 0.960309 |
| concrete_compressive_strength | Kumo-Tabular large | — | — | — | 3.403810 | 2.005661 | 0.956943 |
| concrete_compressive_strength | TabPFN-3.5 | — | — | — | 3.560066 | 2.134489 | 0.952899 |
| concrete_compressive_strength | LimiX-2 | — | — | — | 3.462327 | 2.068735 | 0.955450 |
| airfoil_self_noise | TabICLv2 | — | — | — | 1.228936 | 0.772196 | 0.969899 |
| airfoil_self_noise | Causilo 1.5 | — | — | — | 0.949495 | 0.599313 | 0.982032 |
| airfoil_self_noise | Kumo-Tabular large | — | — | — | 0.985958 | 0.620524 | 0.980625 |
| airfoil_self_noise | TabPFN-3.5 | — | — | — | 1.078018 | 0.678229 | 0.976838 |
| airfoil_self_noise | LimiX-2 | — | — | — | 0.963810 | 0.599687 | 0.981486 |
| forest_fires | TabICLv2 | — | — | — | 1.366850 | 1.169703 | -0.021162 |
| forest_fires | Causilo 1.5 | — | — | — | 1.363780 | 1.160060 | -0.016580 |
| forest_fires | Kumo-Tabular large | — | — | — | 1.358316 | 1.144595 | -0.008450 |
| forest_fires | TabPFN-3.5 | — | — | — | 1.358557 | 1.153544 | -0.008809 |
| forest_fires | LimiX-2 | — | — | — | 1.354393 | 1.038807 | -0.002633 |

## 复现与产物

- 测量代码 commit：`88763d66e71f7cdd0c2af6210d2db53034afc2f9`。
- 本地基线标签：`baseline-evaluation-e8-001`。当前 shell 未配置 GitHub 推送认证，标签尚未推送；上述测量 commit 已通过 GitHub 连接器发布。
- 执行指纹：`9731acbe0b2caec48165a16f54d3ac2efe2b5f74a4259506b39208e0ad3e55d7`。
- 本机目录：`/data/yubin/projects/TFM/outputs/evaluation/20261209-163736_5a2eb20b`。
- `results.jsonl` 包含预测、真实标签、数据/权重摘要、指标、原始计时、包版本及导入来源；`summary.csv` 是当前选择范围的派生汇总。
- 原验证阶段的失败记录保留，Kumo 类型映射修正后重新严格评测。报告只使用上述指纹、strict=true 且完成的 40 条记录，未静默删除失败任务。
- `metadata.json` 保存执行历史和各次配置；本轮数据由同一提交下的两个严格执行批次组成（先验证 Kumo 3 项，再续跑其余 37 项）。
- 报告生成时 results.jsonl 的 SHA256：`661d20efb16d722b50caf86b6ff3c090e2ac9fcdde74b124a856c48cce46b542`。后续追加任务后，整个文件摘要会相应变化。
- 代码检查：35 项测试、Ruff 检查与格式检查、pre-commit 全部通过。

在干净代码版本上运行：

```bash
source .env
uv run --locked tfm-evaluate --gpus 0,1 --strict
# 扩大到 TabArena 全部任务和全部官方外层划分，仍复用同一目录。
uv run --locked tfm-evaluate --gpus 0,1 --suite tabarena --all --all-splits --strict
```

默认续跑最近的 outputs/evaluation/<run_id>；源代码、锁文件或参数改变会重新计算对应指纹的任务。完整基准正在推进，以下修正追加记录，不将早期局部结果解释为全量结果。

## 常驻评测调度优化

2026-12-09，改为每卡常驻工作进程、连续处理同模型多折，复用冻结权重与有界原始表缓存，
每折重新拟合预处理与上下文。首次基线表格保留其原测量环境与执行方式。

验证覆盖 blood_transfusion、airfoil_self_noise、maternal_health_risk、credit_g。
每个模型先独立计算第 0、1 折，再在常驻进程中执行 0 → 1 → 0；共 60 次预测对照，
与独立进程参考的最大绝对差异均为 0。另有 41 项本地测试通过，覆盖超时重启、缓存隔离和旧结果来源保留。

以下为首轮两个任务各两折的相同请求数量比较，常驻侧包含首次进程启动与模型加载，
不把重复的最后一次第 0 折计入加速比。单位为秒/请求：

| 模型 | 独立进程平均 | 常驻进程平均 | 加速比 |
| --- | ---: | ---: | ---: |
| TabICLv2 | 4.923 | 1.539 | 3.20× |
| LimiX-2 | 11.338 | 4.724 | 2.40× |
| Causilo 1.5 | 7.318 | 2.436 | 3.00× |
| Kumo large | 8.470 | 2.859 | 2.96× |
| TabPFN-3.5 | 7.562 | 2.515 | 3.01× |

该结果是当前机器、小任务和共享 GPU 条件下的执行吞吐优化，不是模型纯 forward 加速或全量收益保证。
补充多分类/类别特征对照同样逐值一致。原始测量数组保存在同一运行目录的 performance-validation.json。
常驻模式的结果记录 worker_pid、worker_mode、weights_reused 与 worker_wall_ms，预测耗时不再称为新进程冷启动。

旧全量队列已落盘的 1,178 条成功记录会通过显式 --reuse-execution 复用，保留其原 execution。
旧指纹为 `745c8f05ee3e466d6949faf79f71ef703c3218c551292247c4806f72a0acb8aa`，不改写原始记录。

## CPU 预处理与任务并发优化

保持全部五模型 E8、官方划分、种子和精度。对 BeyondArena 的
lung_cancer_epithelial_genexp（124 个训练样本、22,215 列）进行 cProfile，
逐列 Yeo–Johnson 参数拟合占记录时间约 95.4%；带 profiler 的总时间不用于计算加速比。
改为独立列参数的 CPU 多进程拟合，变换与标准化仍调用锁定的 sklearn 代码。

| 同一 PowerTransform 输入 | 实测秒数 |
| --- | ---: |
| 串行 | 88.201 |
| 8 进程，两次 | 13.025、12.204 |
| 16 进程，两次 | 7.444、6.556 |
| 32 进程，两次 | 4.354、3.873 |

原始参数及变换结果逐值一致；32 进程约为该子步骤的 20–23 倍加速。
纯数值表同时改为整块转 float，避免逐列写回 Pandas。最终版本执行模型 0 → 1 → 0 折，
预测概率与已保存基线逐值一致，最大绝对误差为 0。完整 worker 内部时间如下，含数据准备，
首次包含权重加载，后续复用原始表与冻结权重：

| 划分 | 旧 worker 秒数 | 新 worker 秒数 | 新 fit 秒数 |
| --- | ---: | ---: | ---: |
| 第 0 折，首次 | 126.469 | 25.950 | 8.306 |
| 第 1 折 | 127.404 | 18.261 | 7.171 |
| 第 0 折，再次 | 126.469（沿用参考） | 17.872 | 6.929 |

首次完整请求约加速 4.9 倍。旧参考来自原全量队列，新测量为单卡单工作进程，
运行并发、缓存状态和 GPU 竞争不同；不能将这张表解释成全部数据集的统一加速倍数。
数据划分准备在 cProfile 下，首次从 21.600 秒降至 9.411 秒，缓存后从 14.001 秒降至
1.570 秒；这是有 profiler 的诊断数据，与上表未插桩的 worker 计时分开记录。

对五模型 × 四任务的相同 20 个 E8 请求，单张 GPU 单工作进程共 38.876 秒，
双工作进程共 32.375 秒，包含两侧进程启动和首次加载，吞吐提升约 20%。
双进程对照的 20 次预测与原参考逐值一致；单进程 LimiX 回归出现最大绝对差
2.29e-5，保持既定 rtol=atol=1e-5 容差。这些收益不能与上述子步骤加速比直接相乘。

相同 20 个请求的四工作进程测量为 19.901 秒（包含首次启动及加载），约为单进程的
1.95 倍吞吐，20 次预测与参考逐值一致。因此配置上限调整为每卡四进程，实际按历史
peak allocated 选择：不超过 16 GiB 最多四进程，16–32 GiB 最多双进程，超过 32 GiB 单进程。
GPU 资源处于共享状态，此小任务测量仍不能代表全量吞吐的统一倍数。

每卡并发受显存预算及历史峰值限制；已知峰值超过 32 GiB 的模型/表组合单进程，
未知组合并行遇到 OOM 后排空同卡任务并单进程重试，保留 OOM 和后续结果记录。
CPU 列拟合只对宽表触发，每个子进程的数值库单线程。此优化仍未实现全量端到端 100 倍加速。
原始测量及对照保存在同一运行目录的 performance-validation.json。

## TabPFN 宽表输入检查修正

lung_cancer_epithelial_genexp 的 60 个划分最初在输入检查阶段失败：22,215 列超过
checkpoint 声明的 20,000 列预训练范围。原因是本项目漏配 ignore_pretraining_limits，
沿用库默认 false，不能据此认定模型数学上无法执行该数据。
[TabArena TabPFN-3.5 适配器](https://github.com/autogluon/tabarena/blob/main/packages/tabarena/src/tabarena/models/tabpfn_3_5/model.py#L171)
和 [TALENT 父适配器](https://github.com/LAMDA-Tabular/TALENT/blob/main/TALENT/model/methods/tabpfn_v3.py#L36)
均默认设为 true。本项目现已在完整实验配置中显式对齐这个开关，未声称其他参数与官方排名实验完全一致。

验证保留 E8、checkpoint、精度及划分：blood_transfusion 分类与 airfoil_self_noise 回归，
开启/关闭此开关的预测逐值一致。该宽表第 0 折关闭开关可复现原错误，开启后预测成功，
AUROC=0.760606、accuracy=0.714286、log_loss=0.554862。
当前版本显式传入整数 8 不会自动扩展 ensemble；checkpoint 的每成员特征预算仍为 768，
因此这张宽表的 E8 不能覆盖全部特征。该原生子采样配置保持不变，并新增记录实际成员数和特征预算。
原始失败记录保留；修正后的划分在同一评测目录补跑，已通过数值对照的旧成功结果显式复用。

任务内部 ensemble 执行方式与跨任务并发分开：TabICL 配置 batch_size=8，Causilo 按
显存预算每批最多 8 个成员，TabPFN 按行数/单元格预算合批；当前 Kumo 默认
estimator_batch_size=1，LimiX 在单 GPU 上顺序执行 pipeline。每卡多个工作进程并发的是独立数据划分。

## LimiX 多分类与完整 ensemble 修正

2026-12-09：LimiX 原生接口要求 2–10 类。为保持 ljubljana_primary_tumor 的原始 11 类，
采用 [TabArena 同款官方 ManyClassClassifier 包装](https://github.com/autogluon/tabarena/blob/main/packages/tabarena/src/tabarena/models/limix/model.py#L354)，
依赖 tabpfn-extensions==0.7.0；未修改 checkpoint 或网络结构。
固定 ECOC 随机种子 42，alphabet_size=10。该任务产生 8 个 ECOC 子问题，每个子问题执行
8 条原生 pipeline，所以不能把它的计算量等同于一次普通 E8。
第 0 折输出 101×11 概率，log_loss=1.144736、accuracy=0.594059、macro OVR AUROC=0.903876。
0 → 1 → 0 折重复预测一致，普通二分类、多分类、回归对照的最大绝对误差均为 0。

原 4 个显存失败被库包装成 RuntimeError，原调度未识别。现将包装后的 CUDA OOM
纳入现有单进程重试路径。LimiX 原生 adaptive_svd.retry_on_cuda_resource_error=true
还允许跳过失败 pipeline；现强制关闭这一降级，保持原生 8 条 pipeline 与特征变换。
prostate_cancer_detection 的原失败划分 repeat=3/fold=1 在单进程预算下完成完整 E8：
峰值 allocated=36,744.6 MiB、predict=80.144 秒、AUROC=0.971532，没有 pipeline fallback。

日志审查另发现 45 条 prostate_cancer_detection 成功记录实际跳过了第 8 条 pipeline。
保留原记录，追加 invalidated 事件，将其排除出完整 E8 汇总并在同一运行目录补跑。
该检查只读取已有运行日志，没有重新校验数据和权重。
新增五个依赖；原有 103 个包（含 Torch、TabPFN、LimiX）版本不变。
原始数值对照、显存验证及失效记录清单位于同一 performance-validation.json 的 limix_repair。

## 2026-12-10 输入覆盖、超时与显存预算修正

调查时 1,460 项 unsupported 中，45 项为 jm1 的 uint8 类型漏识别，490 项为日期列被标为未知模态，
925 项为字符串/文本尚未接入。40 项 failed 中，7 项是 Kumo 无法将 TALENT 的 (N, 1) 标签直接构造为
Series，33 项是评测器自行设定的 1,800 秒截止时间。BNG(mv) 的一次 OOM 当时仍有 36.08 GiB
全卡空闲，但工作进程的 PyTorch 额度仅 10.46 GiB，属于并行预算限制，不能据此判断整卡容量不足。
这些是调查时快照，后续状态以 results.jsonl 最新记录为准。

已实现：

- 数值类型识别包括 uint；日期与文本不再在调度入口一律跳过。
- 复用已下载的官方 Qwen3-Embedding-8B-d32-r1 语义缓存，按官方规则规范化 string 值并映射为每列
  32 维浮点特征。日期采用官方同款 skrub 编码，按折拟合、查询仅转换。16 张文本表均已有对应缓存。
- Kumo 单目标标签去除额外单列轴；不改变值、样本、精度或 E8。
- 默认取消自动超时。四卡继续并行，LimiX 每卡一个工作进程。显存预算由协调器在同卡本项目进程
  释放后统一计算，扣除 4 GiB 余量后按进程数只分摊一次，避免后启动进程因再次分摊而获得更小额度。
- 仅复用经过数值验证且输入协议未变的历史成功结果；旧 unsupported 不复用，保留旧事件并补跑。

官方参考固定于 TabArena commit `54351caf9dde531c3fe1a5f792969c80705ec93b`：

- [默认预处理组合](https://github.com/autogluon/tabarena/blob/54351caf9dde531c3fe1a5f792969c80705ec93b/packages/tabarena/src/tabarena/benchmark/preprocessing/model_agnostic_default_preprocessing.py)
- [文本编码与缓存查找](https://github.com/autogluon/tabarena/blob/54351caf9dde531c3fe1a5f792969c80705ec93b/packages/tabarena/src/tabarena/benchmark/preprocessing/text_feature_generators.py)
- [日期编码](https://github.com/autogluon/tabarena/blob/54351caf9dde531c3fe1a5f792969c80705ec93b/packages/tabarena/src/tabarena/benchmark/preprocessing/date_feature_generators.py)

当前实现仅复用上述文本和日期输入变换，其他数值/类别处理沿用本项目版本；未完整引入官方的重复列
筛除、布尔特殊处理、模型专用 PCA、分组聚合及内层验证，不能据此声称完整复现 BeyondArena 官方榜单。
原先已经成功的纯表格任务不改输入编码。真实模型验证结果记录于原 run 的 performance-validation.json。

验证：59 项本地测试与 Ruff 检查通过。32 项真实 E8 任务全部成功，其中五模型各两个既有划分的
预测最大绝对误差均为 0；另包含五模型的文本、日期、uint8 示例，以及原 7 个 Kumo 标签形状失败任务。
此前 17 张被跳过的表均通过完整 train/test 输入准备检查（覆盖文本缺失值缓存键）。含缺失文本的
regensburg_pediatric_appendicitis 额外在五模型上成功。原超时 LimiX bioresponse 的 repeat=0/fold=0
在单进程预算下约 78.96 秒完成；这是特定任务的恢复验证，不表示整个基准获得相同倍数的加速。

## 2026-12-10 TabICLv2 官方包、SDM 与精度探测

当前未安装独立 flash-attn/flash_attn_interface/SageAttention 包；PyTorch 2.14.1+cu130 内置
Flash SDPA 可用且开启。小任务的实际调用剖析中，官方 TabICL 和 SDM 均出现
aten::_scaled_dot_product_flash_attention / aten::_flash_attention_forward，不能将未安装独立
FA 包解释为没有使用融合 Attention。

对照使用相同本地 TabICLv2 分类 checkpoint、官方 repeat=0/fold=0、E8、FP32 存储权重、
FP16 autocast、关闭 TF32/KV cache/显式编译。官方路径包含本项目已有的 CPU PowerTransform
并行优化；SDM 使用原生 recipe 和 torch attention 后端。权重预先驻留，1 次首次调用预热后
交替测量 3 次重建上下文与预测，总时间包含预处理、H2D、SDM TableTensor 构造及后处理，
不含文件读取、权重加载。原始数组保存在同一 run 的 performance-validation.json。

| 任务 | 训练/查询行 × 特征 | 当前官方路径中位数 | SDM 中位数 | 探索性比值 |
| --- | --- | ---: | ---: | ---: |
| blood_transfusion | 498/250 × 4 | 76.42 ms | 60.00 ms | 1.27× |
| credit_g | 666/334 × 20 | 198.62 ms | 76.19 ms | 2.61× |
| lung_cancer_epithelial_genexp | 124/63 × 22,215 | 24.13 s | 14.59 s | 1.65× |

这是共享设备上的初测，不是稳定独占性能结论。宽表 SDM estimator_batch_size=8 超过本次
实验单进程 16 GiB 上限，改为 batch_size=1 顺序运行完整 E8 后完成；其补测在同型号 GPU1，
其余测量在 GPU0，宽表比值尤其不能当作严格同条件加速结论。16 GiB 仅是此次共享实验限额，
并未改变全量评测预算。官方与 SDM 的预处理/置换并非逐值等价：两个小任务最大概率差分别为
0.01489、0.03931；宽表 AUROC 分别为 0.67980、0.67879。

BF16 硬件支持已确认，但直接将 CUDA autocast 默认 dtype 切成 BF16 出现精度回退：

| 当前官方 TabICLv2 | FP16 AUROC | BF16 AUROC | 回切 FP16 AUROC |
| --- | ---: | ---: | ---: |
| blood_transfusion | 0.786096 | 0.652675 | 0.786096 |
| credit_g | 0.802415 | 0.764744 | 0.802415 |

回切后的概率最大误差均为 0。SDM 也观测到 BF16 指标下降。这里切换的是整个 autocast 路径，
不是只改 Attention；随后阶段消融定位到列嵌入阶段（见下文），不能推断所有模型或混合精度方案均不适合 BF16。
共享负载不同，不据本次 BF16 时间与此前 FP16 时间比较精度格式的速度。全量评测精度未改变。

相关论文全文已核对：

- [Benchmarking Attention for Tabular Foundation Models](https://arxiv.org/html/2609.31306v1)：
  BF16、非因果、合成 Attention 张量，比较行列方向、布局与不同后端；硬件为 A100/H100/B200。
  这是算子基准，不是模型切换 BF16 后的质量验证，B200 后端结论不能直接搬到 RTX PRO 6000。
- [Attention Quantization for Tabular Foundation Models](https://arxiv.org/html/2609.13031v1)：
  在 RTX PRO 6000 Blackwell 上研究 FP8 Q/K/V Attention，关键是训练行 self-attention 与
  查询行 cross-attention 的量化协调，以及共享训练 query scale 保持查询批量不变性。
  TabPFN-v3 最终方案使用训练行 >8,192 的门控，报告最高 kernel 1.72×、端到端 1.67×；
  TabICLv2 附录在 512k 训练行报告端到端 1.56×。这些是特定实验最大值，不是所有数据平均收益；
  无门控消融仍有小幅统计可检测回退，不能描述为严格无损。
- 当前锁定 SDM 的 FP8AttentionBackend 明确引用第二篇论文并实现共享 query scale；其 benchmark
  门槛为 4,096 行，与论文最终 TabPFN-v3 的 >8,192 不同。它是可用研究起点，不是已经验证的本项目优化。

后续计划：先在官方输入与 E8 固定时定位 BF16 敏感层，再记录三阶段 Attention 的真实形状和布局，
复现同精度后端对照。FP8 作为单独近似计算实验，检查训练/查询量化一致性、查询批量不变性和下游指标。
单纯换后端或使用现有 FP8 kernel 不能宣称算法创新；新结论应来自真实工作负载上的测量与可验证改进。


## 2026-12-10 BF16 阶段定位

在上述两个分类任务固定划分、checkpoint、seed=42、E8 和 FP32 存储权重下，完成三阶段
FP16/BF16 autocast 的全部 8 种组合，共 16 次预测。每次重建上下文，通过独立诊断进程的
临时 hook 设置阶段 autocast；未修改已安装模型源码或全量评测精度。GPU0 额度为 4 GiB。

| autocast 配置 | blood_transfusion AUROC | credit_g AUROC |
| --- | ---: | ---: |
| 三阶段 FP16 | 0.786096 | 0.802415 |
| 列嵌入 FP16，行交互与 ICL BF16 | 0.782763 | 0.802927 |
| 仅列嵌入 BF16，其余 FP16 | 0.670395 | 0.766859 |
| 三阶段 BF16 | 0.652675 | 0.764744 |

列嵌入是这两个任务的主要敏感阶段。autocast 是按算子选择精度，并非所有张量都转换：
行交互阶段输出在所有配置下仍是 FP32。后两阶段 BF16 与原 FP16 的最大概率差为
0.036334 / 0.011477；指标接近不代表逐值等价，更不能据两个任务认定全量无损。

另完成 16 次列内部消融：全局 BF16 下，分别提高数值投影、标签投影、两者、列 Transformer
精度，以及将数值投影输出提升至 FP32。仅数值投影 FP16 时 credit_g AUROC 恢复至
0.802756，但 blood_transfusion 仍为 0.667456；没有一个已测试的局部替换同时恢复两个任务。
提高模块精度也会改变下游残差的数据类型，因此尚不能把退化归因于某一个矩阵乘法、标签相加
或 Attention kernel。初版 Transformer 局部 hook 曾触发索引赋值 dtype 不匹配；最终诊断显式
将其输入转成 FP16 后完成，这个 hook 错误与原始 BF16 的质量下降是不同问题。

BF16 的指数范围大，但小数位只有 7 位，FP16 有 10 位；在同一正常数数量级，BF16 的相邻值
间距约为 FP16 的 8 倍。LLM 的 BF16 混合精度训练/推理通常配合敏感运算 FP32，不能据此认为
任意 checkpoint 整条推理路径改用 BF16 都不损失质量。训练精度的官方来源已补查（见下文）。本实验未测完整 FP32 参考；训练与推理精度差异本身
还不能证明某个具体算子的误差机制。

已验证结论限于阶段定位；下一步候选是列嵌入保留 FP16、后两阶段使用 BF16，扩大配对质量与
性能验证后再决定是否采用。原始数值和完整诊断脚本保存在同一 performance-validation.json
的 tabicl_bf16_stage_diagnosis 中。


### 原始训练精度的官方来源核对

已核对论文附录 B.2、官方 README、训练脚本、PR #151 的完整行内讨论，以及本地分类 checkpoint。
论文确认训练始终使用 AMP，未说明具体 dtype。论文作者 dholzmueller 在官方讨论中明确转述：
“The original pre-training used float16 according to Jingang.” 后续回复说明原始训练配置已无法访问，
FP16 信息来自 Jingang 的告知，较早配置及消融曾使用 FP32。因此原始预训练采用 FP16 AMP 有作者
陈述支持，但不是从所发布 checkpoint 的训练配置中恢复的结论；checkpoint 仅包含 state_dict 和
架构 config，没有训练 dtype。官方 README 相应保留了 “likely” 措辞。

- [作者关于原始 FP16 训练的回复](https://github.com/soda-inria/tabicl/pull/151#discussion_r3864435701)
- [作者关于原配置不可访问和信息来源的补充](https://github.com/soda-inria/tabicl/pull/151#discussion_r3870425444)
- [固定版本 README](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/README.md#pre-training)
- [当前公开 stage1 脚本](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/scripts/train_v2_clf_stage1.sh)：默认 --dtype float32，为复现稳定性调整，不代表原始 checkpoint 用 FP32 训练。
- [复现者反馈](https://github.com/soda-inria/tabicl/pull/151#discussion_r3869087460)：其训练尝试中 BF16 无论是否启用 qassmax 都崩溃；这是该复现环境的观察，不能替代本项目的推理消融，也不能证明 qassmax 是唯一原因。

结合本项目的阶段消融，当前解释是原有 FP16 路径切换 BF16 后，列嵌入阶段显著敏感；具体误差
传播机制尚需定位。不能将训练配置的来源不确定性省略，也不把它当作停止查证的理由。


## 2026-12-10 LimiX california_house_prices_2020 显存失败调查

repeat=2/fold=0 在物理 GPU2（进程内部编号 CUDA0）失败，固定训练上下文 31,146 行、查询
10,382 行；查询 batch 从完整测试集逐步减至 1 仍失败。原始 OOM 信息为：申请 22.81 GiB、
整卡空闲 37.45 GiB、进程限额 70.69 GiB、PyTorch allocated 25.25 GiB、reserved but
unallocated 23.02 GiB；另一进程占 8.56 GiB。本项目进程总占用 48.92 GiB。

因此上层“训练上下文装不下”的措辞不能证明 96 GB 显卡物理容量不足。allocator 已保留约
48.27 GiB，若无法复用或释放现有缓存块，再申请 22.81 GiB 将达到约 71.08 GiB，超过进程限额。
可以确认进程额度与缓存块复用/释放约束参与了这次失败；没有 memory snapshot，不能定量断言
全部 23.02 GiB 都是不可释放碎片，也不能保证只提高额度就跑通完整 E8。

较小的两个官方划分已成功：训练 10,382 行时记录峰值 40,256.6 MiB，训练 20,764 行时
53,263.5 MiB；两次额度分别为 72,280.9 / 92,582.2 MiB。数据输入有 19 个文本列，每列
32 维官方嵌入，加上其他编码形成 651 列；模型内部各 pipeline 还会进一步变换特征。

已核对实际安装的 LimiX 源码：query batching 始终保留全部训练行，因此 batch=1 仍有固定
上下文开销。autobatch 的显存估计仅查询整卡 free，未扣除进程额度；预分配失败后的分块路径
反复 torch.cat，拼接时旧结果、新块和新输出同时存活，会放大峰值。这是代码确认的风险，
尚不能证明最后的 22.81 GiB 申请就在 cat，因为 predictor 清除了底层 OOM traceback。

本次仅调查并记录证据，没有重启全量评测或修改其计算。优先修复方向是预算感知的内部批量
估算、避免重复拼接的输出缓冲，以及分配器碎片控制，再在足够预算下验证完整 E8。
原始报错及对照记录保存在 performance-validation.json 的 limix_california_oom_diagnosis。


## 2026-12-10 按任务刷新单进程显存预算

已实现：每卡单工作进程在每个任务开始前，以实时 free + 本进程 reserved - 4 GiB 更新
PyTorch 总额度，不再被启动时的旧额度限制；外部占用增加时额度也会相应下降。多工作进程仍
保留协调器统一分配的份额，按实时可用量收紧，不二次分摊，也不占用同伴尚未使用的预算。
结果环境元数据新增 memory_budget_policy。当前任务内部不动态提高额度，也不能保证其他进程
随后增大占用时绝不 OOM。

验证：61 项测试与 Ruff 检查通过。LimiX blood_transfusion 分类及 airfoil_self_noise 回归
分别在旧 8 GiB 额度和新实时额度下完整 E8 运行，两组预测最大绝对误差均为 0。新版实测额度
分别为 16.03 / 42.89 GiB，随当时设备空闲变化；这不是显存需求或性能收益测量。

接入采用 SIGUSR1 排空在途任务后自动续跑，保持同一 run 与原有结果来源；新增复用经过
对照的 execution 110fa1afa4062fa6db667ae974dea2504498f44c87907ab7bec38ba50f38135b。
原 california_house_prices_2020 OOM 会作为未成功任务重新尝试，尚未验证其完整运行恢复。
此改动没有修改 LimiX 内部 autobatch、精度、数据或 E8。
