# 模型与公开基准接入计划

2026-12-09 核实。资源版本见 configs/resources.yaml；声明了下载资源不代表已经实现推理适配。

## 模型

| 家族 | 固定来源 | 本次范围 |
| --- | --- | --- |
| TabICLv2 | [jingang/TabICL](https://huggingface.co/jingang/TabICL) | 首个分类推理切片；官方 Python 包直接调用 |
| Causilo 1.5 | [nums-ai/causilo-1.5](https://huggingface.co/nums-ai/causilo-1.5) | 固定分类、回归权重与配置的下载计划 |
| Kumo-Tabular | [nvidia/Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) | small / medium / large 的分类、回归权重计划 |
| TabPFN-3.5 | [Prior-Labs/tabpfn_3_5](https://huggingface.co/Prior-Labs/tabpfn_3_5) | 固定权重与配置下载计划 |
| LimiX-2 | [stable-ai/LimiX-2](https://huggingface.co/stable-ai/LimiX-2) | 固定权重与配置下载计划；必要时独立 uv 项目 |

每个来源使用核实后的 commit revision，而不假设某个发布 tag 存在。不把所有模型依赖一次塞入主环境，也不提前断言参数量、许可证、架构瓶颈或“最新版本”。接入每个模型时再检查对应代码、权重许可及 API，记录实际依赖与支持的任务类型。

## 三套基准的准备边界

- TabArena-v0.1：按[官方最小示例](https://github.com/autogluon/tabarena/blob/main/examples/advanced/run_get_tabarena_datasets_from_openml.py)，使用 OpenML 套件 tabarena-v0.1 获取任务与官方外层折索引。准备步骤保存 suite ID、task ID、dataset ID/version 和划分校验值，不下载方法预测缓存，不安装完整 AutoGluon。
- BeyondArena：固定 [HF 数据仓库](https://huggingface.co/datasets/TabArena/BeyondArena) revision，按任务下载整个目录，保留原始 dtype、目标、时间/分组信息和官方划分。只下载 Parquet 或只把它读为一个 train split 都不足以复现官方协议。
- TALENT：从[官方 HF 仓库](https://huggingface.co/datasets/LAMDA-Tabular/TALENT)仅选择 benchmark_dataset.zip，不下载训练动态日志。准备命令先落盘原始压缩包；后续显式解压、扫描实际任务并保留其 train/val/test 划分。不能在未扫描前保证该历史压缩包包含所有后续 Large 数据。

准备命令默认只打印下载计划，--execute 才落盘：

```bash
source .env
uv run --locked tfm-prepare models tabicl
uv run --locked tfm-prepare models tabicl --execute
uv run --locked tfm-prepare datasets beyondarena --task blood_transfusion --execute
uv run --locked tfm-prepare datasets tabarena
uv run --locked tfm-prepare datasets tabarena --task <官方任务ID> --execute
uv run --locked tfm-prepare datasets talent
uv run --locked tfm-prepare datasets talent --execute
uv run --locked tfm-prepare unpack-talent
uv run --locked tfm-prepare catalog
```

下载计划会列出文件与总字节数。资源收据保存实际 revision 和本地文件校验值。重复执行按固定 revision 复用缓存；可以按需准备更多任务。

catalog.parquet 索引当前已准备的任务，不把未下载的任务算成已就绪。包含 suite、task_id、行列数、任务类型、split_type、has_text 和本地位置。无法可靠判断的模态保留空值，不能当作“无文本”自动加入公平比较。大型数据下载缓存和模型缓存由 .env 显式重定向。

## 评测分级

configs/experiments/tiers.yaml 是选择计划，尚不是全量评测执行器：

- tier0_smoke：从真实表中选 8 个小规模候选，先确认分类/回归、类别特征和官方划分均可加载，再作为日常回归集。运行时长由实测决定，20 万行以上的压测移至 tier1。
- tier1_pareto：TabArena-Lite 的首 repeat/首 fold，以及后续核实的 TALENT-Large 与 BeyondArena 非文本大表。Elo 必须按相同任务、缺失结果处理和对手集合计算，不能只拿外部 leaderboard 摘要直接对齐；延迟还须匹配硬件与预测批量。
- tier2_full：三套基准按各自协议独立汇报。不同套件可能包含相同原始数据，名义任务数之和不代表同等数量的独立数据集，分析时记录重叠。

合成形状输入只用于控制计算形状，真实表用于任务质量。文本特征、temporal/grouped 划分与 IID 分开处理，不能为统一接口而随机重划分。TALENT 组装器将 N_* 与 C_* 合成 DataFrame 并保留类型，独立返回 train/val/test，验证集不默认并入训练集。对象型类别数组仅从经过收据校验的可信官方压缩包加载。完整 TALENT 模型评测入口后续接入。
