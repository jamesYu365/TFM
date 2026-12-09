# 模型资源与公开基准

2026-12-09 核实。5 个模型家族与三套完整基准已准备，见 [资源报告](../reports/resources.md)。五模型分类、回归已接入通用评测，并完成 8 个任务的严格对比，见 [评测报告](../reports/evaluation.md)。资源版本见 configs/resources.yaml；完整基准尚未全部执行。

## 模型

| 家族 | 固定来源 | 本次范围 |
| --- | --- | --- |
| TabICLv2 | [jingang/TabICL](https://huggingface.co/jingang/TabICL) | 分类、回归均已实测，E8 |
| Causilo 1.5 | [nums-ai/causilo-1.5](https://huggingface.co/nums-ai/causilo-1.5) | 分类、回归均已实测，E8 |
| Kumo-Tabular | [nvidia/Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) | 三尺寸权重就绪，本轮实测 large 分类、回归，E8 |
| TabPFN-3.5 | [Prior-Labs/tabpfn_3_5](https://huggingface.co/Prior-Labs/tabpfn_3_5) | 三份权重就绪，本轮实测 standard 分类、回归，E8 |
| LimiX-2 | [stable-ai/LimiX-2](https://huggingface.co/stable-ai/LimiX-2) | 分类、回归均已实测，使用默认配置前 8 条 pipeline |

每个来源使用核实后的 commit revision，而不假设某个发布 tag 存在。不把所有模型依赖一次塞入主环境，也不提前断言参数量、许可证、架构瓶颈或“最新版本”。接入每个模型时再检查对应代码、权重许可及 API，记录实际依赖与支持的任务类型。

## 三套基准的准备边界

- TabArena-v0.1：按[官方最小示例](https://github.com/autogluon/tabarena/blob/main/examples/advanced/run_get_tabarena_datasets_from_openml.py)，使用 OpenML 套件 tabarena-v0.1 获取任务与官方外层折索引。准备步骤保存 suite ID、task ID、dataset ID/version 和划分校验值，不下载方法预测缓存，不安装完整 AutoGluon。
- BeyondArena：固定 [HF 数据仓库](https://huggingface.co/datasets/TabArena/BeyondArena) revision，按任务下载整个目录，保留原始 dtype、目标、时间/分组信息和官方划分。只下载 Parquet 或只把它读为一个 train split 都不足以复现官方协议。
- TALENT Basic：从[官方 HF 仓库](https://huggingface.co/datasets/LAMDA-Tabular/TALENT)固定 revision 下载 dataset-latest.zip，解压到 data/talent/basic，保留原始 train/val/test。已核对新版为 120 个二分类、80 个多分类、100 个回归。历史 benchmark_dataset.zip 虽也有 300 个任务，但分布为 101/80/119，保留在 raw 与 extracted 目录作为历史资源，不纳入新版索引。不下载训练动态日志。
- TALENT Large：使用官方 TALENT README 链接的[南大公开镜像](https://box.nju.edu.cn/d/b7b23a19ee054aaba7b6/)，只下载 datasets-talent-large 中 22 个任务的数组与 info.json，跳过训练结果等其他目录。保存来源路径、修改时间、文件长度和本地 SHA256，并检查实际数组行列数；该发布方式不提供 Git revision 或上游 SHA256，不能把本地摘要描述为上游签名。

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
uv run --locked tfm-prepare datasets talent-large --execute
uv run --locked tfm-prepare catalog
```

下载计划会列出文件与总字节数。资源收据保存实际 revision 和本地文件校验值。重复执行按固定 revision 复用缓存；可以按需准备更多任务。

当前用户选择镜像优先，.env 配置 HF_ENDPOINT=https://hf-mirror.com。可用 `uv run --locked python scripts/prepare_parallel.py --workers 3` 并行准备剩余模型与 BeyondArena；每个任务最多两个 Hub 文件下载，支持元数据缓存和限流退避。TALENT-Large 按任务加锁并发下载。网络代理不可用时，仅在下载子进程中移除相关代理变量，不修改系统配置。

数据、权重和产物直接存放在项目内 data/、models/、outputs/ 实体目录，Git 忽略这些内容。元数据、收据、下载日志与 resource-inventory.json 保存在 data 内，源码仓库只保留配置、脚本与筛选后的报告。

catalog.parquet 索引当前已准备的任务，不把未下载的任务算成已就绪。包含 suite、task_id、行列数、任务类型、split_type、has_text 和本地位置。无法可靠判断的模态保留空值，不能当作“无文本”自动加入公平比较。大型数据下载缓存和模型缓存由 .env 显式重定向。

下载全部完成后运行 `uv run --locked python scripts/verify_resources.py`，独立验证模型文件、表格、数组和全部官方划分。该步骤验证资源文件可用性，推理适配与真实模型运行按各自垂直切片验证。

## 评测分级

configs/experiments/tiers.yaml 同时保存通用效果评测配置和后续选择计划。tfm-evaluate 共用一套入口与运行目录，支持扩大任务范围和续跑；完整基准尚未全部执行：

- tier0_smoke：从真实表中选 8 个小规模候选，先确认分类/回归、类别特征和官方划分均可加载，再作为日常回归集。运行时长由实测决定，20 万行以上的压测移至 tier1。
- tier1_pareto：TabArena-Lite 的首 repeat/首 fold，以及后续核实的 TALENT-Large 与 BeyondArena 非文本大表。Elo 必须按相同任务、缺失结果处理和对手集合计算，不能只拿外部 leaderboard 摘要直接对齐；延迟还须匹配硬件与预测批量。
- tier2_full：三套基准按各自协议独立汇报。不同套件可能包含相同原始数据，名义任务数之和不代表同等数量的独立数据集，分析时记录重叠。

合成形状输入只用于控制计算形状，真实表用于任务质量。文本特征、temporal/grouped 划分与 IID 分开处理，不能为统一接口而随机重划分。TALENT 组装器将 N_* 与 C_* 合成 DataFrame 并保留类型，独立返回 train/val/test，验证集不默认并入训练集。对象型数组仅从经过校验的可信官方发布资源加载；N 数值列与回归标签转换为数值类型，C 保留类别类型。通用入口已提供 TALENT 读取；完整 TALENT 五模型评测尚未执行。
