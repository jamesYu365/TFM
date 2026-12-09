# 资源准备与验证

日期：2026-12-09。下载和独立资源审计均已完成。本报告记录资源准备当时的文件验证：当时 GPU 基线仅覆盖 TabICLv2 分类。之后五模型分类、回归适配已接入通用效果评测，见 [运行说明](../docs/development.md#通用效果评测)。

## 存放方式

资源直接保存在 `/data/yubin/projects/TFM/` 下的实体目录，不使用软链接：

```text
TFM/
├── data/       # 三套基准、原始下载、索引、收据与下载日志
├── models/     # 固定版本的上游权重与模型配置
└── outputs/    # 实验结果与 profiling
```

三者均由 Git 忽略。GitHub 保存代码、锁文件、资源来源配置和本报告，不备份这些资源。环境、uv 缓存与编译临时目录继续保存在 NVMe。`.env` 已更新为项目内路径，历史运行元数据保留当时路径。

## 模型

所有 revision 均为 Hugging Face commit；完整来源与文件选择见 [resources.yaml](../configs/resources.yaml)。共 14 份 checkpoint，连同所选配置等文件共 8,583,315,323 字节。

| 模型 | 本地目录（相对 models/） | checkpoint 数 | revision |
| --- | --- | ---: | --- |
| TabICLv2 | tabicl/v2-20260212 | 2：分类、回归 | `4dcd344ece2c00be9e831fdd35bed57b5ad83e19` |
| Causilo 1.5 | causilo/v1.5-44bd17de | 2：分类、回归 | `44bd17de30a947b53d5e2a4f3824b892cf4b10b2` |
| Kumo-Tabular | kumo_tabular/c5893d41 | 6：三个尺寸各含分类、回归 | `c5893d418e162b9f841ae179dc767afefff73831` |
| TabPFN-3.5 | tabpfn/v3.5-06bf2ba3 | 3：standard、multiclass、fast | `06bf2ba35c80a92a3b9abb436b99cf49e7a0365e` |
| LimiX-2 | limix/v2-de07b679 | 1 | `de07b679e74a41b50b9de18251a8fa245e537440` |

下载阶段核对上游长度和可用的 LFS SHA256；独立审计再次核对每份收据的本地 SHA256、safetensors 头与张量范围，以及 Torch ZIP checkpoint 索引。此过程没有执行 checkpoint 中的 pickle，也不等于完成全部模型的加载或预测验证。

## 数据

| 基准 | 就绪范围 | 本地目录（相对 data/） | 验证 |
| --- | --- | --- | --- |
| TabArena-v0.1 | OpenML suite 457 的 51 个任务 | tabarena_v0.1 | 特征、目标摘要及行数；816 组官方外层 train/test 索引 |
| BeyondArena | 142 张表，完整 873 个文件，含 16 份文本嵌入缓存 | beyond_arena | 全部文件摘要、目标列存在性、3,722 组官方 train/test 索引 |
| TALENT Basic | 300 个任务：120 二分类、80 多分类、100 回归 | talent/basic | train/val/test 数组头、形状与元数据行列数；固定 dtype 文件长度 |
| TALENT Large | 22 个任务：7 二分类、9 多分类、6 回归 | talent/large | 各任务收据、逐文件摘要及数组形状 |

TabArena 与 BeyondArena 的所有已准备划分均通过整数类型、非空、边界、重复索引和 train/test 不相交检查。保留上游协议，不重新随机划分。

BeyondArena 固定 revision `2ecfe882ccfb814fc27c4de10a64ceefd5d7655c`，完整所选文件共 11,074,260,499 字节。索引按上游明确标签标记 104 个 IID、20 个 temporal、18 个 grouped 任务；文本标记为 16 个 true、108 个 false、18 个未知。未知模态不可自动当作无文本。

TALENT Basic 来自 `LAMDA-Tabular/TALENT` 的 revision `7bd276bcb7f6b4c0998025855528bd76bd88f13d`，以 `dataset-latest.zip` 为准。此前的 `benchmark_dataset.zip` 及其 extracted 目录保留为历史资源，其任务类型分布不同，不纳入正式索引。官方 Basic 中 111 个任务含 object 数组，已实际加载验证兼容性；数值特征和回归标签保持数值类型，类别特征保持类别类型。

TALENT Large 从[官方南大公开分享](https://box.nju.edu.cn/d/b7b23a19ee054aaba7b6/)的 `/datasets-talent-large/` 下载，共 5,533,127,117 字节。该源没有 Git revision 或上游 SHA256，因此保存来源路径、修改时间、长度与本地 SHA256；本地摘要用于后续完整性检查，不宣称拥有上游摘要校验。

`data/catalog.parquet` 共 515 条套件任务记录（51 + 142 + 300 + 22）。不同套件可能使用相同原始数据，因此不能称为 515 个独立数据集。

## 复查与使用

```bash
source .env
uv run --locked python scripts/verify_resources.py
uv run --locked tfm-prepare catalog
```

完整审计结果为 `data/resource-inventory.json`，日志为 `data/resource-verification.log`；逐资源收据记录来源与摘要。下载优先采用配置中的 HF 镜像，使用有限并发、断点复用和限流退避；没有关闭 TLS 或内容校验。重新下载前可先用不带 `--execute` 的准备命令查看计划，见 [模型与数据文档](../docs/models-and-data.md)。

资源准备阶段的代码验证：19 项本地测试通过，Ruff 检查及格式检查通过。之后已新增五模型评测入口；完整基准评测尚未全部执行，训练与蒸馏尚未实现。
