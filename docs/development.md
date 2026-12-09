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

## 开发检查

```bash
source .env
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
uv run --locked pre-commit install
```

钩子从当前 shell 继承 uv 路径与环境变量，因此提交前也要 source .env。新测试围绕数据划分、资源来源、代码快照或真实数值行为，不为了目录占位增加测试。

## 数据与模型

tfm-prepare 默认打印文件列表与体积，--execute 才下载。prepare 完成后写入实际 revision 和 SHA256 收据；不完整下载不会写入成功收据。连接中断可重跑，固定资源会复用已下载文件。

大文件下载不得关闭哈希或证书校验。若网络会提前截断大响应，可按原始 URL 分段续传，但必须校验 Content-Range、最终文件长度及完整 SHA256，再交给 uv 或资源加载器。

本机下载使用 HF_ENDPOINT 指定的镜像，并关闭 Xet 以使用 HTTP 断点续传。TFM_DOWNLOAD_DIRECT=1 让 tfm-prepare 仅在自身进程中忽略继承的代理，避免失效的本地代理阻断镜像与 OpenML；不会更改系统或调用 shell。若其他机器必须经代理下载，可不设置该变量。

TALENT 原始压缩包与提取目录分离；unpack-talent 校验下载收据并拒绝覆盖既有目录。不要手工合并 train/val/test。catalog 只描述已经准备的数据，不代表整个套件已经就绪。

## 实验

探索：tfm-benchmark 默认保存脏工作区补丁和必要未跟踪源码；--sweep-id 可把相关单点结果归在一起。当前汇总写入是单进程设计，不从多个独立进程同时写同一个 sweep。

正式基线：提交代码，确认 git status 干净后运行 --strict。资源收据、模型 revision、官方划分、运行配置和原始计时随结果关联。--profile 额外采集一次独立 trace，不把 profiler 的时间混入正常延迟数组。

完整产物在 outputs/<sweep_id>/<run_id>，只将筛选后的指标与结论写入 reports。报告必须注明任务、repeat/fold、输入形状、ensemble、dtype、硬件和测量口径。首个切片不能代表整个基准的精度或性能。
