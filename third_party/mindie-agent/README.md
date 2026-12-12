# MetaX MindIE

面向 MetaX MACA GPU 的研发辅助系统，核心为 **Profiler / Sim / Debugger** 三模块，共享数据契约与统一 CLI。

三个模块自包含：干净 checkout + `pip install -e .` 即可运行，不依赖 `vendor/`、上游源码或外部 skill 包。

## 安装

```bash
pip install -e .[dev]
```

Sim 的 C500/C600u/C600ul 实测校准 CSV 已随包放在
`src/metax_mindie/sim/data/mcoplib/`，`sim calibrate` 无需外部数据。

## 入口

```bash
metax-mindie profiler analyze ...
metax-mindie sim predict ...
metax-mindie debugger triage ...
```

每个模块也可直接运行：`metax-profiler`、`metax-sim`、`metax-debugger`。

## 接入 InferRSI

使用支持 MetaX 的 InferRSI，在查询时把本仓库指定为知识库。

```bash
inferrsi find "MetaX profiler simulator debugger" --backend metax \
  --skill-root "<mindie-agent-checkout>" --kinds skill --json
```

打开搜索结果的 `open_argv`，保留其中的来源路径和知识包修订。按需用
`read --resource docs/simulation-system.md` 等方式读取原 Wiki。文档分多次
返回时，用 `next_read_args` 续读。搜索和读取知识只需要 InferRSI。执行工具
命令时，再使用环境中安装的 `metax-mindie`。

## 目录

- `src/metax_mindie/contracts/` — 共享数据契约。
- `src/metax_mindie/profiler/` — trace 采集、解析、语义分块、对比与结构关联。
- `src/metax_mindie/sim/` — 硬件/算子目录、校准、成本预测与配置求解。
- `src/metax_mindie/debugger/` — 故障分诊、lockstep 差分、精度定位与复现 capsule。
- `src/metax_mindie/cli.py` — 统一 CLI。
- `docs/` — [Agent index](docs/INDEX.md)、架构、模块设计、数据契约、上游 provenance 与验证记录。
- `tests/` — 三模块测试、C550 实测输入与 trace fixture。
- `scripts/gates/` — functional smoke、契约 parity、凭据扫描。
- `scripts/run_local_tests.sh` — 本地测试与 gate 入口。

## 验证

```bash
PYTHONPATH=src python -m pytest tests
PYTHONPATH=src python scripts/gates/functional_smoke.py
PYTHONPATH=src python scripts/gates/contract_parity.py
PYTHONPATH=src python scripts/gates/credential_scan.py
```
