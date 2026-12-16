# InferRSI-Serving 项目交接

本文记录 2026-12-15 的项目状态，供接手的工程师或 Agent 使用。执行前以当前 Git 状态、目标容器和用户最新指令为准。

## 1. 从这里开始

- 项目目录是 `/home/tk/work_new/InferRSI-Serving`。交接时 HEAD 为 `8e5034831df098dd0b2cf66bdff5df927d745d05`，分支 `master` 相对 `origin/master` 领先 3 个提交。先运行 `git status -sb` 和 `git log -5 --oneline`，避免覆盖后续改动。
- 当前主计划是 `/home/tk/work_new/tmp.md`，重点读第 2 至 5 章、第 8 章和附录 A。此文件位于项目 Git 仓库之外，修改不会随项目提交。
- 项目入口为 [AGENTS.md](../AGENTS.md) 和 [.agents/skills/serving-optimization/SKILL.md](../.agents/skills/serving-optimization/SKILL.md)。按阶段加载对应文件，完整操作参数见 [README.md](../README.md)。
- 本次任务是实现单节点 MetaX + SGLang 部署搜索，复用 InferRSI 并保持本项目独立。运行时代码和 Eager 工具已放在项目内。可选 MindIE Agent 位于 `third_party/mindie-agent`。外部参考库供研发时查阅，部署流程不应依赖这些工作区路径。
- 最新代码尚未完成新版 Claude 真机端到端验收。已有单元测试、离线回放及历史真机证据，适用范围见第 8 节。

## 2. 已确认的用户要求

一次任务的 GPU 集合和数量固定，所有候选使用同一配额。可搜索单实例、多实例副本和 PD 分离，前提是模型、框架、设备及实际资源支持。各 worker 和入口组成完整部署，性能从统一入口衡量。先对分配的卡检查进程与利用率，不能终止无关服务。

Agent 在一次会话内自主调研、测量、判断和推进。遇到可恢复失败时清理自己启动的进程，剪掉保留失败条件的后代，继续独立方向。未知 env 组合崩溃时通常跳过调试，只有组合价值高、责任项不明且低成本检查可能挽救时才考虑有限定位。不要把本项目做成通用调试框架，也不要过度防御。

搜索先过 SLA 再比整套吞吐。只有满足全部验收 SLA 的配置才按吞吐排名；为了压 TPOT 而限制并发（如 max_running_requests）或使用 MTP 导致吞吐/并发低于未过 SLA 的父配置时，不能据此排除，应保留并做正式 L3 与精度验证。c10、c40 是调研后的候选探点，需按实际设备、模型、副本数、长度和负载调整。L2 必须同时覆盖短上下文和较长上下文，例如 1k 和 8k 输入（输出长度足够观察稳定 decode），不能用单个短输入点做全局判断。高并发 OOM 或 L2 SLA 不达标首先是该压力点的观察，不自动否定整个配置；正式 L3 失败才是否决依据。可比实验中某分支持续退化且无其他收益时可以剪枝。L1 是功能测试，L2 是快速性能探索，L3 是独立正式复测。长上下文按模型和任务能力验证，例如 200k，不能在模型不支持时生搬硬套。

`--max-running-requests` 在 baseline、topology、environment 阶段保持目标默认，不在这些阶段显式调整；admission limit 搜索只在 Phase 3 CLI 阶段进行（本任务的 topology/env 候选均未显式设置该参数，MTP 启动日志中的 11 来自默认值 48 被 mamba cache=59 自动限制的结果）。

MTP/投机解码或 Graph 的 L1 输出哈希与未投机基线不同，可能来自 verify 路径和批处理浮点顺序变化，不能只看哈希就判正确性失败或设置 unresolved 后淘汰；应按输入/采样/边界参考检查和 GSM8K 复核，记录复核结论，确认数值或状态错误才阻断晋升。

## 3. 搜索与精度的阶段边界

| 阶段 | 交接内容及最低覆盖 |
| --- | --- |
| Phase 0 | 调研设备、模型、版本与负载，构造可运行部署。通过必要 L1、可比 L2 后跑固定 GSM8K 200 题，作为永久精度锚点。 |
| Phase 1 | 联合搜索算子库、拓扑、Graph、MTP 等会改变执行路径的选择。基线外至少两个有效候选，覆盖可行形态。可行 PD 分别考察 P、D 变化和交互。冻结优选路径后测试 200 题。 |
| Phase 2 | 对 Phase 1 优选部署的代表路径进行 Eager Profile，或复用匹配的可信清单。逐 worker、阶段、rank 和 ID 追源码、替代实现与门控。只测试绑定已观测计算路径的 env。至少两个独立方向达到可比 L2，兼容方向可合批。可调的 PD 两侧均要覆盖。阶段赢家再测 200 题。 |
| Phase 3 | 保持已选执行路径与 env，针对瓶颈测试至少两个有效服务端调度或容量配置。赢家测 200 题。 |
| Final | 从新服务分别完成基线和最佳有效挑战者的所有 L3 与各 200 题。没有独立挑战者时报告 `missing_challenger`，只留基线参考。 |

上述数值是下限。达到后仍有高价值方向和资源就继续。启动失败、改名、重复默认值、未生效设置和不可比负载不计数。`needs_research` 的退出码为 1，读取输出中的阶段和缺口，保持同一 task，在原运行根目录新建同级 trial，继续调研及复核。`trial --checkpoint`、`--accuracy-only` 或预写 `optimize` 的收尾会核对覆盖。确实受限时记录具体原因和排除证据，winner checkpoint 可使用 `--limited-reason`，预写计划使用 `limited_reasons`。受限结论保留缺口，可能显示 `selected_limited`。

固定 200 题使用项目内的 GSM8K main/test 题单，原始 revision、抽样和许可见 `inferrsi_serving/data/`。每题 0.5 个百分点。始终比较 Phase 0，差不超过 2 题属于工程容忍范围。超过 2 题需相同协议下基线与候选配对复测，确认下降则回退，矛盾或未完成则保持未决。截断、空响应和请求失败不能算完整验收。冻结模型、tokenizer、模板、采样、seed、并发和生成上限，Thinking 与采样根据目标模型实际支持情况配置。常规候选以 L1/L2 快速筛选，不为每个候选跑全量精度。

### Phase 2 的两轮复核

先完成全量算子归因、候选、排除项和组合草案。其他子代理互相全量 review，或由独立新子代理全审。每个 worker 的 `attribution/*.json` 和 `peer.json` 完整后运行 `bash scripts/test-phase2.sh peer "$worker"`，产出 `PEER.md`。主 Agent 读取归因与 peer 合并结果，亲自逐组核对后写 `lead.json`，再运行 `bash scripts/test-phase2.sh review "$worker" "$worker/peer.json" "$worker/lead.json"`。peer 的 `env` 列出实际审过的变量，lead 的 `env` 列出批准项，引用的 ID 必须在两者交集中。调优、初始化、未归属行仍需审阅，但不算稳态搜索方向。真实门控以代码和实际版本为准，注释、分组、commit 标题只能作线索。

高确定性、兼容且有收益依据的多个变量优先合批。PD 下逐角色下发完整覆盖。同一角色发生冲突时拒绝，同名变量在不同角色可以取不同值。第一批失败后恢复可用父配置并继续独立批次。

## 4. 代码和文件地图

| 文件或目录 | 职责 |
| --- | --- |
| `inferrsi_serving/__main__.py` | `discover`、`trial`、`profile`、`report`、`optimize`、`env-history` 等入口。 |
| `inferrsi_serving/workflow.py` | 固定卡部署、服务启动与就绪、原生 benchmark、精度测量、进程组清理和结果落盘。 |
| `inferrsi_serving/optimize.py` | 预写提案顺序执行、角色 env 合批、失败分支处理、阶段 checkpoint、Final。Agent 自主研究时也可调用 `trial`。 |
| `inferrsi_serving/coverage.py` | 部署身份、有效覆盖、路径交互、Eager 证据和阶段边界检查。 |
| `inferrsi_serving/accuracy.py`、`gsm8k.py` | 固定锚点、配对裁决、题单请求、计分和结果记录。 |
| `inferrsi_serving/benchmark.py` | SGLang client 命令、冷暖设置、结果标准化、SLA 与重复结果聚合。 |
| `inferrsi_serving/profile.py`、`inferrsi_serving/eager/` | 项目自带 Eager 抓取、trace 解析、源码扫描及复核报告。 |
| `.agents/skills/serving-optimization/stages/` | 按阶段加载的任务指导、完整 review 和精度协议。 |
| `scripts/test-phase2.sh` | 本地回归、trace 回放、peer/review 校验和 live profile 入口。 |
| `scripts/update-claude.sh` | 安装项目和刷新 Claude 项目内 Skill，输出提交、路径及 SHA-256。 |
| `tests/` | 工作流、覆盖、Eager、精度与报告回归测试。 |

复用来源包括 InferRSI 提交 `d5aea4b75819707ead399a9304864a255d012c4b` 的服务进程生命周期、MetaX 探测、SGLang benchmark 和指标记录能力。具体来源见项目 README 的 provenance 表。Eager 脚本由用户提供的捕获工具复制并改造，保留原有工具入口。不要创建另一套重复的抓取和测量框架。

近期提交中，`faac488` 加强基于路径的 env 调研和 L1 缓存隔离，`9016752` 引入阶段边界、GSM8K、角色合批、采集分类和复核材料，`8e50348` 增加搜索下限核对、继续研究状态和 reviewed Eager 证据检查。完整历史以 `git log` 为准。

## 5. Claude 的安装、配置和启动

每次新验收使用全新 Claude 会话，首先由 Claude 执行项目安装。不要 resume 旧会话。脚本会将 `.claude/skills/serving-optimization` 指向项目内 Skill，并在项目 `.venv` 中 editable 安装。

```bash
cd /home/tk/work_new/InferRSI-Serving
export PIP_PYTHON=/home/tk/work_new/.venvs/inferrsi/bin/python
bash scripts/update-claude.sh
```

若项目 `.venv` 自带 pip，`PIP_PYTHON` 可省略。检查脚本打印的 HEAD、`.venv/bin/inferrsi-serving`、`inferrsi_serving.__file__`、Skill realpath 和所有阶段文件 SHA-256。确认实际加载的是当前 checkout。当前安装记录保存在 `runs/install-8e50348/install.log`。

用户提供的服务端配置如下。服务端模型列表会变化，先查询再填写实际可用模型。2026-12-15 的 `/v1/models` 返回 `deepseek-v41-flash-1214`，早先指定的 `deepseek-v41-flash-1017` 当时不可用。模型后缀与实际服务能力也要按现场验证。

```bash
export ANTHROPIC_BASE_URL='http://18000.s-20261010164114-5tlvk.ailab-sys.pjh-service.org.cn'
export ANTHROPIC_AUTH_TOKEN='no-auth'
curl -sS "$ANTHROPIC_BASE_URL/v1/models"
claude --model 'deepseek-v41-flash-1214[1m]' --autocompact 640k --effort max --allow-dangerously-skip-permissions
```

交互会话中，第一条任务明确要求先执行 `bash scripts/update-claude.sh`，确认提交和 Skill 指纹，再加载项目 Skill。后台长任务可参照 `runs/sage-faac488/start.sh` 的 `claude -p ... --output-format stream-json --verbose < task.md > trace.jsonl 2>stderr.log` 模式，在独立 `tmux` 会话启动，并将退出码和结束标记写入该次新目录。按用户要求写清目标、模型、固定卡、阶段验收、不中途退出、产物目录和清理要求，让 Claude 自主搜索。后台运行后按用户指定的时间查看结果，避免用旧轨迹冒充新测试。`--allow-dangerously-skip-permissions` 是用户提供的运行参数，仅在已授权的测试环境使用。

任务说明应要求 Claude 先调研后搜索，Phase 1 覆盖可行执行路径，Phase 2 从 Eager 清单出发，完整执行子代理复核和主 Agent 复核，阶段赢家进行 GSM8K，最终完成独立 L3 和清理。记录每次请求、参数、失败、未测项及阶段 handoff，结束后对照 `tmp.md` 逐项审轨迹。历史 `docs/*task.md` 对应旧版桥接或任务，文件开头已标注，不能直接当作新版 E2E 任务。

## 6. 真机环境与测试操作

用户授权目标为 `10.201.6.8`，SSH 配置位于 Windows 路径 `C:\\Users\\kezengxiang\\.ssh`，容器名为 `kezengxiang_sglang`。历史桥接代码示例是 `runs/gsm-live/remote.py`，使用 `ssh.exe -F C:\\Users\\kezengxiang\\.ssh\\config` 和 `docker exec -i`。其中 `upload` 会将项目 Python、内置题单及测试复制到远端临时目录，`exec` 在该目录的 `/opt/conda/bin/python` 下执行标准输入脚本。`runs/` 被 Git 忽略，路径和远端临时目录并非长期接口。

历史 Sage 试验使用 GPU 6、7，先核查对应卡的 `mx-smi --show-process -i N` 和 `mx-smi --show-usage -i N`。试验配置设置 `require_idle_gpus: true`，每次启动前重复检查。用户还曾要求两卡后测试八卡，但八卡必须全空闲才可启动。任何其他卡的已有服务不属于本次清理范围。只清理由当前部署记录明确拥有的进程组，保留 cleanup 证据并复查设备占用。

用户指定 Sage 模型 `/mnt2/models/Sage-A1.5`。此前发现该目录不完整，历史单次验证实际使用 `/mnt2/models/Sage-A1.5-modelscope`，目标 SGLang 源为 `/mnt2/kezengxiang/sglang-release-v0.5.21/python`，Python 为 `/opt/conda/bin/python`。下一次必须重新核验两个目录、权重与版本，明确记下真实使用路径，不能无说明地替换用户指定模型。历史任务还使用过 `/mnt2/models/Qwen3-30B-A3B-Instruct-2507`，这属于另一组测试。

在仓库根目录执行 `bash scripts/test-phase2.sh` 可运行项目回归。`bash scripts/test-phase2.sh replay OUTPUT TRACE...` 回放已有 trace。真机 profile 用 `bash scripts/test-phase2.sh live --task TASK --candidate CANDIDATE --output DIR`，使用当前目标解释器、空闲卡和全新目录。正式 E2E 应由新安装的 Claude 实际推进全流程，并保存可审轨迹，不能把本地 mock 测试算作真机流程。

## 7. 测量口径和产物

`startup_seconds` 单列进程启动至就绪。L1、预热、正式计时和 GSM8K 分开。显式 `cache_mode=warm` 时逐 worker 预清后执行客户端预热并保留状态。`cold` 在预热后由 SGLang client 请求清缓存，再开始计时。这里的 cold 指前缀状态，进程已预热。确认实际客户端与 router 支持，尤其是多角色。固定请求内容、长度、seed、并发、到达模式、预热数、顺序和缓存条件。固定速率与突发分别比较。短窗口标记为 `short_window`，不能凭单次短测声称稳定收益。需要复测时可设 `final_repeats=2`，交替 AB、BA，报告中位数、范围及通过次数，保留失败轮次。

每个 trial 通常含 `deployment.json`、worker 和 benchmark 日志、`benchmark-*.jsonl`、`results.json`、`trial.json`。精度产生 `gsm8k-protocol.json`、`gsm8k.jsonl` 和 `gsm8k.json`。阶段和最终记录在各自运行目录的 `progress.json`、`report.json` 或 Agent 的 `progress.md`。实际命令、模型、源码、卡位、env、L1/L2/L3 和 cleanup 均须能回查。Profile 入口产出 `capture.json`、`traces/`、各 worker 的 `inventory/`、归因和两轮 review 文件。

## 8. 已验证事实与不能外推的结论

- `8e50348` 本地和目标容器各完成 58 项测试。`runs/install-8e50348/regression.log` 记录 Claude 重装后的本地结果，目标容器使用项目副本运行同一测试。
- 新版 Claude 离线会话先执行安装，再验证提交、包路径和 10 个 Skill 文件指纹。退出码 0。任务、轨迹、日志、结果分别在 `runs/install-8e50348/task.md`、`trace.jsonl`、`install.log`、`regression.log`。这是离线复核，未跑 GPU E2E。
- Sage 历史 Eager inventory 共 450 行、20,431 次 kernel 调用，其中明确自动调优 4 行、11,841 次调用。历史 peer 为 160 组，单条覆盖 450 行的 lead 结论被新版分组检查拒绝。参见 `runs/sage-faac488/phase2-baseline/` 和 `phase2-peer.json`、`phase2-lead.json`。
- `runs/gsm-live/result.log` 是另一次双卡 Sage 基线实机试验，使用 `Sage-A1.5-modelscope`。L1 basic、multi、200k 及 L2 c8 完成，GSM8K 192/200，零截断，精度约 2397 秒，部署总耗时约 2962 秒，cleanup 成功。这是单个基线，不能证明阶段精度一致性或完整搜索成功。
- `runs/sage-faac488/conclusion.md` 是旧提交与旧任务下的历史结果。Final 中 graph 候选 interactive-rate2 的 TPOT p50 为 19.07 ms、吞吐 243.59 tok/s，throughput-rate4 的 TPOT p50 为 36.69 ms、吞吐 468.67 tok/s，后者未达当时 SLA。旧报告得出的最终结论是无满足全部 L3 SLA 的部署，未完成新版 GSM8K 流程，不可当作当前版本完整验收。
- 旧 Sage 报告对瓶颈、PD 可行性和全量复核的判断需要复核。尤其不能把历史单条 lead 覆盖认作符合当前两轮复审要求。旧结论中的硬件或性能推断是当时 Agent 的判断，不等同当前真实验证。
- `runs/qwen4-opt/QWEN4-STEP-BY-STEP.md` 与 `QWEN4-OPTIMIZATION.md` 是另一项测试的详细轨迹，用于学习多场景、Graph/MTP 交互、冷暖结果和失败剪枝，不能把其参数收益迁移为 Sage 的实测值。

## 9. 已知问题与待办

1. Claude 离线 review 指出 `--limited-reason` 当前只检查非空，代码不会验证说明是否具体或证据路径是否存在。文档要求写清原因与证据，执行时需要主 Agent 审核。是否修改代码应基于真实任务判断，避免把泛化搜索变成复杂审批机制。原报告在 `runs/install-8e50348/trace.jsonl` 的 `type=result` 条目。
2. Graph/MTP 四角覆盖主要依赖任务的 `path_comparisons`，需要 Agent 在 Phase 0/1 调研后填写实际有价值、受目标版本支持的开关。代码不会自动穷举所有可能路径。env 的语义可达性依赖真实源码和两轮审阅，不能只凭 ID 与变量名的格式校验声称命中。
3. 未对 `8e50348` 运行新的 Claude 全流程真机 E2E，也未证明新版 PD 合批、双侧调优、每阶段 GSM8K 与 Final 在目标硬件上全部打通。用户希望逐环节真机验证，下一次应从新会话重装开始，具体卡位先检查空闲，完整记录并对照 Plan。
4. Sage 一轮 200 题曾耗时约 40 分钟。六个必需节点至少 1200 题次，异常配对复测另计。用 Phase 0 实耗动态预留，不靠缩题、截短输出或私自更换模型节省时间。
5. 独立安装包构建时 setuptools 对现有 `project.license` 表格式给出未来弃用提示。当前安装和测试已成功，后续升级打包配置时复核。
6. `tmp.md`、原始 InferRSI、历史 `runs/` 和远端临时目录均不随项目 Git 提交自动分发。交接或迁移时分别保存，需要时核对完整路径和许可证。

## 10. 外部资料索引

- `/home/tk/work_new/2026-12-11-inferrsi-workflow-audit.md`，原 InferRSI 架构和工作流审计。
- `/home/tk/work_new/InferRSI`，上游本地源码，按需查原实现与许可证。
- `/home/tk/work_new/data/AI-Infra-Auto-Driven-SKILLS/README.md`，benchmark、paired validation、profiler 等参考。重点看 `skills/llm-serving-auto-benchmark/` 与 `skills/llm-torch-profiler-analysis/`。不同框架的参数和缓存语义需在实际 SGLang 上核实。
- `/home/tk/work_new/metax_agent4kernel_all-master/SKILL_INDEX.md`，MetaX 硬件、算子、性能和 commit 调研索引。
- `/home/tk/work_new/EAT/third_party/mindie-agent`，用户曾提供的 MindIE 参考。项目独立副本在 `third_party/mindie-agent`。
- `/home/tk/work_new/metax_sglang`，可用于研究 MetaX SGLang 版本。实际部署优先核对目标容器运行的源码和版本。
- `runs/sage-faac488/SEARCH-PLAN-REVIEW.md`、`SAGE-STEP-BY-STEP.md`、`plan-audit.md`，Sage 历史轨迹与方案讨论。
- `runs/qwen4-opt/QWEN4-STEP-BY-STEP.md`，另一测试的详细参数、实验和分析。

以上绝对路径来自当前工作区，迁移后应重新定位。公开资料、历史结论和模型支持情况都要结合目标版本核实。
