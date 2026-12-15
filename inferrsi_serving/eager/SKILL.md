---
name: sglang-eager-op-inventory
description: 在 MACA/NVIDIA 上用 eager 模式（关 CUDA Graph）分别抓 SGLang 的 prefill 与 decode 算子，自动重建算子→Python 代码位置（含自定义 op 与 flashinfer 内部 launch），并对环境变量做静态门控扫描和 A/B 差分验证。用于回答“某个 env 参数到底影响哪些算子、是否只适用于 PD/某个模型"，不依赖代码注释。
---

# SGLang eager 算子清单与环境变量核实

目标：把一次真实前向里的**每个算子**落到源码位置，并用 A/B 运行证明某个 env 参数/开关到底改变了什么；注释、分组标题、commit message 都只能当线索，不能当结论。

## 适用场景

- 想知道 `MX_*` / `SGLANG_OPT_*` / `SGLANG_*` 某个变量实际影响哪些 kernel。
- 想核实“这个优化只用于 PD 分离吗”“单实例能不能用”。
- 想给新模型/新版本建立算子基线，或对比两个 commit/镜像的算子差异。
- 需要 prefill 与 decode 分开的算子清单（两者 kernel 集合差别很大）。

## 核心原则

1. **eager 抓**：`--cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled`（旧版本用 `--disable-cuda-graph`）。开着 CUDA Graph 时 profiler 只能看到一次 graph launch，看不到内部算子。
2. **prefill/decode 分开**：用 SGLang 自带的 `profile_by_stage=true`，一次请求同时产出 `EXTEND` 与 `DECODE` 两个 trace。
3. **算子→代码靠栈，不靠猜**：MACA 的 torch 2.10 在 `with_stack=True` 时不写 `args.stack`，而是写 `python_function` 事件（`Python id` / `Python parent id`）。脚本按时间包含关系重建调用链，得到 `file(line): function`。
4. **部署搜索优先合批**。先在正式模式合测同一父配置、作用范围一致、确定性高、互不冲突且预期有收益的多个变量，共用一次启动、L1 和 L2。收益归整组。下文的单变量 A/B 仅用于需要单独核实因果或正确性的场景。仅当有价值的 env 组合崩溃且原因未知时才考虑低成本拆分。
5. **版本对齐**：仓库源码 ≠ 远端安装包。以实际运行的 `site-packages` 为准；本 skill 的所有源码证据都应来自运行环境。

## 脚本

所有脚本都在 `scripts/`，只依赖 Python 标准库；可单独调用，也可用 `run_all.sh` 串起来。

| 脚本 | 作用 |
|---|---|
| `launch_eager.py` | 启动/停止 eager SGLang 服务；自动识别新旧 eager flag；把命令、env、PID 落盘到 run 目录 |
| `capture_eager.py` | 调 `/start_profile` → 发一次长 prompt 请求 → `/stop_profile`；`num_steps` 控制每阶段抓几步 |
| `parse_trace.py` | trace → `op_inventory.csv/json`；恢复 Python 调用链；kernel→CPU op 用 correlation/External id，失败回退时间包含 |
| `diff_inventory.py` | 两份 inventory 的 A/B 差分；`--level family`（默认，紧凑）/ `code`（按代码点拆开，推荐用于 env 归因）/ `row`（精确到 shape） |
| `scan_env_gates.py` | 扫描 env 变量的所有读取点（`envs.X` / `get_bool_env_var("X")` / `os.getenv`），输出 file:line、上下文、默认值 |
| `make_report.py` | 由 inventory / diff / env 扫描生成 Markdown 报告 |
| `matrix_test.py` | 多模型/多 dtype/多量化矩阵：按 cases JSON 并行 launch→capture→stop→parse，失败也继续 |
| `summarize_inventories.py` | 汇总多个 case 的算子家族、覆盖率，生成 `summary.csv/md` 与 `family_matrix.md` |
| `run_all.sh` | 端到端：基线 →（可选）变体 → 解析 → 差分 → env 扫描 → 报告 |

### 最小用法

> `launch_eager.py` 默认用当前解释器（`sys.executable`）启动服务。MACA 镜像里通常是 `/opt/conda/bin/python`，必要时显式加 `--python /opt/conda/bin/python`，或先 `export PYTHON=/opt/conda/bin/python`（`run_all.sh` 会用它）。

```bash
# 0) MACA 环境（每次 shell 都要）
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:$LD_LIBRARY_PATH
export PATH=/opt/maca/bin:/opt/conda/bin:$PATH

# 1) 起 eager 服务（模型要能放进 GPU）
python scripts/launch_eager.py \
  --model-path /model2/Qwen3-8B --gpu 0 --port 30000 \
  --mem-fraction-static 0.85 --out-dir runs/qwen3/base --wait 900

# 2) 抓 prefill+decode（num_steps=4 表示每阶段约 4~5 步）
python scripts/capture_eager.py --base-url http://127.0.0.1:30000 \
  --out-dir runs/qwen3/base/traces --profile-id base --num-steps 4 \
  --prompt-reps 120 --max-new-tokens 8

# 3) 停服务
python scripts/launch_eager.py --out-dir runs/qwen3/base --stop

# 4) 解析
python scripts/parse_trace.py runs/qwen3/base/traces/*.trace.json.gz \
  --out-dir runs/qwen3/base/inventory

# 5) 静态看 env 变量被谁读
python scripts/scan_env_gates.py --env-var SGLANG_FORCE_FUSED_OP_BACKEND \
  --inventory runs/qwen3/base/inventory/op_inventory.json --ids "$observed_id" \
  --source-root /opt/conda/lib/python3.10/site-packages/sglang \
  --defaults-file /opt/conda/lib/python3.10/site-packages/sglang/srt/environ.py \
  --out runs/qwen3/env_gates

# 6) 生成报告
python scripts/make_report.py --inventory runs/qwen3/base/inventory/op_inventory.json \
  --env-report runs/qwen3/env_gates/env_gates.json --title "Qwen3-8B eager inventory" \
  --out runs/qwen3/REPORT.md
```

### A/B 差分（验证 env 变量）

```bash
# 变体：只改一个变量，其余启动参数完全一致
python scripts/launch_eager.py --model-path /model2/Qwen3-8B --gpu 0 --port 30001 \
  --mem-fraction-static 0.85 --out-dir runs/qwen3/variant --wait 900 \
  --env SGLANG_FORCE_FUSED_OP_BACKEND=torch
python scripts/capture_eager.py --base-url http://127.0.0.1:30001 \
  --out-dir runs/qwen3/variant/traces --profile-id variant --num-steps 4
python scripts/launch_eager.py --out-dir runs/qwen3/variant --stop
python scripts/parse_trace.py runs/qwen3/variant/traces/*.trace.json.gz \
  --out-dir runs/qwen3/variant/inventory
python scripts/diff_inventory.py \
  --baseline runs/qwen3/base/inventory/op_inventory.csv \
  --variant runs/qwen3/variant/inventory/op_inventory.csv \
  --level code --out runs/qwen3/diff
```

> 默认 `--level family` 只按 kernel 家族聚合，读起来紧凑，但会把不同代码点的同名 kernel 合并（例如 `aten::index_select` 在基线来自 embedding、在变体来自 native RoPE）。做 env 归因时用 `--level code`，它会额外按 `code_leaf` 拆开。

### 多模型 / 多精度 / 多量化矩阵

`matrix_test.py` 按 cases JSON 并行跑多个 case；`--max-parallel 2` 对应两张卡，每个 case 指定自己的 `gpu`/`port`。

```json
[
  {"name": "m0b8_bf16",  "model": "/model2/Qwen3.5-0.8B", "gpu": "0", "port": 30010,
   "dtype": "bfloat16", "mem_fraction": 0.5},
  {"name": "m4b_fp16",   "model": "/model2/Qwen3.5-4B",   "gpu": "1", "port": 30011,
   "dtype": "float16",  "mem_fraction": 0.6},
  {"name": "moe_tp2",    "model": "/model2/Qwen3-30B-A3B", "gpu": "0,1", "port": 30012,
   "tp": 2, "dtype": "bfloat16", "mem_fraction": 0.85}
]
```

```bash
python scripts/matrix_test.py --cases cases.json --out runs/matrix --max-parallel 2
python scripts/summarize_inventories.py --root runs/matrix
# → runs/matrix/summary/{summary.csv,summary.md,family_matrix.md}
```

可选字段：`quantization`、`kv_cache_dtype`、`server_args`（列表）、`env`（dict）、`num_steps`、`prompt_reps`、`max_new_tokens`、`wait`、`trust_remote_code`、`language_model_only`。失败会写进 `matrix_results.json` 和该 case 的 `case.json`，不会中断其他 case。

真机已验证（C550 × 2，SGLang 0.5.21 MACA）：

- Qwen3-8B bf16 TP1：77 行 / 2446 calls
- Qwen3-30B-A3B bf16 TP2（MoE）：120 行 / 4244 calls；TP0/TP1 call 总数一致
- 失败但已记录根因：Qwen3.5 FLA 共享内存超限、Qwen3-8B fp16 的 JIT `__macro_mxcc.h` 缺失、Intern-S1-mini 的 transformers remote-code 不兼容
- 量化：本机没有 MACA/SGLang 兼容的小型 w8a8/w4a8 checkpoint，未测

> 大 trace 性能：MoE decode 329k events，`parse_trace.py` 已把 `_innermost` 的 starts 预计算到每个 `(pid,tid)`，同一份 trace 约 7 秒；旧实现会数分钟不收敛。

> 量化是否可测取决于 checkpoint 格式：`--quantization` 只是把参数传给 SGLang，权重格式不被该版本支持时会在 launch 阶段失败；矩阵会记录失败原因，不会伪造成功。

### 一键跑

```bash
MODEL=/model2/Qwen3-8B OUT=runs/qwen3 GPU=0 PORT=30000 \
VARIANT_ENV="SGLANG_FORCE_FUSED_OP_BACKEND=torch" \
ENV_VAR=SGLANG_FORCE_FUSED_OP_BACKEND \
SRC_ROOT=/opt/conda/lib/python3.10/site-packages/sglang \
DEFAULTS_FILE=/opt/conda/lib/python3.10/site-packages/sglang/srt/environ.py \
bash scripts/run_all.sh
```

## 输出契约

`op_inventory.csv/json` 每行：

| 字段 | 含义 |
|---|---|
| `phase` | `prefill` / `decode`（来自 trace 文件名或 `--phase-map`） |
| `cpu_op` | dispatcher 层 op（`aten::mm`、`sglang::fused_inplace_qknorm`、`<unmatched>`） |
| `gpu_kernel` | 实际 GPU kernel 名（mcblas/flashinfer/sglang/aten） |
| `input_dims` | CPU op 的输入 shape（来自 `record_shapes=true`） |
| `calls` / `cpu_us` / `gpu_us` | 聚合后的调用次数与耗时 |
| `code_leaf` | 最内层非框架 Python 帧 `file(line): func` |
| `code_model` / `code_layer` | 第一个 `models/` / `layers/` 帧 |
| `stack` | 截断到 8 帧的调用链（`<-` 分隔） |

`<unmatched>` 表示 kernel 没有直接对应到 aten CPU op（常见于 flashinfer 内部 launch 的自定义 kernel）；脚本会用 `cuda_runtime` 事件的 launch 时间回退到最近的 Python 帧，栈仍然有效。

常用解析开关：

- `--rank 0` / `--rank-tag TP`：TP/DP/EP/PP 多 rank trace 只取代表 rank；空文件名不带宽高时保留全部。
- `--per-layer`：按 `nn.Module ..._<n>` 拆成每层一行（36 层模型约 900 行），用于层间对比。
- `--phase-map '{"EXTEND":"prefill"}'`：文件名不含标准后缀时手动映射阶段。
- 每行带 `layer_id`、`half`（attn/ffn）、`link`（extid/contain/none）；`link_stats.json` 记录关联质量。

## 核实流程（每个算子都要走）

1. **抓**：按上面流程得到 baseline inventory。
2. **定位**：从 `stack` 取最内层非框架帧，必要时沿链上溯到 `models/` / `layers/`。不要停在 `torch/_ops.py` 这类 wrapper 上。
3. **读门控**：在该帧所在文件里搜 `envs.` / `get_bool_env_var`，用 `scan_env_gates.py` 输出所有读取点；逐条读 `if` 条件，判断在**当前模型**上是否成立（模型类型、hidden、层数、平台、并行度都可能是否决条件）。
4. **按需 A/B**。需要隔离单个变量时才重抓、差分。kernel 家族相同只说明未观察到家族变化，还要看调用点、形状、调度和实际分支。
5. **记录证据**：每个结论必须带 `file:line` + 运行证据（trace 文件名/算子差异）；注释只作为线索。

## MACA 环境注意事项

- 运行前必须设 `MACA_PATH=/opt/maca`，并把 `/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib` 加进 `LD_LIBRARY_PATH`；否则 `flashinfer.jit` 导入会因 `os.path.exists(None)` 或 `libmpi.so.40` 失败。
- MACA 没有 NCU/nsys 等价物；本流程只用 `torch.profiler`（SGLang 的 `/start_profile` 就是它）。需要 launch timeline 时再用 `mcTracer`，但它不含 Python 栈。
- `--disable-cuda-graph` 在新版本被标记 deprecated；用 `--cuda-graph-backend-decode/prefill disabled`。`launch_eager.py` 会自动探测。
- 某些镜像的 JIT 路径会报 `__macro_mxcc.h not found`；如果服务仍能起来，说明该路径已回退，报告里要注明。
- `stop_profile` 在 `num_steps` 自动停止后可能返回 500，属正常。

## 常见坑

- **注释/分组不可信**：`environ.py` 的分组标题（例如 “PD disaggregation optimization”）只是归类；要以读取点的实际条件为准。
- **仓库 ≠ 运行版本**：先 `python -c "import sglang; print(sglang.__version__, sglang.__file__)"` 和 `pip show`，从运行环境的 `site-packages` 取源码；仓库里的行号可能对不上。
- **CUDA Graph 开着**：只能看到 graph launch；必须 eager。
- **overlap scheduler**：会让 prefill/decode 交错；抓取时加 `--disable-overlap-schedule`，分析更干净。
- **radix cache**：前缀命中会缩短/跳过 prefill；加 `--disable-radix-cache`，并用唯一 prompt。
- **模型放不下**：DSV4/285B 这类模型在 2×64GB 上跑不起来；先用同架构的小模型验证方法，env 变量是否适用要靠静态门控 + 目标机型上的 A/B。
- **`profile_by_stage` 的 off-by-one**：`num_steps=N` 通常抓到 N+1 个 step；报告里写清楚实际步数。
- **env 扫描是逐行匹配**：跨行写法（如 `get_bool_env_var(\n    "SGLANG_X")`）可能漏；看到可疑的 accessor 时用 `grep -n -A2` 或直接读函数体确认。脚本的 `--symbol` 可以补扫 accessor 的调用点。

## 安装

把本目录（含 `SKILL.md` 和 `scripts/`）放到 skill 搜索路径即可，例如：

```bash
ln -s "$PWD/skill/sglang-eager-op-inventory" ~/.claude/skills/sglang-eager-op-inventory
```

脚本无第三方依赖，可在目标机、容器或本机（只解析 trace 时）运行。