# InferRSI Serving

Agent-driven deployment optimization for single-node MetaX + SGLang. Use the [optimization Skill](.agents/skills/serving-optimization/SKILL.md) by asking the Agent to optimize a target deployment in one session. It chooses candidates and drives the internal commands. Python 3.10+ and a target SGLang environment are sufficient for the CLI.

## Deployment and trial inputs

A task JSON has `accuracy`, `python`, `model`, `gpus`, `acceptance_scenarios`, and `throughput_scenario` (one acceptance scenario name). Optional fields include `functional_scenarios` (mandatory L1 checks added to every trial), `sglang_source` (the checkout's Python directory), `sla` with `ttft_ms` and `tpot_ms`, `ready_timeout`, `benchmark_timeout`, and `require_idle_gpus` (check the allocated cards immediately before each launch). Each scenario has a unique `name`, `level` (L1/L2/L3), `requests`, `concurrency`, and `dataset_args` (native client argv, e.g. `["--dataset-name","random","--random-input-len","256","--random-output-len","32","--random-range-ratio","1"]`). Optional fields include `backend`, `request_rate`, `warmup`, `seed`, `timeout`, `min_input_tokens`, `min_output_tokens`, and `acceptance`. Mark task acceptance scenarios `"level":"L3","acceptance":true`. Set `acceptance` on an L1 row if that functional check must pass before timing. For long contexts, set `min_input_tokens` and, when the workload requires a minimum generation, `min_output_tokens`. Both use the client's per-request detail. Formal selection requires successful evidence for every declared functional scenario.

Candidates contain `id`, `kind` (`single`, `replicas`, `pd`) and `workers` with `gpus`, `port`, optional `args` and `env`. For PD, assign each worker `"role":"prefill"` or `"role":"decode"` and supply the target runtime's transport arguments. Replicas and PD specify `router` with the target version's literal launcher `argv`, `port` and optional `env`. The native router must expose `/health` and route to the listed worker ports. The Agent checks support and selects the router and transport for the installed runtime. All worker card sets together must equal the assigned set exactly once.

Internal commands used by the Skill:

```sh
python -m inferrsi_serving discover --python /opt/conda/bin/python --output runs/host.json
python -m inferrsi_serving trial --stage baseline --task task.json --candidate candidate.json \
  --scenarios probes.json --output runs/attempt-01
python -m inferrsi_serving report --task task.json --runs runs --output runs/report.json
```

Omitting `--scenarios` runs the exact task acceptance workloads. Each attempt has its own process groups and output directory. Candidate failures and cleanup outcomes are recorded in `trial.json`. Repeat the baseline and finalists in independent invocations before reporting. Include required L1 scenarios in those trials before L3; optimize carries them forward automatically. Report picks only trials containing all exact L3 acceptance workloads.

### Stage boundaries and accuracy

Keep every trial for one task in sibling directories under one fresh run root. Use the [stage options and GSM8K protocol](.agents/skills/serving-optimization/stages/accuracy.md). Set task.accuracy before launching. Example for a verified greedy checkpoint only:

```json
{"accuracy":{"concurrency":8,"timeout":1800,"request":{"temperature":0,"seed":42,"max_tokens":8192}}}
```

Use verified model-specific sampling and reasoning settings for thinking models. The bundled GSM8K main/test manifest contains the same 200 questions every time. See [the rebuild script](scripts/prepare-gsm8k.py) and [dataset license](inferrsi_serving/data/GSM8K-LICENSE). No dataset download or pyarrow installation is needed during optimization. Each baseline, stage winner and fresh Final deployment runs these 200 after performance measurement. Use `--checkpoint` for a winning search trial or `--accuracy-only` to restore a measured winner. A change beyond two answers against Phase 0 triggers a paired rerun. Check trial.json, gsm8k-protocol.json, gsm8k.jsonl and gsm8k.json. The report command only reads evidence.

Keep `--max-running-requests` at the target default through baseline, topology and environment phases; explicit admission tuning belongs to the CLI phase only. Apply the SLA gate before throughput: keep and formally test candidates that can meet every acceptance SLA even when an admission cap or speculative path reduces active batch or peak throughput; compare throughput only among SLA-passing deployments. Cover both a short and a longer input context in comparable L2 probes (for example 1k and 8k tokens with representative output) so short-load behavior does not decide a long-context deployment. In speculative-decoding runs, a deterministic L1 output hash differing from a non-speculative baseline is a review item, not an automatic correctness failure; resolve it with reference or accuracy evidence.

Measure at least two additional distinct execution paths in topology, two independent reviewed Eager directions in environment and two scheduling changes in cli. Set task.feasible_kinds and, when applicable, pd_path_roles and tunable_roles for independent topology and env changes on supported roles. Use task.path_comparisons for researched single switches or interacting pairs, such as `[["--cuda-graph-backend-decode","--speculative-algorithm"]]`. Pair coverage requires all four settings under otherwise matching worker conditions. Check actual dispatch and mark ineffective candidates with `effective: false`. Resolve high-risk numerical and state changes against a reference. Use `correctness: "failed"` or `"unresolved"` to exclude unsafe changes. Review report.coverage separately from SLA and accuracy. Continue feasible trials when coverage is limited and record concrete exclusions.

When a stage falls short, `needs_research` (exit 1) preserves measurements and reports the gaps before spending a full accuracy round. The Agent continues investigating and submitting trials under the same root. When evidence establishes a real limitation, use `--limited-reason` on the winner checkpoint with the specific constraint and evidence path. Prepared plans may supply `limited_reasons` keyed by stage. Limits never disable accuracy. A constrained selection carries `selected_limited`. Without a distinct final challenger, only the baseline reference may be returned.

### Cold starts and prefix state

Read startup_seconds separately. Set each L2/L3 point's cache_mode explicitly. Both modes clear worker caches before warmup. The native SGLang client runs warmup requests (default 3 here) outside timing. `warm` keeps the warmed state and `cold` adds the target client's post-warmup `--flush-cache`. Verify endpoint support for the chosen router. Omitted cache_mode preserves existing scenario history and native warmup. A cold cache still has a warm process. Freeze prompt IDs, order, seed, lengths, arrival mode and workload across deployments. Keep burst and fixed-rate points separate. Check timing.short_window before relying on a short sweep. Set plan.final_repeats to 2 for AB then BA fresh deployments. Reports retain pass counts, medians and ranges across matched repeats. Failed required repeats exclude that deployment.

## InferRSI provenance

Source revision `d5aea4b75819707ead399a9304864a255d012c4b`. Apache-2.0 license included.

| Source | Reuse |
| --- | --- |
| `examples/metax_sglang_text_serving/_metax_demo.py` | Lifecycle and target interpreter helpers; switched to the local process implementation |
| `examples/metax_sglang_text_serving/trial.py` | Benchmark command, completed request and JSONL reading conventions adapted for scenario-driven trials |
| `src/inferrsi/harness/executor/serving/_server.py` | Process group source and cleanup |
| `src/inferrsi/apps/host/commands.py`, `apps/host/platforms/metax.py` | Bounded command probing, MetaX device rows and version parsing |
| `src/inferrsi/benchmark/metrics.py`, `harness/records/atomic_json.py` | Metric and atomic JSON primitives |

## Reference playbooks

The plan draws on InferRSI, the AI-Infra Auto-Driven Skills benchmark and paired validation, and the MetaX Agent4Kernel index. The adapted execution code and stage instructions are included in this project. Those sources are useful research references during development.

An **optimization task** defines the fixed GPU allocation and acceptance workload. A **deployment candidate** assigns every card and describes its service processes and entry point. A **workload point** defines the scenario, input shape and offered pressure for one observation. A **trial** owns the live processes and records their measured observations. A **recommendation** references an independently restarted trial that met the task SLA. Search decisions live in the Agent; the CLI exposes measurement and formal ranking.

## On-demand debugging

The optional MindIE Agent source snapshot is in `third_party/mindie-agent`. Install it into the active environment with `python -m pip install ./third_party/mindie-agent` to enable diagnostics. Search normally records errors and moves on. For an unclear crash in a promising environment batch, the Agent can cheaply inspect saved logs if doing so can salvage the batch. The debugger runs locally on logs without allocating GPUs.

```sh
python -m inferrsi_serving debug --trial runs/attempt-01 \
  --sku MXC500 --output runs/attempt-01/triage.json
```

The triage result is supplementary evidence. For a dispatch question, run MindIE profiler separately on the relevant trace. The benchmark and its SLA verdict continue to come from the deployment trial.

## Run the staged workflow from one invocation

```sh
python -m inferrsi_serving optimize --task task.json --plan search.json --output runs/optimization-01
```

The Agent reads the stage Skill and prepares the bounded proposals. The plan contains `baseline` (a complete candidate), `probes` (L1 and L2 scenario objects), and optional `topology`, `environment`, and `cli` arrays. A topology proposal has a complete deployment. Environment and CLI proposals have an `id`, optional `parent` (otherwise use the current best), and incremental `env` or `worker_args`. An optional `role` limits a change to the matching workers, such as `prefill` or `decode`. Explicit environment changes override the inherited worker setting. A declared parent that failed is pruned with its descendants. Mark any L2 points that are early SLA checks as `acceptance`; exploratory points can remain unmarked. The optional task field `search_throughput_scenario` selects the L2 throughput point and otherwise prefers the formal throughput point’s dataset, backend, request rate and concurrency. If no match exists, it uses the first L2 probe. The handoff records this choice. Probe results expose latency headroom in milliseconds; only acceptance points have a verdict. `search_seconds` in the plan optionally limits when to start another search trial, leaving Final independent.

The run records inputs and handoffs, executes the baseline and proposals, then restarts the baseline and leading candidate for exact L3 workloads. The best measured challenger still gets an independent final when the baseline leads L2. When the challenger misses SLA, it can try a second candidate (controlled by `final_candidates`). Results are in `report.json`; each measurement keeps its original commands, outputs and process cleanup outcome.

A compact proposal plan can look like this (use the real task's measured scenario settings):

```json
{
  "baseline": {
    "id": "single",
    "kind": "single",
    "workers": [{"gpus": ["6", "7"], "port": 29162}]
  },
  "probes": [
    {
      "name": "basic",
      "level": "L1",
      "requests": 1,
      "concurrency": 1,
      "acceptance": true,
      "dataset_args": ["--dataset-name", "random-ids", "--random-input-len", "32", "--random-output-len", "16"]
    },
    {
      "name": "short-comparison",
      "level": "L2",
      "requests": 24,
      "concurrency": 8,
      "dataset_args": ["--dataset-name", "random-ids", "--random-input-len", "256", "--random-output-len", "24"]
    }
  ],
  "environment": [],
  "cli": [{"id": "running-requests-4", "worker_args": ["--max-running-requests", "4"]}]
}
```

### Measurement boundaries

A trial may combine L1 with L2 or L1 with L3. Start a fresh deployment for L3. Use `exact_input_tokens` on a tokenized workload for an exact length check. For a minimum-length test, use `min_input_tokens`. Both refer to the native client’s per-request lengths. The recorded min/max lengths let the Agent spot size drift. Trial exit 1 indicates a required measurement failed, exit 2 indicates a deployment or execution failure. Check SLA separately from measurement completion.

### Claude Code acceptance

Start a new Claude session at the checkout root. Have it run `bash scripts/update-claude.sh` first. This refreshes the editable CLI and the project-local Claude Skill from the same checkout. Verify the printed revision, paths and hashes before loading the Skill and creating a fresh run. On systems with an existing pip-free virtual environment, set `PIP_PYTHON` to a Python interpreter with pip.

For expensive required L1 checks, set task.baseline_id to the baseline candidate ID and put the mandatory L1 scenarios in task.verification_checks. These run before baseline timing and before each L3. Ordinary L2 proposals keep only the common functional_scenarios. The report excludes trials missing successful verification checks. For exact native random-ids requests use --random-range-ratio 1 with exact_input_tokens. Supply --tokenize-prompt in the scenario when the target backend supports token ID replay. The runner verifies the observed lengths independently of the client options.

### Environment search history

Before proposing environment batches, the Agent can read existing trial archives locally:

```sh
python -m inferrsi_serving env-history --runs runs/previous-a runs/previous-b --model /path/to/checkpoint
```

Each root contains one subdirectory per trial. The command reads saved worker overrides and timing points for the exact model path. It ignores device placement alone. Use the trial path to check worker arguments, per-role settings and workload details. Failures remain scoped to the observed combination. The Agent keeps the shortlist and exit reason in the stage handoff.

## Phase 2 operator inventory

Once the Agent chooses the operator and deployment layout, use one short profile on that path. The built-in command uses the normal InferRSI service lifecycle, a separate output directory and the bundled scripts. It records no benchmark trial. The joint profile uses one representative prefill and at least 10 decode warmup steps before clearing prefix state and starting capture. Set warmup_steps in the profile options to adjust this. Restore the chosen deployment for timing.

```sh
python -m inferrsi_serving profile --task task.json --candidate chosen.json --output runs/path-a
```

Optional `--options profile.json` accepts `steps`, `warmup_steps`, `warmup_prompt_file`, `prompt_file`, `prompt_reps`, `max_new_tokens`, `timeout`, `replica_index`, `disable_overlap_schedule`, `disable_radix_cache`, and `mode` (eager by default, normal for a targeted comparison). The full deployment starts. In replica mode a representative worker receives the profiling request directly. In PD mode use the router for generation and the workers for control. The command returns 1 for missing role stages and 2 on capture or cleanup failure. Only reuse a prior output after checking source, hardware, topology and input path. The capture and inventory use independent evidence from L1/L2/L3.

The bundled [sglang-eager-op-inventory Skill](inferrsi_serving/eager/SKILL.md) and its scripts were copied from the supplied metax_ops_capture workspace. Local changes add worker control, new-file filtering, target environment flag detection, per-rank linkage details and literal variable readers. The original standalone scripts remain available for capture, parsing, matrix testing and reporting. Use the project profile command for managed deployments. Standalone commands in that Skill assume operator-managed resources. The original checkout and a global Claude installation are unnecessary.

For prepared plans, put compatible high-confidence environment settings in one proposal's `env` mapping. Multiple contributions with the same `batch` identifier, parent and role also merge into one measured candidate, using the batch ID for downstream parent references. Conflicting values are rejected before launch. Set distinct batch IDs for independent alternatives. The Agent determines applicability from the source evidence. A gain belongs to the tested combination.

### Repeatable Phase 2 checks

Run these commands at the project root. For live runs specify the target Python in the task, use assigned idle GPUs with `require_idle_gpus: true`, and choose a new output directory. The replay path works offline with any saved traces.

```sh
bash scripts/test-phase2.sh
bash scripts/test-phase2.sh replay runs/replay traces/*.trace.json.gz
bash scripts/test-phase2.sh live --task task.json --candidate chosen.json --output runs/profile-a
```

Inspect `capture.json`, `traces/inventory.capture_meta.json`, and `inventory/<worker>/op_inventory.json`. A missing direct CPU link may still have a Python call site. The `links` evidence is counted per inventory group under `link_counts`, and `link_stats.json` summarizes each trace. Repeated launches from one CPU event count its duration once. Kernel activity totals may overlap. The reported CPU and GPU activity sums do not measure end-to-end latency.

`activity_stats.json` separates kernel call sites with and without CPU links, device copies, memsets, likely collective kernels and the union of busy intervals per device. For each worker, reconcile the investigators' grouped row IDs with the same inventory. Follow [the attribution example](.agents/skills/serving-optimization/stages/environment/attribution.md) for the JSON format.

```sh
python -m inferrsi_serving.eager.scripts.make_report --inventory "$worker/op_inventory.json" --attribution "$worker"/attribution/*.json --out "$worker/REPORT.md"
```

After research, use [the full review procedure](.agents/skills/serving-optimization/stages/review.md). Either every investigator reviews all other investigators' material or a fresh independent reviewer covers all of it. The lead merges the findings and personally reviews every decision again. Keep the raw opinions when reconciling mutual review. Before writing lead.json run `bash scripts/test-phase2.sh peer "$worker"` and read the merged PEER.md. Include skipped and unresolved options, including those without inventory IDs. Run the following check per worker after both reviews.

```sh
bash scripts/test-phase2.sh review "$worker" "$worker/peer.json" "$worker/lead.json"
```

The script checks ID coverage separately in attribution, peer and lead files. Reviewers assess evidence, conflicts and independence. The check does not launch a deployment.

### Evidence and measurement goals

Use only steady Eager IDs from the frozen Phase 1 winner. Keep compatible options together under one batch ID. A joint PD batch can assign different values to prefill and decode. Each increment needs an evidence array as shown in [Phase 2](.agents/skills/serving-optimization/stages/2-environment.md). Select actual worker, phase, IDs, env names and reader. Review files live on the trial host with the matching inventory. Record reviewed names in peer.json and approved names in lead.json under each group’s env key. Only their intersection qualifies. Missing evidence excludes the proposal. Review and try other observed paths while resources permit.

```sh
python -m inferrsi_serving.eager.scripts.scan_env_gates --source-root "$package" --inventory "$worker/op_inventory.json" --out "$run/gates"
python -m inferrsi_serving env-history --runs "$run" --model "$model" --summary
```

The scan reports possible readers and missing source paths. Use `--ids <observed IDs>` together with `--env-var` and `--symbol` for target-wide checks including decorators and stored attributes. The summary counts distinct per-worker overrides by allocation and kind, excluding trials with L3 rows. It reports sets with at least one successful L2 point. Check the workload, parent, stage and overlap with baseline settings before counting comparable changes.

If the task declares `verification_checks`, each trial transitioning from L1 to timing calls SGLang's `POST /flush_cache` once per worker before the first performance warmup. Other tasks retain their existing state by default. Set task `flush_after_l1` to a boolean to override this policy consistently. The trial records worker responses in `flushed_after_l1`. A failed flush stops that measurement. Recreate intentional warm prefixes separately. For L1 with complete generated texts, compare `output_sha256` across identical deterministic inputs as a quick regression check.
