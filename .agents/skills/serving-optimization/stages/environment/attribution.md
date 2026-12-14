# Parallel source attribution

Give each Subagent its assigned inventory IDs and files, target source/version, device and model context, and the example below. Partition by the observed families (attention/KV, MoE/GEMM, normalization and small ops, communication, model-specific paths). Give one investigator shared runtime paths, including graph, caching and scheduling. Combine small families. If delegation is unavailable, cover the same groups locally.

For each assigned (worker, row ID), return phase, rank, call site, current implementation, alternate or fused implementation, actual enabling predicates, applicable env and CLI including defaults, and evidence or the reason it is unresolved. Start from the CPU stack or launch frame and follow wrapper, registration, model branch, device dispatch and library calls. Search backwards from available alternatives and related commits. Use the bundled scan_env_gates.py with --source-root, --defaults-file and --env-var or --symbol, then inspect the actual source. Check literal readers and lower-level libraries, even when framework comments label the switch for another topology. A hit is a lead. A closed-source operator may be resolved to its highest visible wrapper with the kernel name retained.

Discover candidates from the inventory and the selected production sources before narrowing the search. Repeat `--inventory`, `--source-root` and `--include-file` as needed. Choose production files from the active server's actual dispatch, including paths bypassed in eager mode.

```sh
python -m inferrsi_serving.eager.scripts.scan_env_gates --source-root "$package" --inventory "$worker/op_inventory.json" --include-file "$production_source" --out "$run/gates"
```

Use env_leads.json as file-level leads. A matching file can contain unreachable branches. Investigate missing files for hot paths in the installed dependencies. Search the full target tree for all readers of shortlisted names, including lower-level code outside the model directory. Trace the assigned value with `--symbol` for aliases, stored fields, decorators and calls. Check the actual value parser, fallback, dtype, shape, role and whether the path differs from the effective default.

Example: an outer wrapper reads a setting to choose tile size and passes control into a launcher. A second reader in the launcher selects a different kernel implementation. Check both before rejecting the setting as tile-only. A warning that disables a feature for one algorithm can leave the ordinary path enabled. Confirm this from construction through the runtime predicate and fallback.

Before dropping a candidate for lack of readers, scan the actual installed tree once for the shortlist, including settings from history. Pass each variable as another `--env-var`. Use the target host's Python:

```sh
python -m inferrsi_serving.eager.scripts.scan_env_gates --source-root "$sglang" --defaults-file "$sglang/srt/environ.py" --env-var "$first" --env-var "$second" --out "$run/gates"
```

Read the context of each hit in env_gates.json. For example, SGLANG_ENABLE_TORCH_INFERENCE_MODE can be a quoted string on the next line of get_bool_env_var. SGLANG_ENABLE_METADATA_GLUE_GRAPH can have a reader in the graph runner even with no matching eager event. A partial checkout, truncated grep or unavailable command leaves applicability unknown. Separate historical risk from reachability. Verify that the selected low-level implementation supports the proposed fusion before ranking it high-confidence.

When reusing evidence across captures, match the actual operator, kernel, phase, role, rank, shape, dtype and call stack. Remap IDs for the new inventory and review differences. Merge by worker and row ID. Require one disposition per row, including unmatched and plumbing. Group identical evidence with ID lists. Check that the union covers every row and revisit contradictions. Report unresolved IDs and distinguish source applicability from runtime hits and gains. Rank proposed changes by expected payoff, certainty and deployment cost. Record interactions and the next independent batch. Send only the shortlist and evidence paths back to the search stage.

Save one JSON array per investigator per worker beside that inventory. Use groups like `{"ids":[5,8],"source":"file:line","evidence":"actual predicates and observed implementation"}` or `{"ids":[9],"unresolved":"no launch link or stack"}`. Include the details above in evidence or reference the investigation notes. Run once per worker with files from this capture only:

```sh
python -m inferrsi_serving.eager.scripts.make_report --inventory "$worker/op_inventory.json" --attribution "$worker"/attribution/*.json --out "$worker/REPORT.md"
```

For the [two full reviews](../review.md), save grouped findings per worker outside the attribution directory. Example entry: `{"ids":[5,8],"review":"file:line confirms a reader, but the active backend lacks its required epilogue. Exclude this variant."}` Each complete pass covers all IDs. For mutual review preserve each author's received reviews and produce a reconciled peer file covering every ID once. Keep the lead file separate. Check both passes together:

```sh
python -m inferrsi_serving.eager.scripts.make_report --inventory "$worker/op_inventory.json" --attribution "$worker"/attribution/*.json --peer-review "$worker/peer.json" --lead-review "$worker/lead.json" --out "$worker/REPORT.md"
```

Resolve missing, duplicate and unknown IDs before merging. A complete ID list checks coverage only. Review the evidence before accepting any proposed optimization.

## One-shot · model-specific fusion

Question: Is MX_ENABLE_FUSE_MHC_PRE worth considering for non-PD DeepSeek-V4.1-Flash on MACA?

Example answer for one observed source version: environ.py grouped the default-off variable under PD and a PD-related commit introduced it. Its actual reader in deepseek_v4.py requires deepseek_v41, a non-nextn layer and MACA. Follow combine in deepseek_v4_mhc.py through shortcut, quantized and stats guards. Check previous pre-mix, nonempty contiguous BF16 input, device, mult 4, hidden 5120, 20 Sinkhorn iterations, norm and packed-layout constraints, and batch-invariant mode. On an eligible unquantized shape SGLANG_OPT_MHC_PRE_CANDIDATE can select a different implementation. Otherwise the vendor implementation or fallback may run. Single-instance eligibility is plausible because these branches do not require a PD role. Verify each target version independently, both stages, actual dispatch and output consistency before recommending. A code-level A/B is warranted for uncertain fusion correctness.

Counterexample: forcing a fused-op backend to torch may leave a direct custom op such as fused_inplace_qknorm active. Check whether its caller participates in the dispatch mechanism. A disappearing contiguous copy can be an indirect layout effect. Do not attribute every changed kernel directly to a flag.
