# Search environment overrides on the selected deployment

Start from the Phase 1 handoff. Keep its worker placement, backend, workload and comparable L2 pressure fixed. Reserve time for the most valuable CLI checks and independent Final launches.

## 2.1–2.3 · Profile once and inventory

Load [capture and inventory](environment/capture.md) now. Before launching, check saved capture metadata and deployments. Reuse matching inventories or capture once for the uncovered execution paths, and record their coverage. Keep the original Phase 1 deployment available for timing.

## 2.4–2.5 · Assign every inventory row

Load [source attribution and one-shot](environment/attribution.md) when the inventory is ready. Dispatch independent families together. Use foreground Subagents when supported. Collect their files in this session before ending the turn. Recover missing research locally if necessary and assign the complete findings to an independent reviewer. A waiting message ends a noninteractive run. Keep going through CLI and Final. Merge their row-level evidence and the public runtime investigation before proposing a batch. Keep the full traces in files.

## 2.6 · Restore the normal deployment and search

Use the original Phase 1 arguments and environment with the approved batch. Profile flags, disabled caches, overlap changes and profiler timings stay in the capture run.

### Before the first environment trial

1. Check past failures before drafting candidate files. Read previous environment trials for this checkpoint when available. Run
   `python -m inferrsi_serving env-history --runs <prior-run-dir> ... --model <exact-model-path>`
   on the machine holding the archives. Each root contains trial directories with trial.json and deployment.json. Compare the actual worker map, runtime, versions, selected backends, workload and error point before transferring any conclusion. Use the referenced files for details. Repeated failures lower retry priority, especially when the same setting recurs. A failed combination leaves individual causes unknown. Reconsider it only with a specific changed condition or stronger evidence. Keep the current run separate when ranking results.
2. Investigate roughly three to five relevant directions, guided by measured bottlenecks. Consider model-specific paths, attention and MoE/GEMM kernels, communication, graph execution, scheduler and memory behavior. Follow the dependency that consumes a setting, including device runtime, operator and communication libraries. A search in the serving framework alone can miss native readers. Check literal strings, aliases, accessors, current defaults, CLI precedence, hardware and activation conditions. Use commit diffs and call sites from the target revision when available. Treat missing evidence as unknown. Include common optimizations when their paths actually run.
3. Before measuring, put a short ordered shortlist in the existing progress file. For each direction record the active path or skip evidence, proposed change, relevant role, parent, interactions and why the expected improvement justifies the cost. Identify the next independent option in case the first batch fails. No extra manifest or user approval is required.

### Review before measuring

Follow [both full review passes](review.md) after research and the draft shortlist. Include the entire inventory, all investigators’ results and every decision including excluded settings. A fresh reviewer covering everything is the simplest option. After the lead's full second review, reconcile the files as described in [attribution](environment/attribution.md), update the ordered batches, then launch.

## Measure, roll back and continue

Start with correctness-preserving, high-confidence changes. Combine all high-confidence, compatible, likely beneficial changes for the same parent and target roles into one trial by default. Put them together in one candidate env map. For prepared optimize proposals, use one map or share one batch ID and the same parent and role. One launch covers all those settings and shares L1, warmup and L2. Skip individual trials for the batch members. Keep uncertain changes independent, especially when one has failed before. Record gains against the whole batch. Only use a focused single-variable A/B when attribution, correctness or salvaging a promising failed set actually warrants the extra launch. Group real dependencies together. Aim for around three or four useful batches when evidence and budget support them. Do not fill a quota.

Example for prepared plans: two investigators confirm complementary paths on the same parent. Submit `{"batch":"fast","parent":"chosen","env":{"A":"1"}}` and `{"batch":"fast","parent":"chosen","env":{"B":"1"}}` together. For direct trials apply both in one candidate. Measure once. If the batch improves the target, add the next compatible increment to fast. If it crashes, skip its dependent increments and try the next independent batch on chosen. A and B are placeholders, never settings to copy.

Run L1 then comparable L2. Keep the best working configuration and its full environment. Adopt useful changes against the last working parent, then add the next increment. Use the original Phase 1 parent for independent comparisons. Shortlist by throughput and latency headroom at the same workload. An exploratory overload calls for adjusting the probe. A failed launch or broken required configuration closes only descendants that still require the failure. A repeated downward trend without compensating improvements closes that direction.

After a failed batch, restore the last working parent and revisit the shortlist. Continue the next viable independent direction while budget permits. Unknown env crashes normally cost no diagnostic run. Only for a promising batch with an unclear culprit consider saved logs or one cheap split. Skip runtime repair.

## Exit and handoff

Exit when the useful shortlist is exhausted, remaining options are low-value after multiple independent results, or another trial would consume the time reserved for CLI and Final. A single failed batch by itself is insufficient. If zero or one batch ran, explain the disposition of the remaining investigated directions. Record the tested batches, pruned dependencies, skipped directions, stopping reason, best working configuration and comparable metrics in the handoff. Keep skipped items distinct from measured failures.

Example: a prior run lost its worker with A enabled. A+B recently crashed too. Deprioritize A for the same stack, keep B unproven, and evaluate an unrelated communication setting C if its active reader and expected payoff are confirmed. If C fails, discard C and C+D, then return to the working parent and test an independent operator setting E. If no independent direction remains, record the evidence and proceed.
