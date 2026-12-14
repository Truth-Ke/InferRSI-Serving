# Search environment overrides on the selected deployment

Start from the Phase 1 handoff. Keep its worker placement, backend, workload and comparable L2 pressure fixed. Reserve time for the most valuable CLI checks and independent Final launches.

## Before the first launch

1. Read previous environment trials for this checkpoint when available. Run
   `python -m inferrsi_serving env-history --runs <prior-run-dir> ... --model <exact-model-path>`
   on the machine holding the archives. Each root contains trial directories with trial.json and deployment.json. Compare the actual worker map, runtime, versions, selected backends, workload and error point before transferring any conclusion. Use the referenced files for details. Repeated failures lower retry priority, especially when the same setting recurs. A failed combination leaves individual causes unknown. Reconsider it only with a specific changed condition or stronger evidence. Keep the current run separate when ranking results.
2. Investigate roughly three to five relevant directions, guided by measured bottlenecks. Consider model-specific paths, attention and MoE/GEMM kernels, communication, graph execution, scheduler and memory behavior. Follow the dependency that consumes a setting, including device runtime, operator and communication libraries. A search in the serving framework alone can miss native readers. Check literal strings, aliases, accessors, current defaults, CLI precedence, hardware and activation conditions. Use commit diffs and call sites from the target revision when available. Treat missing evidence as unknown. Include common optimizations when their paths actually run.
3. Before measuring, put a short ordered shortlist in the existing progress file. For each direction record the active path or skip evidence, proposed change, relevant role, parent, interactions and why the expected improvement justifies the cost. Identify the next independent option in case the first batch fails. No extra manifest or user approval is required.

## Measure, roll back and continue

Start with correctness-preserving, high-confidence changes. Batch compatible overrides when the saved launch time justifies the risk. Keep unrelated uncertain settings separate, especially when one has failed before. Group real dependencies together. Aim for around three or four useful batches when evidence and budget support them. Do not fill a quota.

Run L1 then comparable L2. Keep the best working configuration and its full environment. Adopt useful changes against the last working parent, then add the next increment. Use the original Phase 1 parent for independent comparisons. Shortlist by throughput and latency headroom at the same workload. An exploratory overload calls for adjusting the probe. A failed launch or broken required configuration closes only descendants that still require the failure. A repeated downward trend without compensating improvements closes that direction.

After a failed batch, restore the last working parent and revisit the shortlist. Continue the next viable independent direction while budget permits. Unknown env crashes normally cost no diagnostic run. Only for a promising batch with an unclear culprit consider saved logs or one cheap split. Skip runtime repair.

## Exit and handoff

Exit when the useful shortlist is exhausted, remaining options are low-value after multiple independent results, or another trial would consume the time reserved for CLI and Final. A single failed batch by itself is insufficient. If zero or one batch ran, explain the disposition of the remaining investigated directions. Record the tested batches, pruned dependencies, skipped directions, stopping reason, best working configuration and comparable metrics in the handoff. Keep skipped items distinct from measured failures.

Example: a prior run lost its worker with A enabled. A+B recently crashed too. Deprioritize A for the same stack, keep B unproven, and evaluate an unrelated communication setting C if its active reader and expected payoff are confirmed. If C fails, discard C and C+D, then return to the working parent and test an independent operator setting E. If no independent direction remains, record the evidence and proceed.
