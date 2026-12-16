# Search environment overrides on the selected deployment

Freeze Phase 1 workers, backends, execution modes and load. Keep `--max-running-requests` at its default through this phase; admission tuning belongs to the CLI phase. Record the binding gap and target at entry. No topology, backend, graph-only or repository-wide variable search. No trustworthy Eager capture means no env trial for that path.

Minimum coverage is **two independent Eager-backed optimization directions reaching comparable L2**. Two independent hotspots can share one launch and one combined gain. Synonyms or coupled controls count once. If only one hotspot has multiple mutually exclusive alternatives, measure at least two variants and report one direction and the shortfall. Cover both PD roles whenever both have eligible opportunities.

## 2.1–2.3 · Profile once and inventory

Load [capture and inventory](environment/capture.md) now. Before launching, check saved capture metadata and deployments. Reuse matching inventories or capture once for the uncovered execution paths, and record their coverage. Keep the original Phase 1 deployment available for timing.

## 2.4–2.5 · Assign every inventory row

Load [source attribution and one-shot](environment/attribution.md) when the inventory is ready. Dispatch independent families together. Use foreground Subagents when supported. Collect their files in this session before ending the turn. Recover missing research locally if necessary and assign the complete findings to an independent reviewer. A waiting message ends a noninteractive run. Keep going through CLI and Final. Merge their row-level evidence and findings on shared observed callers before proposing a batch. Keep the full traces in files.

## 2.6 · Restore the normal deployment and search

Use the original Phase 1 arguments and environment with the approved batch. Profile flags, disabled caches, overlap changes and profiler timings stay in the capture run.

### Before the first environment trial

1. Check past failures before drafting candidate files. Read previous environment trials for this checkpoint when available. Run
   `python -m inferrsi_serving env-history --runs <prior-run-dir> ... --model <exact-model-path>`
   on the machine holding the archives. Each root contains trial directories with trial.json and deployment.json. Compare the actual worker map, runtime, versions, selected backends, workload and error point before transferring any conclusion. Use the referenced files for details. Repeated failures lower retry priority, especially when the same setting recurs. A failed combination leaves individual causes unknown. Reconsider it only with a specific changed condition or stronger evidence. Keep the current run separate when ranking results.
2. Bind each change to its worker, phase, rank, IDs, shapes, stack and real reader. History and scans can only verify those directions. Check alternative implementations of the same computation through the final launcher.
3. Before review record the complete findings, ordered batches, roles, parent, interactions, uncertainty, exclusions and independent fallback options with evidence in progress.md or linked files.

### Review before measuring

Follow [both full review passes](review.md) after research and the draft shortlist. Include the entire inventory, all investigators’ results and every decision including excluded settings. A fresh reviewer covering everything is the simplest option. After the lead's full second review, reconcile the files as described in [attribution](environment/attribution.md), update the ordered batches, then launch.

## Measure, roll back and continue

Construct complete per-worker env maps. Merge compatible high-confidence increments on the same parent into one deployment sharing L1, warmup and L2. For prepared plans use one batch ID and parent, merging separately by role. Reject conflicting values within a role. Allow different values for the same key across roles. Never broadcast role-specific changes. Record only combined gains. Isolate risky options or run single-variable comparisons when needed for correctness, attribution or recovery.

Use `trial --stage environment`. Use a reachable profile path on the trial host with attribution/*.json, peer.json and lead.json under inventory/<worker>. Each ID needs resolved attribution, peer review of the cited variable and lead approval. Keep the exact variable names in the env lists of both review files. Split the evidence by phase. Each real env candidate includes an `evidence` array covering **only the current increment**, excluding inherited or startup settings. Replace placeholders with actual profile directory, worker-local IDs, changed keys and source rationale.

```json
{"evidence":[{"profile":"目录","worker":"prefill-0","ids":[1,4],"env":["VAR"],"source":"file:line reason"}]}
```

For PD separate P-only, D-only, shared and required paired controls. Verify both roles and transfer waits even for a P-only change. Reuse identical shared findings once with explicit ID mappings. Pair mandatory switches atomically within the fixed implementation. Protocol or backend changes go to Phase 1. Missing Eager transfer evidence remains a gap.

Run L1 then comparable L2. Keep the best working configuration and its full environment. Adopt useful changes against the last working parent, then add the next increment. Use the original Phase 1 parent for independent comparisons. Shortlist by throughput and latency headroom at the same workload. An exploratory overload calls for adjusting the probe. A failed launch or broken required configuration closes only descendants that still require the failure. A repeated downward trend without compensating improvements closes that direction.

After a failed batch, restore the last working parent and revisit the shortlist. Continue the next viable independent direction while budget permits. Unknown env crashes normally cost no diagnostic run. Only for a promising batch with an unclear culprit consider saved logs or one cheap split. Skip runtime repair.

## Exit and handoff

Before exiting, compare the written goal with actual results. Use `python -m inferrsi_serving env-history --runs RUN --model MODEL --summary` on this run's trial root. Reconcile against the parent and the stage notes. Report proposed variables, distinct changes actually applied, attempts, comparable L2 batches and adopted batches separately. Repeated settings, inherited overrides, other phases and formal reruns do not add coverage. A launch failure consumes time but earns no L2 result.

Below target revisit only observed IDs, omitted gates and alternative implementations of those calls. Review new findings twice. Continue viable comparisons while affordable. If none remain, including zero eligible directions, document concrete exclusions and limited coverage. Never split a compatible batch for counts. Report directions separately from batches, skipped and unresolved IDs and the best complete production configuration. Add `--checkpoint` to the winner or restore it for [GSM8K](accuracy.md) even if the parent remains unchanged.

Example: a prior run lost its worker with A enabled. A+B recently crashed too. Deprioritize A for the same stack, keep B unproven, and evaluate an unrelated communication setting C if its active reader and expected payoff are confirmed. If C fails, discard C and C+D, then return to the working parent and test an independent operator setting E. If no independent direction remains, record the evidence and proceed.
