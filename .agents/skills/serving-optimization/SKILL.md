---
name: serving-optimization
description: Optimize a single-node MetaX SGLang deployment with a fixed GPU allocation.
---

Run the task end to end in this Agent session. Open only the current stage file and its preceding handoff. Start with Phase 0 and open the next file after completing and recording the current stage. Save the task inputs, effective candidate changes, raw results, and each short handoff under one run directory.

1. [Discover and measure the baseline](stages/0-baseline.md).
2. [Search operators and topology](stages/1-topology.md).
3. [Search environment settings](stages/2-environment.md).
4. [Tune server arguments](stages/3-cli.md).
5. [Repeat and report](stages/final.md).

Use the same allocated GPU IDs for every deployment, including all workers in a replica or PD deployment. Compare equal workload and arrival conditions through the deployment ingress. Measure TTFT p50, TPOT p50 and whole-deployment output tokens/s in every performance stage. Use the task's acceptance scenarios for SLA decisions. Default ceilings are strictly below 2900 ms TTFT and 24 ms TPOT unless overridden. Rank configurations that meet all acceptance scenarios by output tokens/s in the specified throughput scenario.

For each search phase, choose a few comparison concurrency points after researching model context, workload lengths, GPU pressure, topology and the target client's controls. c10/c40 are examples. An exploration point can show OOM, queueing, or an SLA miss. Record it and adjust; the point does not reject the configuration. Stop descendants that retain a confirmed broken setting. Close a direction after repeated comparable regressions without compensating gains. If none passes yet, retain an inexpensive exploratory path with a plausible improvement. Reserve time to repeat the baseline and finalist independently.

Recover necessary facts from the task and environment first. Ask only when missing facts or a resource change block continued work, such as needing allocated GPUs that cannot safely be used. Stay within the assigned cards and leave unrelated services running.

On trial failures, prioritize search: record the error, clean up, and revert, adjust load, or prune. Drop unknown failing environment batches by default. Only consider a bounded check when a high-value batch crashes, the culprit is unclear, and a cheap check of saved logs or one split can salvage it. MindIE Agent is optional for that case or for explicitly requested debugging.

When the requested next allocation was initially busy, recheck it after the current allocation has been released. Run it as a separate task with its own fixed GPU set if all requested cards are free and the user has authorized that allocation.

Every `trial` specifies `--stage baseline|topology|environment|cli|final-baseline|final-candidate` (choose one). Load [GSM8K rules](stages/accuracy.md) when fixing the task and checking each winner. Reserve all remaining 200-question rounds, correctness checks, fresh Final deployments with all L3 scenarios and cleanup before exploring. Use recent comparable wall times including load, compilation, graph capture, routing readiness, L1, warmup, measurement and teardown. Estimate parallel PD by critical path plus routing until the first measured whole deployment. Recalculate after each trial. With no deadline continue while evidence justifies the cost. Apply no fixed shares or candidate caps.

Before each stage write applicable minimum coverage, open questions and cost estimates in progress.md. At exit reconcile actual worker changes and client results. Report coverage, launches, comparable L2 trials and adoptions separately. Failed, pruned, ineffective, equivalent, inherited or incomparable changes, extra pressure points and repeats earn no new coverage. Below minimum, recheck missed paths, alternatives and gates within the stage boundary. Continue feasible reviewed tests while resources and reserve allow. Otherwise mark the stage limited with target, actual, gap, exclusion evidence and specific constraint. Above minimum continue worthwhile tests. Record skips and untested options separately.

If a required process exits, immediately stop sending requests, record the exit and clean up the deployment. Block new launches if cleanup or ownership is uncertain. For finalists add a short common point matching formal arrivals, lengths and output conditions. Investigate pressure discrepancies before inferring capacity. Require resolved correctness and GSM8K as well as every formal SLA for recommendation.

When a command returns needs_research (exit 1), keep working in this session. Read stage and gaps. Reopen only the current investigation and affected interactions, review them twice and continue with trial in new sibling directories under the same run. Keep the original task. Never restart Phase 0 to fill coverage. Once all worthwhile changes are tested, checkpoint the actual winner. For genuinely exhausted or blocked paths supply --limited-reason with the exclusion evidence location and constraint on the winner checkpoint. Never use a generic reason. Retain shortfalls and report selected_limited as a restricted result. A missing challenger leaves only a reference.
