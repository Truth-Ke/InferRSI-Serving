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
