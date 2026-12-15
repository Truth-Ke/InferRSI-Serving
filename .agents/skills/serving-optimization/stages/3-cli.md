# Tune server knobs on the selected deployment

After research and before the first launch, follow [both full review passes](review.md). Include all proposed and skipped settings, interactions with the selected env and workload comparability.

Set a CLI goal against the binding metric before launch. Use the measured production load, active batch sizes, queue length, throughput and memory. If TPOT is the bottleneck with TTFT headroom, test a supported admission or scheduling limit at fixed client pressure when it can actually bind. Estimate a first server limit from active decode requests, output lengths and arrival rate. Check whether it reduces active batch size at the cost of queueing. If TTFT binds instead, prioritize prefill scheduling and queue delay. A client concurrency change is a separate load probe. A fusion flag alone cannot close an untested scheduling hypothesis. Record the trial choice or evidence for exclusion before measuring.

Use target-version help and a measured workload bottleneck to choose a small change. Hold the comparison workload fixed. Research concurrency and retest when the change affects queue or memory behavior. Run L1 for settings that change supported requests. Use L2 at comparable points for ranking and stop steadily degrading directions.

Example: short-test a chunk size supported by the selected model. If the results are close or cross the SLA boundary, add representative samples. If the remaining time is needed to verify the deployment, carry forward the last strong setting.

Use the previous working deployment and its complete environment. Consider role-specific overrides for heterogeneous deployments. Focus on measured queue, prefill or memory pressure. Treat a single unsuccessful value as evidence about that configuration only.

Measure at least two distinct effective server configurations with `trial --stage cli`, L1 and comparable L2. At least one must address the binding SLA or throughput constraint. Two justified nondefault values of one knob qualify. Client pressure changes do not count. Example: skip a duplicate admission default and compare two binding limits against the parent, adopting a TPOT improvement only after checking queue delay and throughput.

Preserve the selected path and all worker overrides. Return graph mode, implementation family, speculation or role changes to Phase 1 as independent alternatives. If unaffordable list them as untested. Add `--checkpoint` for the winner and check [GSM8K](accuracy.md) even if no change survives. Hand off its full deployment, baseline reference and formal points.
