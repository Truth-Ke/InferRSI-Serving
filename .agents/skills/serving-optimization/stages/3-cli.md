# Tune server knobs on the selected deployment

After research and before the first launch, follow [both full review passes](review.md). Include all proposed and skipped settings, interactions with the selected env and workload comparability.

Use target-version help and a measured workload bottleneck to choose a small change. Hold the comparison workload fixed. Research concurrency and retest when the change affects queue or memory behavior. Run L1 for settings that change supported requests. Use L2 at comparable points for ranking and stop steadily degrading directions.

Example: short-test a chunk size supported by the selected model. If the results are close or cross the SLA boundary, add representative samples. If the remaining time is needed to verify the deployment, carry forward the last strong setting.

Use the previous working deployment and its complete environment. Consider role-specific overrides for heterogeneous deployments. Focus on measured queue, prefill or memory pressure. Treat a single unsuccessful value as evidence about that configuration only.
