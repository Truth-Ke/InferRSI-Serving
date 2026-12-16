# Search operators with the deployment topology

After research and before the first launch, follow [both full review passes](review.md). Include every operator and topology considered, model constraints, rejected layouts and communication assumptions.

Inspect model construction, weight partitioning, dispatch, parallel groups, and, where applicable, the target runtime's router and PD transfer implementations. CLI support is weak evidence for a model. Match hardware gates, dtype, checkpoint and relevant source commits. Design representative single, replica and PD candidates when supported; treat each as the whole deployment.

Use L1 before timing a changed stack. Compare L2 at common load, then explore an appropriate load range if needed. Include both 1k and 8k contexts (or task-appropriate short and long inputs) with representative output in the L2 matrix. Keep the fixed GPU set unchanged. Do not set `--max-running-requests` in topology candidates; leave admission defaults untouched until the CLI phase. Handoff the strongest viable deployment, observed trade-offs and log locations.

Apply the SLA gate before throughput. Keep and formally test any viable speculation or admission-limited deployment that can meet the binding TTFT/TPOT SLA even when its active batch or peak throughput is below a faster non-SLA-passing parent. One short-context point, queueing miss or lower peak throughput does not reject it; carry SLA-capable candidates to L3 and accuracy.

Example: with four assigned cards, consider one 4-card instance, two 2-card replicas, and a 2-card prefill / 2-card decode pipeline. A c40 timeout triggers a lower or intermediate probe. A model check that rejects the PD topology closes its dependent branches until a compatible setting is proposed.

References when available: Agent4Kernel’s `commit-change-analysis` and `sglang-profiling-keyline-diff`. Compare actual installed code and startup keylines for dispatch, fallback and effective options; capture a representative trace only when those facts remain unclear.

Confirm package availability for a backend before trying it. On a startup failure, cite the first actionable log exception. A KV-cache error at one memory setting only rules out the tested configuration.

For each viable layout, identify the effective attention, GEMM/MoE and communication paths and at least one plausible alternative or a specific reason to skip it. Check observed automatic choices before explicitly selecting the same backend. Compare per-scenario latency headroom and whole-service throughput. Preserve a close challenger with greater headroom for Final. Verify traffic on every required role. One losing point can lower priority; close a performance branch only after repeated comparable regressions without compensating improvements.

Read trial.startup_evidence per worker. Record automatic settings as automatic and include communication fallbacks. Distinguish a configured default from a backend used by an active role, and a backend from a verified kernel. Record a specific skip reason for an untested alternative.

## Coverage and handoff

Measure at least two distinct effective path changes beyond baseline with `trial --stage topology` and comparable L2. Cover every feasible form with a measured representative (baseline may represent its form). Include Graph and MTP changes regardless of flag spelling. Where interaction is plausible compare parent, singles and combination under common conditions. One weak single need not rule out synergy. For example compare Decode Graph with and without MTP at both 1k and 8k contexts and check long Prefill TTFT alongside throughput. Test state-sensitive changes against a reference. A deterministic L1 hash difference from a non-speculative baseline is expected possible for MTP/Graph verify paths because kernels and batch numerics change; record it for review and resolve it with a trusted reference/boundary check or accuracy evidence rather than marking the candidate wrong from the hash alone.

For single instances vary real execution paths. For replicas measure the full routed group and verify distribution. Skip PD research when excluded or infeasible, noting why. For feasible PD verify end-to-end traffic on P and D. PDI scheduling alone does not establish PD. Allow asymmetric counts, placement, TP/DP/EP and backends. Use TTFT, TPOT, transfer and queue imbalance to choose which side to vary. When both have alternatives compare at least one change per role, keeping the other fixed where possible. Avoid a cross product. A TPOT win with worse TTFT warrants checking the binding SLA and feasible redistribution before pruning.

Freeze the strongest viable deployment including every worker's actual argv, env, role, cards, parallelism, backend, graph and speculation modes, source, checkpoint, precision, routing and load. List untested paths. Add `--checkpoint` for the winner or recover it under the [GSM8K protocol](accuracy.md), even when baseline wins.

## Decide whether the path search is sufficient

Before selecting the winner, reconcile each supported layout with its actual Prefill and Decode dispatch, model-specific kernels, communication, graph batch coverage, draft weights and state handling. Cover material alternatives under the same load. Two changes to a single backend do not resolve an open graph or speculation interaction. For PD hold one side fixed while changing the other when feasible. Check ingress traffic on both. Keep missed comparisons visible and revisit them before spending spare time on small scheduling gains.

One-shot from Qwen4. At c8-1000 Decode Graph alone gave 358.40 tok/s, MTP alone 138.09, together 513.45. Adding Prefill Graph reduced that point to 498.22 but cut 8K TTFT from 2377.9 to 1680.7 ms. Compare all four corners of supported interacting switches on one layout and use the binding workload to decide. Drop a broken combination only if it retains the failure condition. Never transfer these rates or assume this interaction exists on another model.

Read report.coverage after each group. Compare the observed backends with the planned flags, exclude ineffective changes, and reconcile outstanding path_comparisons and pd_path_roles. An unresolved state, KV, quantization or speculative correctness check blocks promotion. Record candidate.correctness as unresolved or failed until a triggering reference comparison passes. A hash mismatch alone is not that failing check: if an MTP/Graph candidate meets the binding SLA, perform the reference and accuracy comparisons rather than discarding it on the hash. Freeze the actual winner only after the coverage decision and accuracy check.
