# Search operators with the deployment topology

After research and before the first launch, follow [both full review passes](review.md). Include every operator and topology considered, model constraints, rejected layouts and communication assumptions.

Inspect model construction, weight partitioning, dispatch, parallel groups, and the target runtime's router and PD transfer implementations. CLI support is weak evidence for a model. Match hardware gates, dtype, checkpoint and relevant source commits. Design representative single, replica and PD candidates when supported; treat each as the whole deployment.

Use L1 before timing a changed stack. Compare L2 at common load, then explore an appropriate load range if needed. Keep the fixed GPU set unchanged. Handoff the strongest viable deployment, observed trade-offs and log locations.

Example: with four assigned cards, consider one 4-card instance, two 2-card replicas, and a 2-card prefill / 2-card decode pipeline. A c40 timeout triggers a lower or intermediate probe. A model check that rejects the PD topology closes its dependent branches until a compatible setting is proposed.

References when available: Agent4Kernel’s `commit-change-analysis` and `sglang-profiling-keyline-diff`. Compare actual installed code and startup keylines for dispatch, fallback and effective options; capture a representative trace only when those facts remain unclear.

Confirm package availability for a backend before trying it. On a startup failure, cite the first actionable log exception. A KV-cache error at one memory setting only rules out the tested configuration.

For each viable layout, identify the effective attention, GEMM/MoE and communication paths and at least one plausible alternative or a specific reason to skip it. Check observed automatic choices before explicitly selecting the same backend. Compare per-scenario latency headroom and whole-service throughput. Preserve a close challenger with greater headroom for Final. Verify traffic on every required role. One losing point can lower priority; close a performance branch only after repeated comparable regressions without compensating improvements.

Read trial.startup_evidence per worker. Record automatic settings as automatic and include communication fallbacks. Distinguish a configured default from a backend used by an active role, and a backend from a verified kernel. Record a specific skip reason for an untested alternative.
