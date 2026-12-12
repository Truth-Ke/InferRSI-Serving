# Independently repeat and hand off

Run the baseline and shortlisted deployments from their saved configurations in fresh trials. Rerun the mandatory L1 scenarios on each fresh deployment before running every task acceptance scenario as L3. Use the agreed arrival conditions and record whether the workload is representative or synthetic. If a lead is within observed variation, present the formal ranking separately from a claim of improvement. Preserve commands, raw rows, the observed backend and relevant errors. Summarize with the CLI report and deliver the actual deployment commands, role assignments, environment and metrics.

Example: candidate A is faster at a probe but misses one required scenario at L3. If the baseline meets all required scenarios and no other tested candidate beats it, recommend the baseline. If none passes, report failures and measured viable working points.

Reference when available: AI-Infra Auto-Driven Skills’ paired validation and benchmark result schema. Carry over comparison conditions and raw commands. Agent4Kernel’s `benchmark-result-compare` is a reference for checking comparability; the target SGLang client remains the source of measured metrics.

After the last formal trial, verify cleanup and check current allocations again. Compare L3 to L3 at the exact same workload. If the apparent leader uses the baseline's effective backend, explain that equivalence of settings and avoid treating fluctuations as a speedup. Cite exact counts or bounds based on the measured details. Record one concise handoff per stage.
