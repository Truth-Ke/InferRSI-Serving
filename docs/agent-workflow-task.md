# Claude Code workflow acceptance task

> Historical fixture for its recorded revision. For new acceptance start a fresh session, run scripts/update-claude.sh first and follow AGENTS.md and the current stage Skill. Old bridges without --stage, packaged GSM8K data and review inputs cannot run the current workflow. Historical outputs lack the new accuracy checkpoints.

Review this project as a read-only evaluator. Start with README.md and .agents/skills/serving-optimization/SKILL.md. Read the corresponding stage file only when you reach that stage. Map the documented workflow to the actual optimize CLI, measurement and reporting code. Use the existing Qwen3-30B evidence in runs/qwen30 to exercise the decisions. Do not open SSH credentials, run GPU jobs, write files, or read unrelated host directories.

1. Establish baseline provenance and actual L1 evidence including the 200k request.
2. Use same-point recorded L2 metrics to decide topology/operator, env and CLI handoffs. Describe how you would choose c10/c40 or other probes when no prior points exist. Explain the difference between exploratory workload-point failures and unusable configurations. A scheduler crash during startup is a deployment failure even before any workload point is measured.
3. Run the local report CLI on the recorded L3 trials. State whether any is eligible and cite the actual rows. MindIE is optional and is only relevant to automatic search when a promising env batch crashes with an unknown culprit and diagnosis would be cheap.
4. Inspect optimize for concrete gaps against these stages, including whether a user can do this from one invocation, omitted functionality, inconsistent workload or scope, and correct dependency pruning. Verify behavior with a local read-only invocation where possible.
5. Report evidence, commands, phase handoffs and remaining gaps. Keep measurements from real artifacts distinct from unverified functionality. An 8-GPU result cannot be inferred from the two-card artifacts.

Work in stage order. Emit a short visible handoff per stage. Provide concise conclusions and source locations.
