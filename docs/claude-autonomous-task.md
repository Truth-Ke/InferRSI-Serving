# Autonomous acceptance on MetaX

> Historical fixture for its recorded revision. For new acceptance start a fresh session, run scripts/update-claude.sh first and follow AGENTS.md and the current stage Skill. Old bridges without --stage, packaged GSM8K data and review inputs cannot run the current workflow. Historical outputs lack the new accuracy checkpoints.

Install the project first with the exact command below and verify the installed CLI. Then perform the entire optimization yourself. The operator has supplied no candidate list. Your job is to investigate, choose the workload and candidates, execute each stage, read real measurements, adapt, and deliver an L3 conclusion. Do not finish after an install, a probe, a proposed plan, or an L2 result.

Run these commands from the project root:
- `bash runs/claude-autonomous/install.sh`
- `python3 runs/claude-autonomous/bridge.py sync`
- `python3 runs/claude-autonomous/bridge.py probe`
- `python3 runs/claude-autonomous/bridge.py help`

Read /home/tk/work_new/tmp.md sections 2–5 as the controlling plan and the project README and stage Skill. Load each stage file as you reach it. Target /mnt2/models/Qwen3-30B-A3B-Instruct-2507 in the authorized MetaX container. Start with the bridge's fixed 2-card allocation 6,7. It checks these cards before each trial. If 0 or 1 is occupied, record that 8-card verification is blocked. Do not use other GPUs or stop existing services. Keep changes in runs/claude-autonomous only. Never read credentials.

The bridge runs the real project on the target and returns trial rows. It contains no proposals. Use Write to create candidate and scenario JSON files inside runs/claude-autonomous. Invoke:
`python3 runs/claude-autonomous/bridge.py trial ATTEMPT candidate.json scenarios.json`
Use unique attempt names. The scenarios JSON has {"task":{"acceptance_scenarios":[...],"throughput_scenario":"NAME"},"points":[...]}. Keep that task object identical across attempts. The exact L3 acceptance rows are level L3 and acceptance true. Use native SGLang options confirmed in target help. Use timeouts suitable for startup and context. Bash trial calls can take minutes; use up to 600000ms or run in background and wait for its actual completion. Do not leave trials running when you finish.

Phase 0: investigate model, engine, possible operator paths and topology; construct a runnable baseline yourself. Run L1 basic and multi-request tests and the long context appropriate to the task (200k is a relevant probe if the model and current configuration allow). Measure a common L2 workload point before comparing.
Phase 1: independently research a real operator/topology variation and test at least one supported candidate on the exact same allocated devices. Note which topology variants cannot be tested with that allocation.
Phase 2 follows stages/2-environment.md. Capture or reuse the chosen execution path, cover the inventory with parallel source investigations and record missing evidence. Restore the original deployment. Combine compatible high-confidence improvements into one measured batch per parent and role. Revert failed batches, prune dependent proposals and continue independent directions. Only investigate an unclear, high-value env crash when cheap.
Phase 3: use preceding metrics and target help to choose and test a server CLI change, not a prefilled recipe. Run comparable L2 probes; c10/c40 are suggestions, not gates. Retain findings even when no SLA passes.
Final: independently start baseline and the preferred candidate in fresh L3 trials with the exact formal points. Write the task object by itself in report-task.json, then run `python3 runs/claude-autonomous/bridge.py report report-task.json`. Check cleanup and state the actual outcome even if no candidate meets SLA.

For each research stage, follow stages/review.md before selecting trials. Collect full peer findings, merge them, then personally review the entire merged result. Record the two passes and evidence paths. A queued helper, a partial inventory or a successful process exit alone cannot establish completion.

After each phase emit a visible short handoff naming what you chose, why, what you measured, and the artifact path. At final provide a compact chronological report. Point out blockers if a stage genuinely cannot run, and continue any independent authorized work. Do not substitute previous measurements or static code inspection for this exercise.
