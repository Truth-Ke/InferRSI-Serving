# Review all research before selecting trials

At the end of research, freeze the working list for this stage. Keep its original IDs and evidence paths. Include all proposed, skipped, pruned, rejected, uncertain and default options, and all alternatives and assumptions. For operator research include every worker, phase, rank and inventory ID, even plumbing, cold paths and unresolved calls. Freeze env candidates and exclusions with Eager IDs before either review. Record unsupported suggestions without IDs only as exclusions.

## First pass by other agents

Choose one of two ways to cover the entire list.

- Prefer a fresh independent Subagent for the full review. Give it all investigators' findings, inventory, target source locations, measured conditions, history, and alternatives. It checks the complete set independently.
- For mutual review each investigator checks every other investigator's entire work. With A, B and C, A checks B and C, B checks A and C, C checks A and B. Reviewing only neighboring assignments leaves gaps. Identify authors and reviewers. Self-review never counts as peer evidence.

Review every claim against the underlying evidence. Independently trace each excluded setting from the actual reader to the branch that consumes it. Look for another reader, reversed exclusion predicates, a changed dependency that reopens a failed branch and the replacement path before the observed fallback. A lack of evidence in the investigator's excerpts is a reason to request the missing source. Reconcile the proposed measurement goal with remaining launch costs and credible alternatives. Inspect actual target readers and defaults, dispatch and lower-level support, hardware, shape and role gates, conflicting values, precedence, dependencies, synergies, hidden fallbacks and missing alternatives. Challenge positive and negative claims. Group only rows sharing the same evidence and conclusion. For each group give IDs, a concrete finding and its source, corrections and any uncertainty. Put decisions without kernel IDs in the existing stage notes.

Collect the reports in this active session. Use foreground calls when available. If an investigator stops, recover its missing research and have an independent reviewer cover the full result. Replace a stopped reviewer. Never report a waiting message as completion. When delegation truly cannot run, mark peer review incomplete, preserve its evidence and continue independent work without presenting unchecked changes as reviewed.

For Phase 2, finish all investigations and draft the complete batch list and exclusions. After peer review run `bash scripts/test-phase2.sh peer "$worker"` for every inventory. Inspect PEER.md before starting the lead review. The peer group lists each examined setting in env. The lead group lists only approved settings in env. New names return to the first pass. See [the review file format](environment/attribution.md).

## Second pass by the lead Agent

After collecting all reviews, merge by original ID with authors, reviewers, findings and conflicts visible. Then **personally recheck the entire merged set** against source, history and measurements, including agreements, rejections and unresolved items. Review cross-group effects and the final batch as a whole. Resolve disagreements with evidence, record remaining uncertainty and write the corrected decisions and rationale in the existing handoff. A union of IDs or a peer's approval alone cannot establish applicability.

Write the reviewed decision and evidence paths in the stage notes before launching the first trial from this research. Reuse unchanged reviewed evidence. New research gets both passes on its complete findings and affected interactions. Routine repeated measurements reuse the decision. No extra GPU launches or user approvals for review.

For Phase 2 retain peer evidence groups in the lead review. Append a specific verdict, source and any corrections for each group, splitting different callers, phases, role conditions or disagreements. Preserve worker-local IDs in each pass. Reject one blanket verdict covering Sage’s 450 IDs across 160 peer groups. A later env investigation requires both reviews again on all new findings and affected interactions. Repair missing or mixed groups before launch.
