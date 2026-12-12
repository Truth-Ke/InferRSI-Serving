# Search selected environment overrides

Read calls, defaults, hardware/build predicates and relevant commits in the deployed version. Consider confirmed common optimizations too. Resolve overriding flags and known conflicts. Start with a high-confidence, correctness-preserving set. Add compatible variables in batches when confidence and shared dependencies justify it. Benchmark only increments worth their cost.

Example: A and B cover different executed paths and the target commits confirm both predicates. Try A+B together. If a later batch crashes and the bad setting is known, remove it and close its dependent branch. If it is unknown, revert and try the next batch by default. For a promising batch, read existing logs or try one cheap split if it can salvage the likely gain. If the cheaply obtained evidence is inconclusive, drop the batch and continue. Handoff the full effective environment and its measurement.

For each selected or rejected variable, distinguish its declaration from use sites. Search literal names as well as structured accessors and follow aliases or string readers. Check version-specific commits if available. A missing search hit means unknown. Record one supporting call site and activation condition for a high-confidence candidate. An exploratory load failure alone cannot prove an environment setting is broken.
