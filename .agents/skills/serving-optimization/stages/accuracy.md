# GSM8K stage acceptance

Use this protocol when fixing the Phase 0 task and checking each winner. It applies equally to prepared plans and autonomous trials. Keep accuracy separate from timed samples and the L1/L2/L3 levels.

## Freeze once

Use openai/gsm8k main/test revision `740312add88f781978c0658806c59bc2815b9866`. Deduplicate by original row index and sample 200 without replacement once with seed 42. Save revision, ordered row IDs, question digests and manifest SHA256. Always read the saved list. Send only the question and fixed instruction to end with a standalone `#### number` line. Keep solutions and references out of requests.

Set `task.accuracy` with a `request` dictionary, `concurrency`, `timeout` and optional `model`. Validate actual checkpoint, tokenizer, template, EOS, context, client and server fields. Enable Thinking at the highest verified supported reasoning level where available. Use stable model-recommended sampling, greedy only where appropriate. Sampling and a parser alone cannot establish reasoning mode. Record unsupported or unverified fields. Freeze n=1, no tools, order, concurrency, per-question seed where supported, sampling, template, stop conditions and enough output space for final answers within context. Never shorten generation or change models to fit a deadline.

## Run after timing

Every trial needs a stage. Use the existing task, candidate and fresh output directory with these trial options.

| Timing point | Trial options | Accuracy |
| --- | --- | --- |
| First usable baseline after required L1 and comparable L2 | `--stage baseline` | Automatic fixed anchor |
| Phase 1 selected path | `--stage topology` | Add `--checkpoint` for winner |
| Phase 2 selected env in restored production mode | `--stage environment` | Add `--checkpoint` for winner |
| Phase 3 complete deployment | `--stage cli` | Add `--checkpoint` for winner |
| Fresh baseline after all L3 | `--stage final-baseline` | Automatic |
| Fresh challenger after all L3 | `--stage final-candidate` | Automatic |

Run 200 each time even for an unchanged parent or limited stage. Ordinary search proposals use just their stage with light L1/L2. If a winner has been released, restore its exact effective deployment with `trial --stage topology|environment|cli --checkpoint --accuracy-only` (choose one stage). This adds no L2 coverage. Prefer the timed service after performance work ends. Allow six rounds (1,200 question attempts) for one challenger, five (1,000) with baseline alone and a missing comparison. Budget extra rounds for anomalies and further finalists. Use the official ingress once per set, verify role/replica traffic and aggregate by question ID across the deployment. Record failures and routing.

## Score and decide before promotion

Compare the last visible answer line with the reference's last `####` value. Normalize thousands separators, signs and equivalent decimals for exact numeric comparison. Keep the final answer, finish reason, usage and scoring evidence only. Never infer an answer from hidden reasoning. A normal unparseable ending is wrong and a format error. Truncations, request failures, empty responses or missing questions leave acceptance incomplete with denominator 200. Refill transport gaps only under identical parameters. Never resample mistakes. If the cap was inadequate, correct the shared protocol and rebuild the anchor and all affected rounds.

Record correct/200, accuracy, valid answer rate, truncation rate, request success, failure categories, generated and available reasoning tokens, wall time, changes against Phase 0 and previous stage and flipped IDs in both directions. Check flips even on ties. Save deployment, protocol and results paths in progress.md.

The trial runner compares against Phase 0 and pairs breaches automatically. Use `report` to read the results. Inspect the paired evidence and retain both rounds. Each question is 0.5 percentage points. Within ±2 correct (±1 percentage point) is engineering tolerance only. At −3 or worse freeze promotion and check a paired rerun of anchor and candidate on the same 200 with identical parameters. Two negative breaches require rollback to the last qualified parent. Conflicting outcomes stay unresolved. At +3 or more investigate protocol, sample identity and reproducibility before accepting the gain. Never select the best draw. Missing or unresolved accuracy blocks recommendation.

For state updates, KV indexing, quantization or speculative width changes compare with a trusted reference on triggering inputs and boundaries. For deterministic L1 hash differences check inputs, sampling and boundaries. A speculative/MTP or Graph path can legitimately differ bitwise from a non-speculative reference because verification and batching change reduction order; do not mark that difference as a numerical or state error from the hash alone. Resolve it with a trusted reference/boundary check and this GSM8K round; a confirmed numerical or state error overrides aggregate scores and prunes dependent candidates, while an unconfirmed hash difference is reported as a reviewed path difference. A matching fingerprint cannot replace these checks or GSM8K.
