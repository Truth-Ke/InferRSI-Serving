# Establish a runnable baseline

After research and before the first launch, follow [both full review passes](review.md). Include the target stack, runnable baseline, load, device ownership and length assumptions.

Run `python -m inferrsi_serving discover --python <target-python> --model <checkpoint-directory>` inside the target container. Check the target server, benchmark and router help where relevant, installed source, model configuration, assigned GPU IDs and active device use. Identify applicable operator paths, supported parallelism and existing deployment parameters before choosing what to launch. Use explicit arguments or a documented native auto-selection and record which backend the logs confirm.

If there is no usable deployment, assemble a concrete baseline with the target options and fixed GPUs. Start with an L1 basic request, relevant single long-context request and multi-request case. For long context, tokenize or inspect input lengths and leave output headroom. Validate actual input length through the raw result. Then measure a baseline with the representative workload. Use L2 for exploration and the task's independent L3 record for final comparison.

Example: a known 4-GPU Qwen deployment provides the model, device IDs and server argv. Reconstruct the command in a candidate file and test a streaming request and length-sensitive workload. Handoff includes the actual backend, full launch configuration, GPU list, comparable workload and output paths.

MetaX reference when available: Agent4Kernel’s `sglang-environment-readiness`. Set require_idle_gpus on shared test hosts. Inspect per-card utilization and process allocations in addition to the device list before a hardware trial. A visible card may already be busy.

Before launching, set the task's baseline_id and verification_checks for long L1 requests required on the baseline and every fresh L3. Use exact_input_tokens for an exact token workload, min_input_tokens for a lower bound, and min_output_tokens for required generation. Choose a supported token ID replay mode when exact input length matters. For native SGLang random-ids this can be --tokenize-prompt with --random-range-ratio 1. Compare measured input_lens and output_lens with the target before claiming an exact length. Keep the task identical throughout. Check the startup log's auto-selected backend and avoid duplicating that default.

Use this order: sync the current code when remote, probe, then check target help. Record the target package versions separately from the active source revision. Read the structured model config, quantization, physical device links and memory. If a fact is unavailable, mark it unknown. Estimate final reserve from the first measured startup, functional and timing costs. Keep comparable L2 points close to the intended L3 pressure.
