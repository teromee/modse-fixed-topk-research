# Benchmark protocol

| Arm | Gated FFN intermediate widths per MoE layer | Experts | Top-k |
| --- | --- | ---: | ---: |
| U: Uniform | 1,024 × 8 | 8 | 2 |
| H: Heterogeneous | 512 × 4, 1,024 × 2, 2,048 × 2 | 8 | 2 |

Both pools have a total intermediate width of 8,192 per layer, so bias-free gated experts have equal total matrix parameters at the same model dimension. The uniform route selects 2,048 intermediate units; H can select 1,024–4,096. These are starting configurations, not tuned results.

Hold non-expert architecture, router, objective, data, tokenizer, and initialization policy constant. Use at least three paired seeds with matching data order within each pair. Match optimization schedules by progress toward the primary training-compute budget, and disclose the convention. Perform a separate matched-token comparison with schedule fixed by token progress.

For selected width sum *W*, ideal expert matmul cost is *6dW* forward FLOPs per token per layer if a multiply-add counts as two FLOPs. Log realized expert shapes and padded work rather than counting masked dense multiplies as skipped. Include shared compute and forward/backward work under a common convention; state whether optimizer work is in the budget. Score held-out loss at 10%, 25%, 50%, 75%, and 100% of a budget fixed before inspecting outcomes, and record tokens and steps at each checkpoint. Report all paired differences.

On one GPU, fix precision and runtime; sweep feasible batch sizes and prompt lengths, warm up both versions, interleave timed repetitions and fix output length. Measure median and p95 time to first token and inter-token latency, prefill/decode throughput, peak VRAM, ideal and executed expert work, and activation by width class. Record capacity overflow or drops and report no-drop and deployment settings separately. Assess quality on predeclared workloads; do not use router scores as a proxy for difficulty.

**Decision rule:** Predeclare the allowable quality loss. H is useful architecturally only if it stays within that tolerance at the final matched budget while reducing active compute. A serving result also needs a measured latency or throughput benefit without an unacceptable tail regression. Report reversal, null results, and arithmetic savings with no speedup honestly.

| Outcome | Uniform | Heterogeneous |
| --- | --- | --- |
| Final held-out loss at matched FLOPs | Not run | Not run |
| Mean active expert FLOPs per token | Not run | Not run |
| p95 inter-token latency | Not run | Not run |
