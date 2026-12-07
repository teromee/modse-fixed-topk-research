# Same Top-k, Different Compute

![Concept illustration of variable-width expert routing](cover.jpg)

*A research proposal about routing to fixed-width experts of different sizes.*

https://music.youtube.com/watch?v=OwIHFkCbHec&si=7QgSjfnZUpZW9LtL&drli=1

**Status: design and benchmark plan.** No trained model, latency result, or efficiency gain is claimed.

A sparse mixture-of-experts model usually picks a fixed number of experts per token. If the experts are all the same width, every route does the same expert feed-forward work. I wanted to pull those two decisions apart. Keep the number of selected experts fixed, but let the choice of experts change how much compute the token gets.

[Mixture of Diverse Size Experts (MoDSE)](https://aclanthology.org/2024.emnlp-industry.118/) already establishes the underlying architecture. My question is narrower: **Can fixed-top-k MoDSE match the quality of a uniform-width MoE at lower average active compute, and does that show up in measured latency?**

```mermaid
flowchart LR
 A[Token A] --> R1[Top-2 routing]
 B[Token B] --> R2[Top-2 routing]
 R1 --> S[Small: width 512]
 R1 --> M1[Medium: width 1024]
 R2 --> M2[Same medium expert: width 1024]
 R2 --> L[Large: width 2048]
 S --> O1[Token A blend]
 M1 --> O1
 M2 --> O2[Token B blend]
 L --> O2
```

Both tokens select two experts and each expert runs end-to-end at its own fixed width. Nothing resizes or edits the checkpoint. Small + medium selects 1,536 intermediate units; medium + large selects 3,072. For a bias-free gated feed-forward expert with model dimension *d* and width *w*, the weights total *3dw*. The example routes therefore differ by 2× in selected expert weights and ideal expert matrix work. They do not imply a 2× difference in total FLOPs, VRAM, or latency. Attention, routing, dispatch, padding, and memory traffic still matter.

## The experiment

Train a uniform and a heterogeneous model with the same backbone, expert count, top-k, total expert parameter count and training recipe. Chart held-out loss at matched training FLOP checkpoints across several paired seeds. Then measure actual inference latency and throughput on the same GPU. Inspect which experts get used, whether one width class starves, and whether an apparent speedup depends on one batch shape.

I’m deliberately leaving slimmable experts, per-request compute budgets, multi-GPU placement and KV-cache tiering out of the first experiment. If selection alone cannot move the quality–cost tradeoff, stacking mechanisms on top makes it harder to tell what helped.

[HMoE](https://aclanthology.org/2025.emnlp-main.1115/) is a close comparator: it also uses heterogeneous experts, but adds a training objective favoring smaller ones. That objective belongs in a follow-up ablation. In a neighboring study, [Wu’s preprint](https://arxiv.org/html/2612.06928v1) reported that six adaptive-compute designs beat a uniform baseline early and lost at the longer budget. Those variants are not this fixed-top-k experiment. The useful lesson is to measure the learning curve rather than promote an early lead into a result.

[Read the benchmark protocol](BENCHMARK.md).
