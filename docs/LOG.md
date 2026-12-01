# Experiment log

Dates below are merge dates, not inferred GPU run times. The linked recipes own the complete
setups, per-seed numbers and limitations. This index includes negative and post-hoc results.
Code-only changes and documentation fixes are not experiments.

| Date | Question and arms | Verdict | Evidence |
|---|---|---|---|
| 2026-11-19 | Can reasoning SFT, verifiable RL and offline post-training recipes improve toy arithmetic? | Improvements depend on the starting policy and reward. No general ranking of recipes. | [Offline recipes](recipes/offline-recipes.md), [PR #20](https://github.com/d41sys/minigpt/pull/20) |
| 2026-11-19 | Do GRPO variants separate when reward, tasks and compute match? | Most differences do not separate. The clip cap and KL estimator are separate experimental factors. | [RL losses](recipes/rl-losses.md), [PR #21](https://github.com/d41sys/minigpt/pull/21) |
| 2026-11-19 | Can reward shaping control reasoning length? | Results depend on the base policy and effort budget; accuracy and length must be reported together. | [Length budget](recipes/length-budget.md), [PR #22](https://github.com/d41sys/minigpt/pull/22) |
| 2026-11-19 | Can specialist policies be consolidated by on-policy distillation? | Stage order and teacher/student size matter. Different recipes do not share one winner. | [Consolidation](recipes/consolidation.md), [PR #23](https://github.com/d41sys/minigpt/pull/23) |
| 2026-11-22–25 | Which toy DeepSeek-V4 parts help: Muon, MoE, MTP, hyper-connections, compressed sparse attention? | Muon carries the largest equation-loss gain. Dense plus Muon can beat the combined model. Size-matched controls weaken claims about MoE. | [V4 experiments and controls](recipes/deepseek-v4.md), [PR #37](https://github.com/d41sys/minigpt/pull/37) |
| 2026-11-27 | Does LoRA match full fine-tuning? | Frozen embeddings prevent the planned SFT arms from learning new trace letters. Post-hoc embedding training narrows that gap. GRPO LoRA does not separate from full fine-tuning. | [LoRA](recipes/lora.md), [PR #38](https://github.com/d41sys/minigpt/pull/38) |
| 2026-11-27 | Merge, rejection-sampled fine-tuning or multi-teacher distillation? | Task arithmetic does not beat the base by the verdict threshold. Tuned distillation does not separate from rejection sampling; the latter costs much less here. Expert-seed controls are follow-ups. | [Merging](recipes/merging.md), [PR #45](https://github.com/d41sys/minigpt/pull/45) |
| 2026-11-27 | Can replay prevent forgetting during continued pretraining? | Replaying TinyStories reduces forgetting while fitting Shakespeare. Low constant learning rate is not a substitute for replay. | [Domain adaptation](recipes/domain-adaptation.md), [PR #40](https://github.com/d41sys/minigpt/pull/40) |
| 2026-11-27 | Does a larger CISPO cap change the RL-loss verdict? | Clipping remains rare in the logged sweep. Inner steps were already `--mu 4`, not the default one-step update. | [RL-loss follow-up](recipes/rl-losses.md), [PR #41](https://github.com/d41sys/minigpt/pull/41) |
| 2026-11-27 | Distillation then RL versus either alone? | The combination wins neither comparison. The measurable effect is the distillation optimizer, not whether teachers were RL-trained. The Muon follow-up is post hoc. | [OPD then RL](recipes/opd-then-rl.md), [PR #46](https://github.com/d41sys/minigpt/pull/46) |
| 2026-11-27 | Process versus outcome verifier for best-of-N and RL? | PRM beats ORM at best-of-16 but does not separate from majority voting. PRM-shaped RL does not separate from outcome-only RL. | [PRM](recipes/prm.md), [PR #49](https://github.com/d41sys/minigpt/pull/49) |
| 2026-11-27 | Input/output safety classifier versus activation probe? | The probe beats from-scratch classifiers. In the post-hoc same-exposure control, a policy-initialised output classifier beats the probe; the input classifier does not separate. | [Constitutional classifiers](recipes/constitutional-classifiers.md), [PR #51](https://github.com/d41sys/minigpt/pull/51) |
| 2026-11-28 | Modern block versus GPT-2 block, then a 50M chat model? | Modern block improves held-out loss across four seeds. GQA does not separate. The one-seed chat model remains weak; SFT and pretrain do not separate on the four benchmarks. | [Chat model](recipes/chat-model.md), [PR #55](https://github.com/d41sys/minigpt/pull/55) |
| 2026-11-28 | Does RL add to calculator-tool SFT? | No measurable difference from SFT. A no-tool control starts at the floor; longer SFT also reaches the RL arm's range. | [Tool RL](recipes/tool-rl.md), [PR #56](https://github.com/d41sys/minigpt/pull/56) |
| 2026-11-30 | English-only versus 80/20 English/Vietnamese (by bytes) pretraining at 5M parameters, equal steps? | Mixed cuts Vietnamese test bits per byte by a mean of 1.91 (every seed improves, 1.71–2.07). English cost +0.039 passes the committed paired rule but not the stricter range rule (gap 0.0125 < range 0.023). | [English/Vietnamese](recipes/english-vietnamese.md), [PR #94](https://github.com/d41sys/minigpt/pull/94) |
| 2026-12-01 | Can a named RL framework (verl 0.7.1, vLLM rollout) run GRPO with LoRA on Qwen3-1.7B, GSM8K? | Functional check passes on attempt 10 of 10: three optimizer steps with finite losses. Held-out 0.684 before and after (no measurable difference; not a capability claim). Needed FSDP1, two processes on the rollout GPU and a `\boxed{}` scorer. | [Framework RL](recipes/framework-rl.md) |
| 2026-12-01 | Does 2-GPU DDP reproduce 1-GPU gradient accumulation at equal global batch, and what does a second RTX 4090 buy? (5M and 50M shapes; 4 GPUs not measurable here) | Parity holds on 4 seeds (largest final test-loss gap 2.3e-06; ranges coincide). Two cards gave 1.50-1.65x tokens/s on the 50M shape and 1.66-1.75x on the 5M shape (efficiency 0.75-0.87, shared server, 3 repeats). | [DDP scaling](recipes/ddp-scaling.md) |

## Adding an experiment

Before running seeds, commit the setup, comparison budget and verdict rule in its recipe.
Afterwards, add a dated row here, including a failed or null result, and link the recipe.
Name post-hoc arms explicitly. Keep per-trial numerical records in the JSONL leaderboard;
this page indexes questions and verdicts rather than duplicating their tables.
