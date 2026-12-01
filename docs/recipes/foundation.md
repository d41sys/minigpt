# Training and evaluation foundation

The implementation issue list is [#86](https://github.com/d41sys/minigpt/issues/86).
This page fixes the measurement protocol before running the comparisons. It is not a results table.
The [study notes](../study/01-foundation.md) explain the concepts.

## Training correctness

A two-process CPU/gloo test compares the same initial model at equal global batch with a
single-process accumulated run. Dropout is disabled for this parity check. Final parameters and
losses must agree within the tolerance in the test. This checks gradient averaging and data
partitioning, not GPU scaling.

Resume is checked separately with dropout enabled, shuffled deterministic data and an unchanged
schedule horizon. An interrupted and resumed run must match the uninterrupted final parameters.
The test also rejects changed training data or incompatible hyperparameters. Changing GPU count
changes stochastic training semantics; it must not be called exact resume.

## GPU timing

Use one process per selected GPU and at most one of our processes on each GPU. Record other GPU
users and the hardware in the manifest. Compare 1 and 2 devices at an unchanged global batch;
4-device timing waits until all four devices can be used without crowding other jobs.
The 1 versus 2 GPU measurement is in [ddp-scaling.md](ddp-scaling.md).

For each measured configuration, report training-only tokens/second, wall time, peak CUDA memory
and the approximate FLOPs/token model. Exclude compilation from steady-state throughput and report
compilation time separately. A three-step profiler capture identifies the largest costs. Report
MFU only when the dense peak throughput at the selected dtype is explicitly supplied. Do not use
sparse tensor-core peak for dense training.

Precision comparison: fp32, bf16 and bf16 with compilation, on identical tokens and model shape.
A timing on a reduced model is labelled a micro-benchmark, not a prediction for the 50M model.
Shared-GPU timing is observational, not evidence of a small speed difference.

## Paired evaluation

Compare scores for exactly the same ordered item IDs. Report arm minus baseline for accuracy and
length-normalised accuracy, paired standard error, normal-approximation 95% interval and minimum
detectable effect at 5% two-sided level and 80% power. These item intervals do not replace training
seed variation. Cluster by source where items share an underlying document or task.

For the chat model, only a pretrain/SFT pair with the same benchmark item IDs qualifies. An old
JSON without item IDs must be re-scored, not assumed to align. If either checkpoint is unavailable,
record that limitation rather than reconstructing a paired covariance from aggregate accuracies.

For reasoning, report both any-success `pass@k` and all-success `pass^k` on the same sampled
completions. A sample with one success and three failures contributes to pass@4, not pass^4.

## Bits per byte and the leaderboard

Score a fixed UTF-8 text, not a token-count-derived text split that moves when the tokenizer
changes. Every target token is scored once, including the last partial window. EOS provides the
first context token; later non-overlapping windows start from the preceding text token. Record
that boundary convention, context length, token count, byte count and exact text hash.

The JSONL ledger records arm, training seed, source commit, status and metric. `keep`, `discard`
and `crash` all remain in the file. A crash has no metric, not zero loss. No automatic ranking is
valid across different text hashes, boundary conventions or comparison budgets.

The existing GPT-2-block and modern-block results remain in [chat-model.md](chat-model.md).
They cannot become new fixed-text bits-per-byte measurements by multiplying their rounded loss
with an approximate token/byte ratio. Seed rows added to the leaderboard must come from scoring
retained checkpoints or an explicitly labelled new run. The first rows are in [../leaderboard.md](../leaderboard.md).

## Data hygiene

See [the pipeline reference](data-hygiene.md). Report exact, near-duplicate, quality and benchmark
overlap removals separately, in the pipeline's stated order. The same row is not counted in every
stage. Use a seeded planted-leak fixture to check recall before treating zero observed overlap
as meaningful. A small corpus scan is labelled with its actual size; it is not the full chat mix.

The primary architecture adoption rule stays the existing four-seed range rule: non-overlapping
ranges and a gap wider than the larger range, on validation and test. Exploratory three-seed
architecture sweeps can shortlist candidates but cannot silently replace the four-seed verdict.
Accuracy comparisons at 200 tasks additionally need a gap exceeding 0.05. Commit any changed
protocol before running the affected seeds.
