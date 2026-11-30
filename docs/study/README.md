# Study notes: what to know before running the next round

These pages explain the topics in [`../roadmap.md`](../roadmap.md) before any of it is built.
They contain no minigpt results. Each topic has the same shape: what it is, why it matters, how
it works, what goes wrong, what minigpt will measure, and what to read next. Each page ends with
a self-check.

![minigpt roadmap: four tracks in order, foundation, architectures, job-specific work and an automated experiment loop, each listing its items and its study page](../diagrams/minigpt-roadmap.svg)

## Reading order

| # | Page | Read before | Figure |
|---|---|---|---|
| 1 | [`01-foundation.md`](01-foundation.md): multi-GPU, resume, profiling, evaluation statistics, data hygiene | Track 1 | |
| 2 | [`02-architectures.md`](02-architectures.md): fair comparison and the nine arms | Track 2 | [`minigpt-arch-zoo.svg`](../diagrams/minigpt-arch-zoo.svg) |
| 3 | [`03-post-training-and-serving.md`](03-post-training-and-serving.md): coding RL, off-policy RL, quantization, decoding, frameworks | Track 3 | |
| 4 | [`04-self-improvement.md`](04-self-improvement.md): what labs say, and the toy experiment loop | The last track | [`minigpt-experiment-loop.svg`](../diagrams/minigpt-experiment-loop.svg) |
| 5 | [`05-other-labs.md`](05-other-labs.md): Google and the Chinese labs beyond DeepSeek | Any time; reference | |

Background that already exists in the repo:

- [`../algorithms.md`](../algorithms.md): every training loss in minigpt in one table.
- [`../labs.md`](../labs.md): the DeepSeek, Anthropic and OpenAI pipelines, stage by stage.
- [`../job-market.md`](../job-market.md): what the postings ask for, and how each track maps to it.

## If time is short

1. Read the evaluation-statistics section of page 1. Every later comparison depends on it.
2. Read the "how to compare architectures fairly" section of page 2.
3. Skim the tables at the end of pages 2 and 3.

## How to read the sources

Each page separates three kinds of statement:

- **What a source says.** Linked. If the source was read only as an abstract or in part, the page
  says so. Numbers from labs are at their scale and are not predictions for minigpt.
- **Textbook knowledge.** Stated without a link.
- **What minigpt plans to test.** Always phrased as a plan.
