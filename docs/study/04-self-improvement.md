# Study 4: self-improvement and the experiment loop

This page covers the last item of the [roadmap](../roadmap.md): an automated experiment loop in
which an agent proposes a config change, a short job runs, the paired evaluation is read, and a rule
fixed in advance keeps or rejects the change. It first sorts what labs say about "recursive
self-improvement" into what is published and what is not, then specifies the toy loop, then covers
the one failure that decides whether the loop is worth running: accepting noise. The "will measure"
part is a plan. The only minigpt numbers quoted come from the README and `docs/recipes/`.

**Reading time:** about 20 minutes. **You can skip this if** you can state the accept rule you
would commit to before trial 1, and say why the best of many noisy trials overstates its gain.

A sentence with a link is what that source says. "Secondary" means I could only find reports about
the document, not the document. A sentence without a link is textbook knowledge. "Plan" marks what
minigpt has not done. Paired statistics and the minimum detectable effect (MDE) are defined in
[01-foundation.md](01-foundation.md#4-evaluation-statistics).

## 1. Recursive self-improvement and its toy version

**What it is.** **Recursive self-improvement (RSI)** means a system that makes itself better at
improving itself, so each round of improvement speeds up the next. A weaker and much more common
thing is **AI-assisted research**: agents write code, run experiments and read results while humans
choose the questions and approve the changes. Almost everything labs describe is the second kind.
The loop in this roadmap is also the second kind, at toy scale. It changes a training config, not
the model's own weights or its own proposer.

**Why it matters.** Several labs now name a team, a safety threshold or a job after it. The tables
list what each says, with the date and how the notes read it. They record what the labs say, not
whether it is true.

| Who | Date | What it says | Source and how read |
|---|---|---|---|
| OpenAI, RSI team | posted 5 Aug 2026 (board API); read 2026-11-30 | "The Recursive Self-Improvement (RSI) team works across research, engineering, product, and infrastructure to build AI systems that accelerate and ultimately conduct high-quality research at OpenAI." Duties include "Design evaluations for research judgment, hypothesis generation and testing, and long-horizon experiment execution." and "Improve model research capabilities through agent harnesses, synthetic data, RL environments, and model training." | [Ashby posting](https://jobs.ashbyhq.com/openai/7243bdb7-7f75-4dff-a10f-18bd7296f632), read in full |
| OpenAI, RSI Safety | posted 7 Aug 2026 (board API) | "Preparedness is hiring strong technical executors to support preparations for accelerated AI development, which may culminate in recursive self-improvement." Focus areas: scalable oversight, automated auditing, monitorability including chain-of-thought monitorability, "training model organisms of misbehavior", and "Track progress toward automation of technical staff". | [Ashby posting](https://jobs.ashbyhq.com/openai/5a9e68f6-30b5-40c0-aa8c-c822c59140d0), read in full |
| OpenAI, GPT-Red page | 15 Jul 2026 | Agents "are already being used to improve the capabilities of our next-generation models" (Next steps). The page's subject is GPT-Red, a self-play reinforcement-learning red-teamer whose attacks are used to adversarially train production models for prompt-injection robustness; it links a [paper](https://cdn.openai.com/pdf/gpt-red-automated-red-teaming-via-self-play-at-scale.pdf) that I did not open. | [page](https://openai.com/index/unlocking-self-improvement-gpt-red/), read |
| OpenAI, research acceleration | 18 Nov 2026 | OpenAI's estimate of tasks agents complete with no human intervention rose from 23% (March) to 46% (October) for tasks that take a human 2 to 4 hours, and from 13% to 35% for 4 to 8 hours. Researchers in pretraining, post-training and safety monitoring (1 to 4 each) said people originated all the ideas they named for GPT-6 Astra; for GPT-6.2 Astra, pretraining researchers described developing ideas in conversation with Codex, and one credited Codex with key insights. The page says it "should not be read as an intention to pursue full RSI". All figures are OpenAI's own estimates and self-reports. | [page](https://openai.com/index/research-acceleration-jagged-frontier/), read |
| OpenAI, GPT-6.2 card | 23 Nov 2026 | "GPT-6.2 meets the High threshold for AI Self-Improvement capabilities"; High means "assistance equivalent to each researcher having a strong mid-career research engineer as an assistant". On one internal evaluation (KernelGen 1P) it scored below the screening cutoff, within 2.77% of GPT-6.2 Astra; OpenAI says it "took a conservative approach and applied the safeguards for a High classification". | [card](https://deploymentsafety.openai.com/gpt-6-2-chatgpt/ai-self-improvement-capabilities), read |
| Anthropic Institute, "measuring the pace" | Aug 2026 data | Labs "increasingly use AI to build future AI models". Claude "leads" 26% of AI R&D work, more than 90% of it is "AI collaborates" or above, and Claude is "not operating fully autonomously for any measured subset". | [Anthropic Institute](https://www.anthropic.com/institute/measuring-pace-of-ai-development), read |
| Anthropic, August 2026 Risk Report, and METR's review | Aug and 5 Nov 2026 | Anthropic: "We believe our internal AI R&D efforts are significantly faster than they would be without AI assistance, but not yet by a factor of 2 (though we are uncertain and measurement is difficult)." METR's review of that section calls the conclusion on the 2x threshold "overstated" and says it is plausible the threshold was crossed by 15 July. METR's own assessment is that Anthropic is likely improving capabilities on well-specified tasks at around twice the pre-October-2025 rate (range 1.3x to 3x), mostly through AI use. | [METR review of the Risk Report section](https://metr.org/blog/2026-11-05-rd-section-anthropic-risk-report-august-2026-review) (quotes the Risk Report; I did not read the [Risk Report](https://www.anthropic.com/aug-2026-risk-report) itself); [METR assessment](https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment), executive summary read |
| Anthropic, recursive self-improvement page | read 2026-11-30 | More than 80% of merged code was written by Claude (May 2026). Automated weak-to-strong-supervision researcher agents recovered 97% of the performance gap in 800 hours for about $18,000, with humans choosing the problem and rubric. "We are not there yet". | [Anthropic Institute](https://www.anthropic.com/institute/recursive-self-improvement), read |
| Sakana AI, RSI Lab | posting undated | The lab is "tasked with redesigning the AI development process itself with AI." Duties: "Discover fundamental new laws of machine intelligence that bend the scaling curve." "Build world models that serve as verifiable simulators for agentic reasoning and planning." "Apply open-ended evolutionary dynamics to high-stakes algorithmic domains, such as cybersecurity." "Build the systems and infrastructure backbone of the RSI loop." | [posting](https://sakana.ai/careers/member-of-technical-staff-rsi-lab/), read in full; a second Sakana listing calls LLMs "a technical cornerstone of our RSI research" (listing only) |
| DeepSeek, Frontier role | undated | The group's scope is "持续学习、模型自进化、下一代模型架构、下一代学习算法" (continual learning, model self-evolution, next-generation architectures, next-generation learning algorithms). Its bonus list includes "self-evolve、auto research、AI for AI". | third-party mirror, [jobs.ivyea.com](https://jobs.ivyea.com/jobs/2372), read |
| Microsoft MSR India | undated | Posting titled "Sr Researcher, Self-Evolving Agentic Systems". | title only |

Google's rows below come from the documents themselves where marked "read". The Financial Times
interview is behind a paywall, so only its headline was read.

| Who | Date | What it says | Source |
|---|---|---|---|
| Gemini 4 Argon safety report | published 13 Oct 2026 | §3.4.2: "no significant end-to-end acceleration of AI R&D, AI-driven or otherwise"; the risk from AI-driven AI R&D is "currently low". Most production code at GDM is over 75% AI-written. Fully delegated pull requests rose from 7.5% (April) to 11.9% (September), and about 88% still needed human steering or authorship. Google's internal capability index (GCI) grew 0.091 points a month before 1 April 2026 and 0.118 after, a difference "not statistically significant"; Argon is above the fitted trend, which the report attributes to organisational investment and training compute rather than AI-driven acceleration. Argon solves about half the challenges in the internal ML R&D evaluation, and the report says Google has not passed the two ML R&D critical capability levels. | [PDF](https://storage.googleapis.com/deepmind-media/gemini/gemini_4_safety_report.pdf), §3.4.2 read (report pp. 74-78) |
| Sergey Brin, roundtable | reported 17 Oct 2026 | "starting to get onto that RSI treadmill"; "our researchers and the model work hand in hand to make the next version of the model". | secondary: [TNW](https://thenextweb.com/news/sergey-brin-gemini-recursive-self-improvement-safety-report), which attributes the first phrase to Business Insider; neither original opened |
| Koray Kavukcuoglu, DeepMind podcast | 19 Nov 2026 | From 24:40: there are "pockets of that pipeline that we can rely on models to do the work by themselves", and Gemini "is one of the most critical things that we rely on while building the next version of Gemini". On the full loop: "We are a bit far away from that", and "I don't want to give the impression that at least for us ... we have a full RSI loop". Asked whether an AI could make the jump from RNN to Transformer: "At some point it will, yes ... I don't think we are there." | [podcast, from 24:40](https://www.youtube.com/watch?v=FORdPIWOH5k&t=1480s), read from the captions |
| Financial Times interview | 29 Nov 2026 | Headline: "Google DeepMind chief says recent leap in AI capabilities is from self-improvement". Body not read. | [FT](https://www.ft.com/content/f39caa56-dcac-4a01-83d2-64979e5709b1), headline only; secondary: [AI Buzz Wire](https://aibuzzwire.news/en/article/google-deepmind-kavukcuoglu-recursive-self-improvement-gemini-cadence-ft) |

The three Google sources do not agree in tone: the safety report finds no significant acceleration,
the podcast says the full loop is "a bit far away", and the FT headline credits self-improvement for
a recent leap. This page does not reconcile them. The podcast also has a sentence about compute
whose captions read "there is a percentage of compute that runs in Gemini that is that isn't under
the control of the agents that like they run experiments", which is ambiguous, so it is not
paraphrased here.

The Argon safety report says its training data include "generated synthetic data", that supervised
fine-tuning thought traces "are generated by reasoning models", and that closed-loop adversarial
generation was integrated "directly into the post-training environments used to train Gemini 4
Argon". It does not describe a model generating data for its own successor. A second first-party
Google result is AlphaEvolve, which found a matrix-multiplication tiling heuristic for a Gemini
training kernel: a 23% kernel speedup and 1% less total training time
([arXiv 2506.13131](https://arxiv.org/abs/2506.13131) §3.3.2). That is kernel tuning, not
self-improvement of weights or data.

*What is and is not published.* Labs publish related pieces, not a recipe called RSI. Published
examples: a self-play red-teamer whose output trains production models (GPT-Red, above); AlphaEvolve
tuning a training kernel; Anthropic's automated weak-to-strong researchers, where humans chose the
problem and the rubric; and Andrej Karpathy's
[autoresearch](https://github.com/karpathy/autoresearch) (MIT licence), in which an agent edits one
training file under a fixed 5-minute budget, scored on validation bits per byte, with
human-written instructions in `program.md`. Autoresearch is a public small experiment loop of the
same kind as this page's, not evidence of a model training its successor. Most of what labs report
is agents measured as a share of research tasks or merged code, capability thresholds in safety
frameworks, and teams working on oversight of such agents. This page did not search every lab's
publications, and none of the documents above gives a verified method for a model to train its
successor, so the toy version below is built from first principles.

**How it works.** The loop has five steps and a log.

![Diagram of the experiment loop: five stations in a ring (propose, train, evaluate, decide, update) with every trial written to a log at the centre, and three boxes outside the ring listing what a human fixes in advance, the two control proposers, and the held-out test that the loop never sees.](../diagrams/minigpt-experiment-loop.svg)

What is fixed before trial 1 and who may change it:

| Item | Fixed by | Content (plan) |
|---|---|---|
| Search space | human | a short list of config fields and allowed values, for example learning rate, warmup, batch size within a token budget |
| Budget per trial | human, enforced by the harness | tokens or steps and seeds; the proposer cannot raise it |
| Metric and data | human | the paired evaluation of page 1 on a validation split |
| Accept rule | human, committed before trial 1 | the threshold below |
| Held-out test | human | scored once, after the last trial |

```text
config = BASELINE; log = []
for trial in 1..N:                                    # N fixed in advance
    proposal = proposer(config, log)                  # one change; must lie in SEARCH_SPACE
    base = train(config,   seeds=S, budget=B)
    cand = train(proposal, seeds=S, budget=B)         # same seeds, same data order
    d = paired_differences(cand, base, split=VALIDATION)
    accept = ci_lower(d, level=1 - ALPHA / N) > DELTA # rule fixed before trial 1
    log.append(trial, proposal, d, accept)            # rejected trials are logged too
    if accept: config = proposal
report(evaluate(config, split=HELD_OUT_TEST))         # once, after the last trial
```

The accept rule has two numbers. $\alpha/N$ is a Bonferroni split of the 5% error rate across the $N$
trials, so the chance of accepting any change that does nothing stays near 5%. $\delta$ is a margin
and should not be below the MDE of the validation set, because a smaller gain cannot be told from
zero by that set: $\mathrm{MDE} \approx (1.96 + 0.84)\thinspace \mathrm{SE}(\bar d)$ (page 1). The loop can
therefore only find changes larger than the MDE, and a run of rejections may mean "no change this
large exists", which is an acceptable outcome under the roadmap's rules.

Two controls run the same loop with the same $N$ and $B$. *Random search* samples a proposal
uniformly from the search space; if the agent cannot beat it, the agent adds nothing. The *no-op
proposer* re-runs the incumbent with new seeds as the "candidate", so every accept is a false
accept, and its accept rate measures the rule's real error rate. With the two controls the full
experiment costs three loops of $N \times S \times B$ each.

**What goes wrong.**

- *Accepting noise (the winner's curse).* If $m$ candidates all have true gain zero and each
  measured gain has standard deviation $\sigma$, the expected largest measured gain is at most
  $\sigma\sqrt{2\ln m}$. With $\sigma = 0.02$ (an example, not a measured value), $m = 20$ gives a
  bound of 0.049 and $m = 100$ gives 0.061. Picking the best of many candidates and reporting its
  validation gain would show a gain that is pure noise. The $\alpha/N$ split and the untouched
  held-out test are the defences.
- *Overfitting the validation split.* The proposer reads the log, so every trial leaks a little
  about the validation items, and later proposals fit them. The held-out test exists to catch this,
  and it must be scored once. A second look at it makes it a validation split.
- *The proposer changes what is measured.* An agent that can edit the evaluation, the seeds, the
  data split or the budget can "improve" the metric without improving the model. Guard: the search
  space is a whitelist of config fields, and the harness, not the agent, runs training and
  evaluation.
- *Verdicts that move with the hardware.* The README reports a token-F1 verdict that flipped sign
  between an MPS run and a CUDA run with the same seeds. A loop that runs trials on mixed devices
  would compare unlike numbers. Run all trials of one loop on one device, and log the device.

**What we will measure in minigpt.** Plan: one loop of $N$ trials on the leaderboard model of
Track 2, with an LLM agent as proposer, plus the two controls. The numbers $N$, $S$, $B$, $\alpha$
and $\delta$ are fixed before any run. Report per trial: the proposal, the paired difference with its
interval, and the decision. Report overall: how many changes each loop accepted, the held-out test
of each loop's final config against the baseline with its MDE, and the no-op control's accept rate.
The roadmap allows "no measurable difference" as the outcome. Here it would mean the agent did not
beat random search at this budget.

## 2. A second toy already in the repo: `reason-rft`

**What it is.** `reason-rft` (`src/minigpt/rft.py`, described in
[`../recipes/offline-recipes.md`](../recipes/offline-recipes.md)) samples $k$ completions per task
from the model, keeps the correct and well-formed ones, and fine-tunes on them. With `--rounds`
greater than 1, the best round by a held-out greedy evaluation seeds the next. Its flags are
`--sampler` (a fixed teacher instead of the model itself), `--select verifier|rm`, `--rounds`, `--k`
and `--keep`. This is a self-training loop: the model's own verified outputs become its next
training data.

**How it differs from the config loop.** The two loops change different things and have different
safeguards.

| | `reason-rft` | Config-search loop (plan) |
|---|---|---|
| What changes | the data, and so the weights | the training config |
| Who proposes | the model samples its own completions | an agent proposes one config change |
| Who judges | a fixed verifier (or a reward model) on each completion | a paired evaluation plus an accept rule |
| Failure to watch | the verifier is gameable; samples drift toward what it accepts | accepting noise; overfitting the validation split |
| Result so far | below | none; not yet run |

The repo's note on the Llama 3 chain (three rounds of rejection-sampled fine-tuning, each followed
by DPO) reports 0.88 / 0.88 at 3 digits on two seeds, against 0.76 / 0.74 / 0.74 for the 200-step
GRPO baseline. The note itself puts the gap at only about 1.5 standard errors, and the same chain
without DPO reached 0.82 / 0.82. These are one-run toy results, not a replication of any lab's
claim. They show that a self-training loop with a fixed verifier works at this scale on this task.
They say nothing about whether an agent can choose configs well.

## 3. Safety work next to self-improvement

The OpenAI RSI Safety posting lists the areas below. The right column says what minigpt already
has that is nearest. Nothing there is a reproduction of what a lab does.

| Area in the posting | Nearest thing in minigpt | Status |
|---|---|---|
| Monitorability, including chain-of-thought monitoring | `src/minigpt/monitor.py` and `hack-demo` (README): a monitor reads the policy's reasoning for exploits of a deliberately hackable grader. Recall 0.92, precision 0.04, because hacks were rare and most flags landed on ordinary wrong answers | exists, toy |
| Reward-hack screening | `hack-demo`: the hack rate rose from 0.077 to 0.197 from a weak SFT base and did not rise from a strong one (0.003 to 0.002) | exists, toy |
| Input and output safeguards (not on that list) | `guard`, with the write-up in [`../recipes/constitutional-classifiers.md`](../recipes/constitutional-classifiers.md) | exists, toy |
| Scalable oversight | none | not started |
| Automated auditing | none | not started |
| Training model organisms of misbehaviour | the hackable grader is the closest case, but it is not a model organism in the lab sense | not started |
| Tracking progress toward automation of technical staff | none; the loop's trial log would record what an agent can do on one task | not started |

The experiment loop adds a new risk the table should keep in view: an agent that proposes changes
and reads their results is an agent that can find ways to change what is measured. The harness
rules in section 1 (whitelist, harness-run evaluation, untouched held-out test) are the toy form of
that control.

**Read next.** The two OpenAI postings above, read as a statement of intent (10 minutes);
[Anthropic Institute, "measuring the pace of AI development"](https://www.anthropic.com/institute/measuring-pace-of-ai-development)
together with [METR's review](https://metr.org/blog/2026-11-05-rd-section-anthropic-risk-report-august-2026-review)
of Anthropic's AI R&D claims; AlphaEvolve [§3.3.2](https://arxiv.org/abs/2506.13131); and
[`../roadmap.md`](../roadmap.md), "Last" section and "Rules that stay in force".

## Self-check: can you answer these before running?

1. What is the difference between recursive self-improvement and AI-assisted research, and which one
   does the loop in this roadmap do?
2. Which of the Google statements above were read in the original document, and which only
   through reports?
3. Name the items a human fixes before trial 1, and say why the agent must not be able to change them.
4. If 20 candidates each have true gain zero and measurement noise 0.02, what is the upper bound on
   the expected best measured gain?
5. Why should $\delta$ not be below the MDE of the validation set?
6. What does the no-op proposer measure that random search does not?
7. Why is the held-out test scored once, and what happens if it is scored twice?

<details>
<summary>Answers</summary>

1. RSI is a system that improves its own ability to improve itself; AI-assisted research is agents
   doing parts of research under human direction. The loop is the second kind and changes only a
   training config.
2. The Argon safety report (§3.4.2) and the podcast were read directly. The FT interview was read
   only by headline, and the Brin quotes come through a news report. AlphaEvolve is also a first-party
   Google paper.
3. Search space, budget per trial, metric and data, accept rule, held-out test. An agent that could
   change them could raise the metric without improving the model.
4. $\sigma\sqrt{2\ln m} = 0.02 \times \sqrt{2 \ln 20} \approx 0.049$.
5. A gain below the MDE cannot be told from zero by that evaluation, so accepting at a smaller
   margin accepts noise.
6. The rule's false-accept rate: with no real change, every accept is an error. Random search only
   shows whether the agent beats an uninformed proposer.
7. A second look makes it a validation split, because the next decision could be tuned to it, so it
   no longer gives an unbiased final number.

</details>
