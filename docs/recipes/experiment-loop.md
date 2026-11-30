# Experiment loop

Issue [#83](https://github.com/d41sys/minigpt/issues/83). Code: `src/minigpt/experiment.py`, run
with `python -m minigpt.experiment`. Proposer instructions: [`program.md`](../../program.md). The
[study notes](../study/04-self-improvement.md) explain the design. This page fixes the protocol
before any comparison is run. It is not a results table: no result exists yet.

An agent proposes one change to a training config, a short real training job runs, the paired
validation score is read, and a rule fixed in advance keeps or reverts the change. Two controls run
the same loop: random search and a no-op proposer. A held-out test, absent from every proposal and
trial, is scored once at the end.

## What is fixed, and how

`init` writes `spec.json` and hashes (SHA-256) everything the proposer must not touch:

| Fixed item | Enforcement |
|---|---|
| tokenizer, train corpus, validation documents, `program.md` | file hashes, checked before every trial and again by the worker on the bytes it reads |
| source code | hash of every `minigpt/*.py`; formal runs also record the git commit and refuse a dirty tree |
| budget | tokens per job (`--budget-tokens`); steps are derived, so a batch or context change that does not divide the budget is an invalid proposal |
| seeds, search space, N trials, alpha, practical margin, device | in `spec.json`; the spec's own hash is verified on load |
| config schema | 16 keys (`SCHEMA`): learning rate, weight decay, grad clip, warmup fraction, final LR ratio, optimizer, batch size, accumulation, context length, width, depth, heads, dropout, positional encoding, norm, MLP |

The loop never runs `git commit`. The baseline source commit is immutable (it is in the spec and
re-checked); the reproducibility of a trial is its config SHA-256 plus the full JSON config stored
in each ledger row. The incumbent config is one JSON file, `arms/<arm>/config.json`. It is replayed
from `trials.jsonl` (baseline, then every `keep`); a hand edit that matches no config the loop
produced aborts the run before any evaluation. A formal claim needs a clean tree, at least 4
paired seeds and at least 4 calibration pairs. `--smoke` writes a non-formal spec (dirty tree and 2
seeds allowed) that marks every record `formal: false`; it checks the machinery and supports no
inference.

Budget is a token count, not wall time: five minutes on a loaded GPU is not equal compute. Each run
records training seconds and total wall seconds separately, and `--timeout` is a hard wall-clock
limit per job (the worker runs in its own process group, which is killed on timeout or
interruption; nothing uses `pkill`). A timeout is a recorded failure with null scores.

## Commands

```bash
# 1. freeze the protocol (formal: clean git tree). Commit nothing between init and finalize.
python -m minigpt.experiment init --root runs/loop1 --program program.md \
  --config baseline.json --search-space space.json \
  --tokenizer data/tokenizer.json --train-corpus data/train.txt --validation data/valid.jsonl \
  --budget-tokens 4000000 --trials 10 --margin-bpb 0.01 --seeds 0 1 2 3 \
  --calibration-pairs 6 --timeout 900

# 2. measure A/A noise and the MDE once, before any trial
python -m minigpt.experiment calibrate --root runs/loop1

# 3. the three arms (each resumable; same budget, seeds and N)
python -m minigpt.experiment run --root runs/loop1 --arm agent \
  --proposer-url http://localhost:11434 --proposer-model <model>   # or --proposer-command "<cmd>"
python -m minigpt.experiment run --root runs/loop1 --arm random
python -m minigpt.experiment run --root runs/loop1 --arm noop
python -m minigpt.experiment report --root runs/loop1              # validation only

# 4. after agent and random are sealed (all N trials done): score the held-out test once
python -m minigpt.experiment finalize --root runs/loop1 --test data/held_out.jsonl
```

Each command is also available as `minigpt experiment <command>` with the same arguments (its own
`--tokenizer` replaces the one given before the command; `worker` stays internal to
`python -m minigpt.experiment`).

The numbers above are placeholders to be fixed and written down before step 2, not
recommendations. `baseline.json` has every `SCHEMA` key; `space.json` maps a key to its allowed
values, e.g. `{"learning_rate": [3e-4, 6e-4, 1.2e-3], "weight_decay": [0.0, 0.1]}`. Documents are
JSONL rows `{"id", "text", "cluster"}` (`cluster` optional, defaults to the id), at most 256
documents of 16 KiB each by default. Python: `init_experiment`, `calibrate`, `run_arm`, `report`,
`finalize`.

## Metric and uncertainty

The score is fixed-text bits per byte: `leaderboard.score_text` on every validation document alone
(EOS as first context), aggregated as $\sum_j \mathrm{nll}_j / (\ln 2 \sum_j b_j)$ with $b_j$ the
document bytes. Candidate and incumbent train at the same seed (same initialisation and data order)
and are compared over the same ordered seeds and documents.

Document uncertainty. The aggregate is a byte-weighted mean of document bpb, so
`stats.paired_difference` of document differences would estimate a different quantity. With
$d_j = \mathrm{bpb}^{cand}_j - \mathrm{bpb}^{inc}_j$ and $R = \sum b_j d_j / \sum b_j$ (the true
aggregate delta), `byte_weighted_difference` passes $z_j = (b_j/\bar b)(d_j - R) + R$ to
`paired_difference`. Their mean is exactly $R$ and their centred values are the ratio-estimator
residuals $b_j (d_j - R)/\bar b$, so the returned mean is the aggregate delta and the SE is the
(optionally source-clustered) linearised SE of that ratio. Documents are a sample of a population;
this SE is document sampling noise only.

Seed uncertainty. Per trial, `se_seed` is the paired SE across the $S$ seed aggregates and
`se_docs` the clustered document SE of the seed-averaged per-document deltas. The decision SE is
their quadrature sum, deliberately conservative because document noise also sits inside each seed
delta. Seed-level and document-level SEs are reported separately.

MDE from a genuine A/A. `calibrate` trains the baseline at $K$ disjoint seed pairs
($10000+2j$ vs $10000+2j+1$) and at the $S$ adoption seeds (the incumbent reference). With
$\mathrm{sd}$ the SD of the $K$ pair differences, the null SE of an $S$-seed mean delta is
$\mathrm{sd}/\sqrt{S}$ and $\mathrm{MDE} = (1.96 + 0.84)\,\mathrm{sd}/\sqrt{S}$ (5% two-sided, 80%
power, normal approximation). It also retrains the first adoption seed. Same-seed training can be
bit-identical (a measured delta of exactly 0 is possible) and then says nothing about noise: that
repeat is recorded as a determinism check, and the MDE never comes from it or from a spread of
baseline scores. The A/A pairs differ in seed, so they probably overstate the noise of the
same-seed paired design [INFERENCE]; $\mathrm{sd}$ rests on $K-1$ degrees of freedom, printed in
`calibration.json`.

Keep rule (committed in `spec.json` and `decide`). Let $\delta$ be the mean delta (cand − inc),
$\theta = \max(\mathrm{MDE}, \text{practical margin})$, $N$ the number of trials. Keep iff all of:
every seed delta is below 0; $-\delta \ge \theta$ and $-\delta > 0$; and
$\delta + t_{1-\alpha/N,\,S-1}\,\mathrm{SE}_{total} < 0$ (one-sided, Bonferroni over trials, Student
$t$ quantile with $S-1$ degrees of freedom; the 95% interval in each trial uses $t_{0.975,\,S-1}$).
With 4 seeds that is 3 df: $t_{0.975,3} = 3.18$ against the normal 1.96, and the one-sided
$t_{0.995,3} = 5.84$ against 2.58. $\mathrm{SE}_{total}$ adds a seed-level and a document-level
term, so $S-1$ df is an approximation. The practical margin is pre-committed and separate from the
measured MDE, so a zero or tiny noise estimate cannot shrink the bar to nothing. The sign and MDE
requirements and the single held-out test are further guards, and the bound is not a calibrated 5%
test. The MDE itself keeps normal quantiles (80% power would need a noncentral $t$).

## Trials, failures and ledgers

`arms/<arm>/trials.jsonl` has one record per trial with status `keep`, `discard` or `crash` and a
reason. A single appended line is the commit point: the incumbent is always the replay of this
file, so keep/revert is atomic, a crash before it re-runs the trial and a crash after it is repaired
on resume (view and ledger rows are rewritten idempotently). `arms/<arm>/ledger.jsonl` has one
`leaderboard.append_record` row per candidate seed run (status, bpb, config SHA and JSON, text hash,
boundary, train and wall seconds); `ledger.jsonl` at the root has the baseline and calibration runs.

- Invalid proposal (unknown key, value not allowed, two keys, wrong type, budget not divisible):
  recorded as `crash`/`invalid_proposal`, never trained, consumes a trial.
- Proposal equal to the current value: `discard`/`no_change`, never trained.
- Training crash, non-finite score or timeout: `crash`, `bpb: null`, remaining seeds skipped.
- Proposer failure (command exit, HTTP error, unparseable reply): `ProposerError`, the loop stops
  with nothing recorded and no fallback to random search; fix and resume.
- A changed fixed artifact, git commit, spec or `config.json` aborts before anything is evaluated.
- Runs are stored by (config, seed); a reverted or repeated config reuses its stored result, which
  is deterministic by construction. Only a fresh seed or a new config trains.

## Controls and the held-out test

- `random`: uniform over every valid one-key change from the search space, seeded by (spec, trial,
  incumbent). It restricts itself to valid changes, which slightly favours it over an agent whose
  invalid replies cost trials.
- `noop`: proposes nothing and retrains the incumbent at shadow seeds ($100000 + tS + i$) against the
  incumbent's adoption-seed runs. It is always discarded; its `would_accept` count is the observed
  false-accept rate of the rule, not a guarantee.

`finalize` takes the test path only after the agent and random arms are sealed and every checkpoint
exists. It creates `finalize.claim` exclusively (O_EXCL) before reading scores, scores baseline,
agent, random and noop final models (all adoption seeds) once, writes `final.json` atomically and
prints no scores. A second call, or a resume after a kill, finds the claim and refuses; a scoring
error that produced no numbers releases the claim. No proposer, trial, ledger or report ever holds
test text or scores. Reported comparisons: agent vs baseline, random vs baseline, agent vs random,
noop vs baseline, with the same paired estimates and Bonferroni over those comparisons. Report all
of them whatever the outcome, with per-seed numbers.

## Limits and what to report

- Toy scale, one device per loop (a mixed-device trial aborts), pure-Python tokenisation of the
  training corpus inside each job (keep the corpus small), POSIX only (process groups).
- 4 seeds and a few documents give a coarse MDE and wide uncertainty on it. A loop that keeps
  nothing is an acceptable result; so is "the agent did not beat random search".
- Adding arms or changing the rule after seeing validation results makes them post hoc.
- A smoke run (for example 1 step, 2 trials, 2 seeds with `--smoke`) only shows that the loop
  runs.
- Report: spec hash, source commit, calibration (sd, MDE, repeat delta), every trial with status
  and interval, keep counts per arm, the noop false-accept count, wall time next to the token
  budget, and the held-out comparisons.

Dependencies: torch, numpy and the standard library; the Ollama proposer reuses
`cai.OllamaChat`. No scipy: the $t$ quantile is `minigpt.stats.t_quantile` (regularised incomplete
beta, inverted by bisection).
