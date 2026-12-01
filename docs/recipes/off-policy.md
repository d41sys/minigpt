# Off-policy GRPO: stale rollouts and importance-ratio masks

`train_grpo` samples a batch, then updates the same policy on it, so the data is fresh. Real RL
systems are not that tidy: rollouts come from a policy that is some updates behind the one being
trained (asynchronous generation), or from a sampler whose distribution differs from the trained
one (a temperature, a different inference engine). This page covers the library side of both in
`src/minigpt/grpo.py`: a lagged sampler (`lag`), a ratio band that drops out-of-band tokens
(`is_mask`), the tempered sampling denominator, and the logs that show what the ratio did.
Defaults reproduce plain GRPO.

## What the ratio is, and when it is 1

The PPO ratio of a token is `r = pi_theta(token) / pi_behavior(token)`. The denominator has to
be the log-probability that the model which actually sampled the token gave it, kept from
before the update. The current policy cannot stand in for it once the sampler differs, so
`train_grpo` records `sampler_logps(...)` from the sampling model right after the rollout and
hands them to `grpo_step(behavior_logps=...)`.

| Setting | Denominator | Ratio on the first optimizer step |
|---|---|---|
| `lag=0`, `temperature=1`, no mask | the policy before the step (the pre-existing code path) | exactly 1 |
| `lag=0`, `temperature=1`, `is_mask` | the same | exactly 1; with `mu > 1` later inner steps leave the band |
| `lag=k > 0` | the policy `k` updates ago | not 1, whatever `mu` is |
| `temperature != 1` | the tempered sampling distribution `softmax(logits / T)` | not 1, even at `lag=0` |

So the old rule "with `mu 1` no clip ever fires" holds on-policy only. With `lag > 0` clipping,
and the GSPO and CISPO variants with it, matters even at `mu=1`, because the data is stale
before the first step is taken. With `temperature != 1` the numerator stays the untempered
policy (the same log-probabilities the KL uses) and the denominator is the distribution the
token was drawn from, so the ratio corrects for the sampler. The old code used the current
untempered probability there, which made the ratio 1 and ignored the mismatch.

`sampler_logps` divides the logits by `max(temperature, 1e-5)`, the same clamp as
`GPTModel.generate`. Greedy decoding (`temperature <= 0`) has no sampling distribution and
`train_grpo` rejects it. `sample_group` exposes no other transformation (top-k, top-p), so there is
nothing else to reject; adding one would need its renormalised log-probability here too.

## Lag

`train_grpo(lag=k)` samples every rollout from the policy as it was `k` updates earlier.

- An update is one `grpo_step` that ran, that is `mu` optimizer steps. A step in which every group
  was dropped as all-equal runs no optimizer step and is not an update: the snapshot is taken
  after updates only, and the policy's age is counted in updates, not in loop iterations.
  After a skipped step the age does not grow.
- Early steps have fewer than `k` updates behind them and use the oldest state available, the
  start policy. The history field `lag` is the realised age, `min(k, updates so far)`, in updates.
  At `--mu 4` one update is four optimizer steps, so `lag 2` is eight optimizer steps old when
  the update starts, plus whatever the inner steps add.
- Memory (`LaggedSampler`): the last `k + 1` states live in CPU memory, a full ring overwrites its
  oldest buffers in place instead of allocating, and there is one reusable copy of the model on
  the policy's device, loaded only when the oldest version changed (it does not change while the
  ring is still filling). No second optimizer, no per-rollout copy of the model. `lag=0` copies
  nothing and samples from the policy itself.

## Ratio band

`is_mask=(low, high)` (`0 <= low < high`) removes the policy and KL terms of every token whose
current ratio is outside `[low, high]`, re-evaluated at each inner step. This is the masking
half of IcePop (Ling Team, [arXiv 2510.18855](https://arxiv.org/abs/2510.18855) section 2.3.2,
eq. 1 to 3: the gradient of a token is kept when `pi_train / pi_infer` lies in `[alpha, beta]`
and discarded otherwise). Two differences: IcePop's ratio compares the training and inference
engines on the same weights, here it compares the current weights with the sampler's; and
IcePop also multiplies a kept token by its ratio, which is not done here (the clip already
bounds it).

Declared denominator: dropped tokens stay in every loss denominator (per-sequence length,
batch token count, group length, `max_len`), as the `1/|y_i|` stays outside the mask in IcePop's
objective. The loss is the unmasked one with those terms zeroed, not a mean over the surviving
tokens. The logged `kl` is a measurement over all completion tokens and the clip fractions
below also count the dropped ones.

## Logged per step

`kl`, `clip`, `clip_low`, `clip_high`, `masked`, `entropy` (all 0 on a skipped step, like `kl`
and `clip` always were) and `lag` (also on skipped steps).

- `clip`: share of completion tokens whose ratio is outside `[1 - clip_eps, 1 + clip_eps_high]`,
  for every `--policy-loss` (`ppo`, `gspo` and `cispo`; for GSPO the sequence ratio, counted once
  per token; for CISPO with `--clip-eps 1` only the upper bound counts). `clip_low` and
  `clip_high` are its two sides: they tell clip-higher where the clipped mass is. A token counts
  even where PPO's `min` keeps its gradient (the worsening side).
- `masked`: share of completion tokens dropped by `is_mask`. All three are averaged over the
  `mu` inner steps.
- `entropy`: mean entropy in nats of the untempered current policy at the completion positions
  (at most `ln(vocab)`), also averaged over the inner steps. Clip-higher's claim is that it
  keeps this from collapsing, so it is the quantity to read next to `clip_high`.

## Protocol

Task, base model and training budget as in [rl-losses.md](rl-losses.md); every cell below uses
`--mu 4` so that the matched baseline is the existing GRPO `mu 4` row. Seeds: the same four in
every cell, so cells are compared pairwise per seed. The mask band is a single `(low, high)`
fixed in the committed protocol before any seed is run, not tuned per cell.

| Cell | Flags beyond the `mu 4` baseline |
|---|---|
| lag 0 / 2 / 8, mask off | `--lag 0`, `--lag 2`, `--lag 8` |
| lag 0 / 2 / 8, mask on | the same with `--is-mask-low L --is-mask-high H` |
| clip-higher (separate, lag 0, mask off) | `--clip-eps-high 0.28`, against the `mu 4` baseline; read `entropy`, `clip_high` |

Per cell, mean over seeds of the final greedy accuracy per digit count, and the logged `clip`,
`masked`, `entropy`, `kl` and `lag` over the run.

### Run protocol (committed before any seed of the measurement)

Setup: the base `runs/reason_sft_n10000e3` (greedy 0.68 / 0.62 / 0.30 on 1 / 2 / 3 digits), 8 tasks
x 8 completions per step, 200 steps, lr 5e-5, temperature 1.0, `--mu 4`, `--eval-n 50`, one GPU,
seeds 0 to 3 in every cell. A calibration on seed 99 only (lag 0, and lag 8 with a mask, never
reported as results) gave the cost, 4.5 minutes per run on a shared card, and the logged shares of
tokens at seed 99: clip 0.7% at lag 0 against 4 to 5% at lag 8 (realised lag 8.0), and a mask
`(0.5, 2.0)` drops 1.7 to 2.4% of tokens at lag 8.

Cells (6, so 24 runs, about 1.8 GPU-hours):

| Cell | Flags beyond `--mu 4` |
|---|---|
| `lag0` | `--lag 0` (the baseline; the old `mu 4` rows of the rl-losses page are not reused, the code has changed since) |
| `lag2`, `lag8` | `--lag 2`, `--lag 8` |
| `lag2m`, `lag8m` | the same with `--is-mask-low 0.5 --is-mask-high 2.0` |
| `clipH` | `--lag 0 --clip-eps-high 0.28` |

The mask band `(0.5, 2.0)` is fixed here: it is IcePop's lower bound with a smaller upper bound
and drops only a few per cent of tokens at lag 8. The lag-0 mask cell the table above lists is
left out to stay under the 2 GPU-hour limit: at lag 0 the ratio only leaves the band through the
inner steps, and the seed-99 clip share there is 0.7% (with a band that is wider than the clip's,
fewer tokens still); it was not run, so nothing is claimed for it. Lags 1 and 4 are not run; the
grid is the issue's 0, 2 and 8.

Metric: final greedy accuracy per digit count after RL (`off_policy_collect.py` reads it from the
run's stdout), 3 digits primary, 1 and 2 digits reported (near the ceiling). Entropy: the mean of
the logged `entropy` over steps 100 to 199 (the policy after most of the training), per seed.

Verdict rule, fixed now (the repo's range rule): X is better than Y only if the per-seed ranges do
not overlap and the gap between them exceeds the wider of the two ranges and, for accuracy, 0.07
(the n = 50 noise used by the rl-losses page); otherwise no measurable difference. For entropy
there is no minimum gap. Pairs, all computed with `range_rule.py`:

1. `lag2` vs `lag0`, 2. `lag8` vs `lag0` (accuracy; "Y better" means that the stale rollouts hurt);
3. `lag2m` vs `lag2`, 4. `lag8m` vs `lag8` (accuracy: does the mask help once rollouts are stale);
5. `clipH` vs `lag0` (accuracy) and 6. the same pair on entropy (does clip-higher keep entropy up).

Pairs 1 to 5 are evaluated in the 3-digit column as the decision, and also reported at 1 and 2
digits with the same rule; across 3 columns some "better" would appear by chance, so a verdict in
a single column with none in the others is called weak. Also reported, descriptively and from the
same runs: the logged clip share, masked share, kl, realised lag and the mean reward over the last
100 steps, per cell. This is a single task, a single base model and a single band.

## Results

Run on the Korea server, GPU 1 (RTX 4090, shared with another user's job), 2026-12-02, from the
protocol commit `148696e0c704b85568825f0bff5a187537b2519e` (the setup, the six cells, the band
`(0.5, 2.0)` and the verdict rule above were not changed afterwards). 24 runs (6 cells x seeds 0 to
3), all completed, none crashed, about 4.3 minutes each: 1.7 GPU-hours. One task, one base model, one
band, 50 evaluation tasks per digit count. Per-run rows are in
[`results/off-policy.jsonl`](results/off-policy.jsonl) (written by `off_policy_collect.py`).

Final greedy accuracy after RL, seeds 0 to 3, `range_rule.py --min-gap 0.07`. Digit count 3 is the
decision column; the base model (before RL) scores 0.68 / 0.62 / 0.30 at 1 / 2 / 3 digits.

| Cell | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Range | Mean |
|---|---|---|---|---|---|---|
| `lag0`, 3 digits | 0.68 | 0.60 | 0.50 | 0.50 | 0.50-0.68 | 0.570 |
| `lag2` | 0.42 | 0.38 | 0.50 | 0.38 | 0.38-0.50 | 0.420 |
| `lag8` | 0.32 | 0.36 | 0.24 | 0.16 | 0.16-0.36 | 0.270 |
| `lag2m` | 0.20 | 0.24 | 0.26 | 0.32 | 0.20-0.32 | 0.255 |
| `lag8m` | 0.10 | 0.28 | 0.28 | 0.20 | 0.10-0.28 | 0.215 |
| `clipH` | 0.56 | 0.50 | 0.60 | 0.56 | 0.50-0.60 | 0.555 |

| Pre-registered pair (X vs Y) | 3 digits: gap, wider range, verdict | 2 digits | 1 digit | Mean X - Y (3 digits) |
|---|---|---|---|---|
| 1. `lag2` vs `lag0` | ranges overlap, 0.18: none | none | none | -0.150 |
| 2. `lag8` vs `lag0` | 0.14, 0.20: none (gap too small) | none | none | -0.300 |
| 3. `lag2m` vs `lag2` | 0.06, 0.12: none | none | none | -0.165 |
| 4. `lag8m` vs `lag8` | ranges overlap, 0.20: none | none | none | -0.055 |
| 5. `clipH` vs `lag0` | ranges overlap, 0.18: none | none | none | -0.015 |
| 6. `clipH` vs `lag0`, entropy | ranges overlap, 0.0038: none | | | +0.0001 |

"None" is "no measurable difference". Every verdict is none, so nothing is established. The
direction is not noise-free: at lag 8 every seed is below its lag-0 seed in the 3-digit column
(-0.36, -0.24, -0.26, -0.34) and the ranges do not overlap (0.16 to 0.36 against 0.50 to 0.68); the
rule still says no, because the gap 0.14 is smaller than the wider range 0.20, which the lag-0 spread
(0.50 to 0.68, from seed 0 at 0.68) drives. At 1 and 2 digits (ceiling and near ceiling) the
accuracy means are 0.98 / 0.875 (lag 0), 0.935 / 0.72 (lag 2), 0.81 / 0.595 (lag 8), 0.855 / 0.615
(lag 2 mask), 0.775 / 0.43 (lag 8 mask) and 0.975 / 0.86 (clip-higher).

Descriptive, from the same runs (means over seeds; clip, masked, kl and lag over all 200 steps,
reward and entropy over steps 100 to 199):

| Cell | Reward | Clip share | Masked share | KL | Realised lag | Entropy (nats) |
|---|---|---|---|---|---|---|
| `lag0` | 0.611 | 0.0071 | 0 | 0.030 | 0 | 0.0424 |
| `lag2` | 0.540 | 0.0217 | 0 | 0.032 | 1.99 | 0.0487 |
| `lag8` | 0.406 | 0.0402 | 0 | 0.108 | 7.82 | 0.0620 |
| `lag2m` | 0.500 | 0.0254 | 0.0086 | 0.159 | 1.99 | 0.0497 |
| `lag8m` | 0.410 | 0.0458 | 0.0238 | 3,964.6 | 7.82 | 0.0584 |
| `clipH` | 0.612 | 0.0064 | 0 | 0.030 | 0 | 0.0426 |

- Staleness lowers the logged reward and raises the entropy: the mean reward falls from 0.611
  (lag 0) to 0.406 (lag 8) and the mean entropy rises from 0.042 to 0.062 (the entropy seed ranges,
  0.0417 to 0.0433 against 0.0591 to 0.0634, do not overlap; this pair was not pre-registered, so
  it is descriptive).
- Clip-higher at lag 0 changed nothing measurable: the clip share is 0.64% against 0.71%, entropy
  0.0426 against 0.0424, accuracy 0.555 against 0.570. [INFERENCE] At lag 0 the ratio rarely leaves
  `[0.8, 1.2]` (0.7% of tokens), so widening the upper bound to 1.28 has almost nothing to act on;
  this run does not test clip-higher where the clip share is high.
- The mask did not help at lag 2 or 8: the means are lower than the same lag without it in the
  3-digit column (0.255 against 0.420, 0.215 against 0.270), and the realised masked share is 0.9% and
  2.4% of tokens. It also coincides with a runaway logged KL: at lag 8 with the mask the per-seed mean
  KL is 35.6, 6,838, 2.9 and 8,982 (maximum single-step KL 6,135, 1.3 million, 165 and 1.8 million)
  against 0.05 to 0.23 without it, and the lag-2 mask cells have 0.07 to 0.36. [INFERENCE] A masked
  token loses its KL term together with its policy term (section "Ratio band"), so the tokens whose
  ratio has left the band are exactly the ones the reference no longer holds back; this run did not
  test that explanation (no cell masks only the policy term). The mask band was not tuned.
- Realised lag is 1.99 and 7.82, not 2 and 8, because the first steps use the oldest state
  available (as defined above).

Limits. One task and base model, four seeds, n = 50 per digit count (the accuracy resolution is
about 0.07), 200 steps at `--mu 4`; no cell of lag 0 with a mask, no lags 1 or 4, one mask band, one
clip-higher value. The two pairs closest to the rule at lag 8 are weak evidence of harm from stale
rollouts, not a finding.

## Not checked

- `sampler_logps` is a teacher-forced forward pass of the sampling model, not the log-probability
  `generate` saw with its KV cache; they are the same function of the same weights, but their
  floating-point values can differ in the last digits (and more under low precision). The ratio
  at `lag=0`, `temperature != 1` therefore carries that noise.
- Tests exercise tiny models and handwritten tables, not a training run's accuracy.
