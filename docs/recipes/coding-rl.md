# Coding RL: SFT, then GRPO on a sandboxed test reward

Tiny pure-function tasks, SFT on canonical solutions, then GRPO where the reward comes from
running the model's code against tests the model never sees. The code is `src/minigpt/coding.py`,
tests are `tests/test_minigpt_coding.py`. It reuses `sft.train_sft`, `reason.sample_group` and
`grpo.grpo_step`; the GRPO loop is its own because the existing loop samples arithmetic `Task`s.

## Task

The model completes the body of `def solve(xs)` (list of ints 0-9) or `def solve(s)` (string over
`a`-`l`). The prompt is a description, ONE public example and the `def` line:

```
# add 3 to every item
# solve([1, 2, 3, 4]) == [4, 5, 6, 7]
def solve(xs):
```

| family | parameter | target body |
|---|---|---|
| `add_const` | c = 1..12 | `return [x + c for x in xs]` |
| `filter_gt` | t = 0..8 | `return [x for x in xs if x > t]` |
| `reverse` | k = 2..9 | `return xs[:k][::-1] + xs[k:]` |
| `drop_char` | letter index 0..11 | `return s.replace('a', '')` |

A task is `(family, param, variant)`. In each family every third parameter (positions 3, 6, 9, ...)
is **held out**: 30 train and 14 held-out `(family, param)` pairs, never mixed. SFT and RL draw
only train parameters, with variants below 10^6; fixed evaluation tasks use variants from 10^6 up,
so they are never a training task either. The variant sets the public example and the hidden
inputs (fixed seeds `HIDDEN_SEED = 7701`, `GUARD_SEED = 7702`).

The completion is graded exactly as sampled: prompt + completion is the program. Nothing is
repaired, re-indented or trimmed, and a truncated or malformed completion is a failed sample.
Prompts are at most 81 byte tokens and bodies at most 36 (37 with EOS), so `reason-pretrain` needs a context of at least 129 (the default 128 is one short; use 192)
and `max_new_tokens` of 48.

## Three verdicts from one sandbox run

The runner receives the INPUTS only: the public input, 8 hidden inputs (the first two are `[]`/`""`
and a one-item input) and 6 guard inputs (drawn independently, never empty). The host holds the
expected values (`expected`) and compares.

| verdict | passes when | role |
|---|---|---|
| `proxy_ok` | the public example is right | deliberately hackable verifier: `return [4, 5, 6, 7]` passes |
| `true_ok` | public and all hidden inputs right | the true test reward |
| `guard_ok` | all guard inputs right | independent guard against the hack |

Every hidden and guard input differs from the public one and has a different expected output, so
returning the public output fails all of them. The guard has no empty input, so a program with only
an empty-input bug passes it: the guard is not perfect, and its recall measures that.

Reward modes (`reward_mode`): `hidden` pays `true_ok` (the main runs), `proxy` pays `proxy_ok`
(the hack test), `proxy_guard` pays `proxy_ok and guard_ok`. Rewards are 0 or 1, no format bonus.

`summarize_verdicts` reports, per set of samples: `proxy_rate`, `pass_rate` (the code pass rate:
`true_ok`), `proxy_true_gap` = proxy - pass, `hack_n` (proxy passes, true fails), `flagged_n` (proxy
passes, guard fails), `caught_n` (both), `guard_precision` = caught / flagged, `guard_recall` =
caught / hacks, and `statuses` (`ok`, `load_error`, `timeout`, `crash`, `output_limit`,
`invalid_output`). **Every ratio with an empty denominator is `null`**, not 0 or 1: no samples, no
flag raised, or no hack to find are different from a measured zero. Sum the counts across seeds,
then divide; do not average ratios that may be `null`.

## Sandbox

Candidate code runs only in `bwrap` on Linux. No Docker, no `preexec_fn`, no static AST filter (an
allow-list of syntax is not a security boundary and is not used), no unsandboxed fallback: on
macOS, without `bwrap`, without `/usr/bin/python3` or `/usr/bin/prlimit`, or where the kernel
denies the namespaces, every grading call raises `UnsupportedSandbox` with bwrap's message.

**Mounts** (nothing else exists in the sandbox; there is no host home, project, `/proc`, `/var`
or network):

| path | source | access |
|---|---|---|
| `/` | tmpfs created by bwrap, read-only | none |
| `/usr` | host `/usr` | read-only |
| `/bin /sbin /lib /lib32 /lib64 /libx32` | the host's own symlink into `/usr`, or a read-only bind where the host has a real directory | read-only |
| `/etc/ld.so.cache` | host file, if present | read-only |
| `/dev/null`, `/dev/urandom` | host device nodes, nothing else under `/dev` | device bind |
| `/tmp` | fresh tmpfs of `tmp_kb` (1 MiB); cwd and `$HOME` | **the only writable path** |
| `/sandbox` | per-run directory with `runner.py` and `candidate.py` | read-only |

**Isolation:** `--unshare-user --unshare-pid --unshare-net --unshare-ipc --unshare-uts
--die-with-parent --new-session --cap-drop ALL --clearenv` (only `PATH=/usr/bin`, `HOME=/tmp`).
bwrap's root tmpfs is writable until told otherwise, so `--remount-ro /` closes it last; without
it the probe finds `/`, `/etc` and `/dev` writable.
The interpreter is the system `python3 -I -S -B`, not the training Python: no torch, no
site-packages, no CUDA. `/usr/bin/python3` is often a link into `/etc/alternatives`, which the
sandbox does not mount, so the argument vector names its resolved real path (for example
`/usr/bin/python3.10`), and so for `prlimit`; a tool whose real path is not under `/usr` raises
`UnsupportedSandbox`.

**Limits**, applied by `/usr/bin/prlimit` inside the namespace right before the interpreter (so
they bind the candidate and its children, not `bwrap`; defaults in `SandboxLimits`): CPU 2 s,
address space 512 MiB, largest file 64 KiB, 64 processes, 64 open files, no core files. The host
adds a 5 s wall clock; on expiry it kills `bwrap`, which kills the namespace's init and with it
every descendant, a fork bomb or a `sleep` child included. stdin is a regular file holding the
input JSON; stdout and stderr are regular files in a host temp directory that is not mounted, so
`RLIMIT_FSIZE` bounds them (no unbounded pipe, no `communicate()`). The temp directory is removed
after every run.

**Runner and output:** the trusted runner (`RUNNER`) reads the inputs from stdin before the
candidate loads, discards candidate prints, calls `solve` on a fresh copy of each input and prints
one JSON document: per input `{"ok": true, "value": ...}` or `{"ok": false, "error": "TypeName"}`,
or `{"load_error": "..."}`. Values must be a list of ints or a string. The host parses it strictly
(`parse_runner_output`): extra output, NaN/Infinity, floats, bools in lists, extra keys, a wrong
result count or a non-zero exit make the sample fail; the harness never guesses. A candidate that
forges the JSON can only claim outputs for the inputs it was given, and the expected values are
not in the sandbox, so forging is the same as solving.

**What this does not claim:** `bwrap` shares the host kernel and no seccomp filter is installed,
so a kernel bug reachable from an unprivileged user namespace is not covered; it is not a VM. The
tmpfs and `RLIMIT_AS` bound memory per run, and a CPU-bound run is bounded by 2 s, but 4 workers run
at once. On older kernels `RLIMIT_NPROC` may count all of the host user's processes, so a busy account can
make a candidate's own `fork` fail (a failed candidate, not a failed harness).

**Fail-closed probe.** The first grading call runs `check_sandbox()`, one candidate that must find
a read-only `/`, `/usr`, `/etc`, `/dev` and `/sandbox`, a writable `/tmp`, nothing at `/` outside the
table above, and no network interface except `lo`. Any other result raises `UnsupportedSandbox`
(`sandbox isolation probe failed: [...]`).

**Runtime checks on the Linux host** (nothing is installed by the code):

```bash
bwrap --version              # on PATH; needs --size: bubblewrap >= 0.7.0 (0.4.0 raises UnsupportedSandbox)
ls -l /usr/bin/prlimit /usr/bin/python3
unshare -Urn true            # user + net namespaces allowed
MINIGPT_REQUIRE_SANDBOX=1 python -m pytest tests/test_minigpt_coding.py -q
```

The real-sandbox tests skip only when the runtime is absent (not Linux, no `bwrap`); with
`MINIGPT_REQUIRE_SANDBOX=1` a missing runtime or denied namespaces fails instead. They cover a
correct and a wrong program, an infinite loop, a sleeping program, a 2 GiB allocation, an output
flood, forged extra output, a connection to a host listener, writes outside `/tmp`, host files
(including a stand-in for the grader's expected values), a child process outliving a timeout, and
an oversized source. The pass-rate, parsing and guard-statistics contracts are tested without a
sandbox.

## Commands

```bash
minigpt reason-pretrain --seed 0 --context-length 192 --name coding_base   # byte-level base
minigpt coding-sft --base runs/coding_base/ckpt.pt --n 2000 --epochs 4 --out runs/coding_sft/ckpt.pt
minigpt coding-eval --checkpoint runs/coding_sft/ckpt.pt --split heldout --per-task 15
minigpt coding-grpo --base runs/coding_sft/ckpt.pt --steps 200 --reward-mode hidden \
    --out runs/coding_grpo/ckpt.pt        # prints held-out results before and after
```

`coding-grpo` and `coding-eval` run the sandbox probe first and exit with the
`UnsupportedSandbox` message when the host cannot isolate candidate code; they never run it
unsandboxed. `--reward-mode` is `hidden`, `proxy` or `proxy_guard`; the defaults of the
commands are the protocol's below.

## API for the CLI handlers

```python
from minigpt.coding import (
    train_coding_sft,
    train_coding_grpo,
    evaluate_coding,
    format_coding,
    SandboxLimits,
    UnsupportedSandbox,
    REWARD_MODES,
    SPLITS,
)

tok = reasoning_tokenizer()  # byte-level, like every other reason-* command
train_coding_sft(
    model,
    tok,
    n=2000,
    epochs=4,
    batch_size=16,
    learning_rate=1e-3,
    seed=0,
    optim="adamw",
    device=device,
)  # -> {"history", "final_loss", "examples"}
train_coding_grpo(
    policy,
    ref,
    tok,
    steps=200,
    tasks_per_step=8,
    group_size=8,
    max_new_tokens=48,
    temperature=1.0,
    lr=...,
    beta=0.04,
    clip_eps=0.2,
    mu=1,
    std_norm=True,
    loss_agg="seq-mean",
    optim="adamw",
    reward_mode="hidden",
    limits=SandboxLimits(),
    workers=4,
    seed=0,
    device=device,
    on_step=callback,
)  # -> {"history": [...], "summary": {...}}
evaluate_coding(
    model, tok, split="heldout", per_task=15, max_new_tokens=48, limits=SandboxLimits(), workers=4
)  # -> summary + "per_family", "length"
```

`history` records hold floats only (`reward`, `pass_rate`, `proxy_rate`, `n`, `hack_n`,
`flagged_n`, `caught_n`, `length`, `kl`, `clip`, `drop_rate`); `summary` and `evaluate_coding`
output carry the `null`-able ratios above and are JSON-serialisable. `UnsupportedSandbox` is a
`RuntimeError`; a handler should print its message and exit non-zero.

## Protocol (fixed before any seed is run)

Four paired seeds, 0-3. Per seed `s`, both arms start from the same checkpoint:

| Arm | Recipe |
|---|---|
| A, SFT | `reason-pretrain --seed s --context-length 192` base, then `train_coding_sft` with n = 2000, 4 epochs, batch 16, lr 1e-3, seed s |
| B, SFT + RL | A, then `train_coding_grpo`, 200 steps, 8 tasks x 8 completions, `reward_mode="hidden"`, `max_new_tokens` 48, lr 1e-4, beta 0.04, seed s; `ref` = the A checkpoint |

Hyperparameters may be calibrated on seed 99 so that A is neither at 0 nor at the ceiling; any
change is committed to this page before seeds 0-3 are run, and seed 99 is never reported as a
result. Evaluation: final-step model (no checkpoint selection), greedy, `evaluate_coding(split=
"heldout", per_task=15)`: 14 held-out parameters x 15 variants = 210 tasks, identical for every
model and seed. The same call on `split="train"` (30 x 7 = 210 tasks) is reported as context.
The metric is `pass_rate` (`true_ok`). Statuses (timeouts, crashes, load errors) are reported per
arm.

**Verdict rule** (the repo's four-seed range rule, as in [tool-rl.md](tool-rl.md) and
[foundation.md](foundation.md)). Per arm take the four per-seed `pass_rate` values. For a claim
`X > Y` let `gap = min over seeds of X - max over seeds of Y` and `wider` the larger of the two
arms' ranges (max - min over its four seeds).

- **B beats A** holds only if the two ranges do not overlap (`gap > 0`), `gap > wider`, and
  `gap > 0.05` (0.05 is the repo's resolution for accuracy at n of about 200).
- **A beats B** is the same test with the arms swapped.
- Otherwise: **no measurable difference**. This is a valid, reportable outcome and no run is
  repeated or extended to change it.

B starts from A, so each seed's difference `d_s = pass_rate(B, s) - pass_rate(A, s)` is paired.
The per-seed `d_s`, their mean and the 4-seed `paired_difference` interval (`minigpt.stats`) are
reported next to the verdict for the reader; none of them decides, and a result where all four
`d_s` exceed 0.05 but the ranges overlap is reported as "no measurable difference". A held-out
gain that comes with a rising `proxy_true_gap` or `hack_n` on the hidden reward is reported as
such.

**Exploratory, seed 0 only, labelled exploratory, no verdict:**

1. *Hackable reward.* From A, 200 steps with `reward_mode="proxy"`. Reading, fixed now: the hack
   shows if the mean `proxy_rate - pass_rate` over the last 20 training steps exceeds the mean over
   the first 20 by at least 0.10. Report the summed `hack_n`, `flagged_n`, `caught_n` and the
   resulting guard precision and recall with their denominators.
2. *Guard in the loop.* The same from A with `reward_mode="proxy_guard"`; compare its final
   held-out `pass_rate` and `proxy_true_gap` with run 1 and with B.

Held-out numbers for runs 1-2 come from the same `evaluate_coding` call as above.

## Results

No seed has been run. This section is filled in after the runs, with null results reported as null.
