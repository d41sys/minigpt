# One GRPO run on verl (Qwen3-1.7B, GSM8K)

Issue #81. Postings name verl, slime and Megatron. This page records the install of a named RL
framework and ten attempts at one short GRPO run. **Status: the framework functional check
passes on attempt 10** (FSDP1 actor, three optimizer steps, verdict items 1–6 met under the
amended GPU rule). Attempts 1–9 failed before an optimizer step; their causes are listed below.
This is a functional check, not a capability claim: three optimizer steps, one seed, and the
held-out score did not change.

Everything ran on the Korea server (RTX 4090 x4, driver 535.171.04 = CUDA 12.2, shared with other
users), never on a laptop. Status of each section is marked: **measured** (a run happened and the
number is from its log) or **planned** (written before the run).

## Choices

| Item | Value | Licence |
|---|---|---|
| Framework | [verl](https://github.com/verl-project/verl) tag `v0.7.1`, commit `bec9ef74768dd201881cd4e54cd0385e87caae27` (PyPI `verl==0.7.1`, wheel sha256 `0f7fb1dd…`) | Apache-2.0 (code) |
| Rollout engine | vLLM 0.12.0 (PyPI wheel sha256 `596673ed…`) | Apache-2.0 (code) |
| Model | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, bf16 safetensors 4.06 GB | Apache-2.0 (weights, model card) |
| Data | GSM8K (`openai/gsm8k`, config `main`), 7,473 train / 1,319 test rows, converted by verl's `examples/data_preprocess/gsm8k.py` | MIT (dataset card) |
| Reward | verl's own `verl/utils/reward_score/gsm8k.py`: 1.0 when the text after the last `####` equals the ground truth, else 0 (strict format) | Apache-2.0 |

The GSM8K licence was read from the Hugging Face dataset API (`license: mit`, dataset revision
`740312add88f781978c0658806c59bc2815b9866`).

### Why verl 0.7.1 and not the current release

The newest verl (0.9.1, 2026-09-20) pins `torch==2.11.0` and cu130 wheels for its FSDP extra. The
server driver is 535 (CUDA 12.2), which cannot run CUDA 13 runtimes, and the disk has under 20 GB
free. verl 0.7.1 accepts `vllm<=0.12.0`, and vLLM 0.12.0 pins `torch==2.9.0`, which the existing
conda env `marl` already has (`2.9.0+cu128`). So the new venv inherits torch and the NVIDIA wheels
read-only from `marl` (`python -m venv --system-site-packages`) and installs only the rest. No
torch or CUDA package is installed twice. `marl` itself is not modified.

### Install footprint (measured)

`pip install --dry-run` resolved 148 new packages, 1.13 GB of wheels. After install the venv is
3.2 GB; the model cache is 3.9 GB. Free disk went from 23 GB to 16 GB (other users write too).
`pip` ran with `--no-cache-dir` and `TMPDIR` on the home volume.

```
python -m venv --system-site-packages ~/mg/framework-env      # python 3.10.19 from conda env marl
~/mg/framework-env/bin/pip install --no-cache-dir "vllm==0.12.0" "verl==0.7.1"
git clone --depth 1 --branch v0.7.1 https://github.com/verl-project/verl ~/mg/framework-src/verl-src
```

Resolved versions (`pip list`): torch 2.9.0+cu128 (inherited), vllm 0.12.0, verl 0.7.1, ray 2.60.1,
transformers 4.57.6, peft 0.21.3, tensordict 0.10.0, numpy 1.26.4, nvidia-nccl-cu12 2.27.5
(inherited), flashinfer-python 0.5.3, xgrammar 0.1.27.

Two things the install docs do not say:

- The `verl==0.7.1` wheel contains `verl/experimental/one_step_off_policy/config/` but not its
  `.py` files (the directory has no `__init__.py`, so setuptools skips it).
  `import verl.experimental.one_step_off_policy.main_ppo` fails. The run therefore uses the tagged
  source checkout on `PYTHONPATH`, which is the same verl 0.7.1 code.
- The Hydra search path `file://verl/trainer/config` is relative to the working directory, so the
  command must be started from the verl checkout root.

## Layout: why the first choice was not hybrid, and what the second choice still does (measured)

verl's usual GRPO example is hybrid: FSDP actor and vLLM share each GPU and take turns. In 0.7.1
the vLLM engine is a separate process even then (`vllm_async_server.py` sets
`distributed_executor_backend="mp"`; weights go FSDP to vLLM through ZMQ and CUDA IPC). That is two
CUDA processes per physical GPU, which the server rules for this repo do not allow. The attempt
therefore used `verl.experimental.one_step_off_policy` with `actor_rollout_ref.hybrid_engine=False`:
trainer on one GPU, standalone vLLM on the other, weights over NCCL
(`checkpoint_engine.backend: nccl`).

That layout does **not** reach one process per GPU either. `nvidia-smi --query-compute-apps`
during the run (attempt 5, validation and first rollout finished) listed:

| Physical GPU | Our processes | Memory |
|---|---|---|
| trainer GPU | `ray::WorkerDict` (FSDP actor, LoRA) | 6,986 MiB (4,350 MiB in an earlier sample) |
| rollout GPU | `VLLM::Worker` | 7,696 MiB |
| rollout GPU | `ray::CheckpointEngineWorker` | 2,666 MiB |

The second process on the rollout GPU is verl's NCCL weight receiver. The `CheckpointEngineManager`
docstring in `verl/checkpoint_engine/base.py` says so: "In rollout, checkpoint engine and rollout
worker are in separate process, update weights via cuda ipc." So the disaggregated modes of verl 0.7.1 with vLLM (one-step-off
and fully async both create `CheckpointEngineManager`) cannot be run as strictly one CUDA process
per GPU, and hybrid mode has the two-process vLLM layout described above. The run was stopped on the repo owner's
instruction after this was observed.

Other users' jobs held about 11.6 GiB (GPU 0) and 12.0 GiB (GPU 1) during all attempts, so the
rollout engine had to be squeezed to 28% of GPU memory.

Differences from standard hybrid GRPO that matter for reading numbers from this layout:

- **One-step staleness.** Rollout for batch k+1 is generated while batch k trains, so the batch
  used at step k+1 was sampled from the policy of step k-1 ("one step off", per the verl README).
- **`bypass_mode: True`.** The trainer config sets `algorithm.rollout_correction.bypass_mode` and
  `calculate_log_probs: True`: the old log-probs come from vLLM, not from an actor forward pass,
  so `training/rollout_probs_diff_*` measure vLLM against FSDP numerics, which is not zero even
  without staleness.
- **No shared memory between rollout and trainer.** The actor GPU holds no vLLM weights or KV
  cache and the rollout GPU holds no optimizer.

## Run config (written before the attempts; `run_smoke.sh` has the final values)

LoRA rank 32, alpha 64, all linear layers, no separate reference model (verl uses the actor with
the adapter disabled as reference when LoRA is on). Full fine-tuning of 1.7B with fp32 master
weights does not fit one 24 GB GPU (6.9 GB params + 6.9 GB grads + 13.8 GB Adam).
Qwen3 thinking is switched off (`enable_thinking=False` through `data.apply_chat_template_kwargs`)
so that 512 response tokens are enough for a GSM8K answer.

| Setting | Value |
|---|---|
| Prompts per step / completions per prompt | 32 / 8 (256 samples per step) |
| Max prompt / response length | 512 / 512 tokens |
| Optimizer steps | 3 (`total_training_steps=3`), one per step (`ppo_mini_batch_size=32`) |
| LR, KL | 5e-5, `low_var_kl` loss coefficient 0.001, no entropy term |
| Rollout | vLLM, temperature 1.0, TP 1, `max_model_len 1024`, `enforce_eager`, `max_num_seqs 64`, `max_num_batched_tokens 2048`, `gpu_memory_utilization 0.28` (planned 0.6, lowered after the OOMs below) |
| Weight sync | NCCL, bucket 700 MB (the tied embedding is 622 MB and must fit one bucket) |
| Held-out check | first 256 prompts of the GSM8K test split (`data.val_max_samples=256`), greedy, before step 1 and after step 3 |
| Attention | `sdpa` (flash-attn is not installed), `use_remove_padding=False` |
| Checkpoints | none (`save_freq=-1`); no optimizer or model state is written |
| GPUs | `CUDA_VISIBLE_DEVICES=1,0`, `trainer.n_gpus_per_node=1`, `rollout.n_gpus_per_node=1` |

Command: `runs/logs/framework/run_smoke.sh` (it must be started from the verl checkout root).
Environment: `VLLM_USE_FLASHINFER_SAMPLER=0`, `VLLM_ATTENTION_BACKEND=FLASH_ATTN` (no nvcc JIT; the
server's `nvcc` is CUDA 10.1), all caches (`HF_HOME`, `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`,
`RAY_TMPDIR`) under `~/mg/framework-*`, `HF_HUB_OFFLINE=1`. Not part of the default verl install: a
`flash_attn/bert_padding.py` shim on `PYTHONPATH` (the unmodified helper from flash-attention
v2.8.3, BSD-3-Clause; no kernels) because verl's no-padding conversion imports it even when the
attention implementation is `sdpa`.

## Verdict rule (written before the run)

The run **passes** as a framework functional check only if all hold, read from the logs:

1. Three training steps finish in verl's own trainer (`training/global_step` reaches 3) and the
   run exits 0.
2. Rollout is real: `response_length/mean` > 0 and the reward comes from verl's `gsm8k` scorer
   (`critic/score/mean` finite, not constant by construction).
3. `actor/pg_loss` and `actor/grad_norm` are finite on every step and `actor/grad_norm` > 0.
4. `actor/kl_loss` is finite, and positive on at least one step after the first. The reference is
   the actor with the adapter disabled, so a positive KL means the adapter weights moved. (The
   LoRA `B` matrices start at zero, so KL is exactly 0 before the first update.)
5. The held-out score is computed before step 1 and after step 3 on the same 256 prompts, and
   both numbers are reported. A change smaller than about 6 points is inside the binomial noise
   of 256 greedy samples (standard error about 3 points at 0.7) and is reported as "no measurable
   difference". Three steps and one seed support no claim about learning.
6. During training `nvidia-smi --query-compute-apps` shows exactly one process of ours on each
   of GPUs 0 and 1 and none on GPUs 2 and 3. **Amended 2026-11-30, before attempt 7, on the repo
   owner's approval:** for one bounded run (wall-clock limit 30 minutes), the rollout GPU may hold
   our two processes (`VLLM::Worker` and `ray::CheckpointEngineWorker`) and the trainer GPU exactly
   one; both GPUs must have no `dtgssm` job at launch, and no other GPU may hold a process of this
   run.

Any other outcome is a **fail**, reported with the exact error and the setting that was changed
before a retry (retries are listed, not hidden).

### Attempt 8 changes (written 2026-12-01, before the run; owner-approved, one bounded run)

Only these differ from attempt 7 (launcher `attempt8.sh`, scorer `boxed_gsm8k.py`, both in
`runs/logs/framework/`):

- `actor_rollout_ref.actor.fsdp_config.model_dtype=fp32` (verl's training default) instead of
  `bf16`, to fix the attempt-7 crash.
- Reward: `boxed_gsm8k.compute_score`, 1.0 when the last `\boxed{…}` (commas, `$` and spaces
  removed) equals the ground truth string, else 0. It replaces verl's strict `####` scorer in
  verdict items 2 and 5. Measured on the attempt-7 validation dump before this run: 183 of 256.
- GPU choice: trainer GPU at least 16 GB free, rollout GPU at least 12 GB free, neither with a
  `dtgssm` or minigpt job; the choice is re-checked 5 s later, and the run is aborted if such a
  job is on either GPU 60 s after launch. Wall-clock cap 30 minutes, then TERM and KILL of the
  run's session.
- Item 5 noise bound is unchanged (about 6 points at 256 prompts); with a starting score near
  0.7, a change smaller than that is "no measurable difference".

### Attempt 9 change (written 2026-12-01, before the run; owner-approved, one bounded run)

Everything as in attempt 8, plus
`actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=1300` so the fp32
tied embedding (1,245 MB) fits one sync bucket. Launcher `attempt9.sh`; verdict rule, scorer,
GPU checks and the 30-minute cap are unchanged.

### Attempt 10 change (written 2026-12-01, before the run; owner-approved, one bounded run)

Everything as in attempt 9, plus `actor_rollout_ref.actor.strategy=fsdp` and
`actor_rollout_ref.actor.fsdp_config.strategy=fsdp` (FSDP1, whose wrap policy shards LoRA
modules separately; the reference model follows the actor strategy). Launcher `attempt10.sh`;
verdict rule, scorer, GPU checks and the 30-minute cap are unchanged.

## Attempts (measured)

Logs: `runs/logs/framework/`. Attempts 1–6 ran `verl.experimental.one_step_off_policy.main_ppo`
on GPUs 0 and 1 with the settings above except where noted; attempt 7 is described below.

| # | Change from the previous attempt | What happened |
|---|---|---|
| 1 | first config: vLLM 0.4 of GPU, 2 GB sync bucket | `OutOfMemoryError` at the first NCCL weight sync on the rollout GPU: 1.09 GiB free (another user's job holds 11.3 GiB there) |
| 2 | vLLM 0.3, bucket override `actor_rollout_ref.rollout.update_weights_bucket_megabytes` | Hydra "key not in struct": the key is `actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes` |
| 3 | correct bucket key (1024 MB) | vLLM: "No available memory for the cache blocks" at 0.3 of the GPU with the default `max_num_seqs 1024` / `max_num_batched_tokens 8192` |
| 4 | vLLM 0.36, `max_num_seqs 64`, `max_num_batched_tokens 2048`, bucket 700 MB | vLLM started; `OutOfMemoryError` allocating the 700 MiB sender buffer (531 MiB free) |
| 5 | vLLM 0.28 | vLLM start, NCCL weight sync, validation before training (256 prompts) and the first rollout batch worked. Crash in `_compute_ref_log_prob`: `ModuleNotFoundError: flash_attn` |
| 6 | `flash_attn.bert_padding` shim, `trainer.validation_data_dir` and `rollout_data_dir` | Started; stopped by hand about one minute after launch (see below). No metric line was written |

Stop record for attempt 6 (on the repo owner's instruction): 81 processes of the launch session
(session id 4017991: launcher 4017991, `main_ppo` 4017995, Ray `gcs_server` 4018132, `raylet`
4018868, `OneStepTaskRunner` 4022590, `WorkerDict` 4023694, the idle Ray workers and dashboard
helpers; full list in `run6_killed_pids.txt`) plus the waiting shell 4018399 received SIGTERM and
all exited; none needed SIGKILL. A check afterwards found no remaining process of ours and GPU
memory back to the other users' jobs only (12,415 MiB and 12,005 MiB on GPUs 0 and 1). No `ray
stop`, no `pkill`.

Attempt 7 (2026-12-01, the one bounded run approved under amended rule 6; launcher
`attempt7.sh`, logs in `attempt7/`). Same config as attempt 6. The launcher waited for two GPUs
with no `dtgssm` or minigpt job and at least 12 GB free, picked GPUs 1 and 2 and started at
21:25:49 KST; the run exited with code 1 at 21:29:51.

- Validation before training and the first rollout completed; the first actor update crashed in
  the FSDP2 backward pass: `RuntimeError: attempting to assign a gradient with dtype
  'c10::BFloat16' to a tensor with dtype 'float'` (`_fsdp_collectives.py`, `foreach_reduce`).
  No optimizer step ran. [INFERENCE] `actor.fsdp_config.model_dtype=bf16` with LoRA leaves
  bf16 reduced gradients for fp32 sharded parameters; this was not tested.
- Process layout (8 samples, 30 s apart): trainer GPU 1 held one process of ours (`WorkerDict`,
  up to 10,906 MiB); rollout GPU 2 held two (566 MiB and up to 7,168 MiB). No other GPU held a
  process of this run, and none remained afterwards (`gpu_after.txt`).
- **Rule 6 was not met.** A `dtgssm` job (pid 472228, 11.6 GB) started on GPU 1 at 21:25:46,
  3 seconds before launch and after the launcher's last check, so the trainer GPU was shared.
- The validation generations were dumped this time (`val_gen`, not copied to the repo). The
  strict scorer gave 1 of 256 again. Post hoc: 151 of 256 outputs contain no `####`; the model
  answers in `\boxed{…}`. Taking the last `\boxed{…}` with commas removed, 183 of 256 (0.715)
  match the ground truth exactly. This lenient count was not part of the protocol.

Attempt 8 (2026-12-01, changes listed above; logs in `attempt8/`). The launcher picked GPU 2
(trainer) and GPU 3 (rollout) and started at 22:47:43 KST; the run exited with code 1 at
22:49:50, before validation, so the new scorer never ran.

- Crash at the first weight sync, in `nccl_checkpoint_engine.py` `send_weights`:
  `AssertionError: Weight model.embed_tokens.weight(torch.Size([151936, 2048]), torch.float32)
  is too large to fit in the bucket`. With fp32 actor weights the tied embedding is 1,245 MB
  (151,936 × 2,048 × 4 bytes), above the 700 MB bucket that was sized for bf16 (622 MB). No
  optimizer step ran.
- Process layout (4 samples, 30 s apart): trainer GPU 2 held one process of ours (up to 9,182
  MiB); rollout GPU 3 held two (2,658 MiB and 7,346 MiB). No `dtgssm` or minigpt job was on
  GPU 2 or 3 at any sample, so amended rule 6 held for this attempt; the 60 s check did not
  abort. No process of this run remained afterwards (`gpu_after.txt`).

Attempt 9 (2026-12-01, the attempt-8 setup plus a 1,300 MB sync bucket; logs in `attempt9/`).
GPU 2 trainer, GPU 3 rollout, started 23:01:41 KST, exited with code 1 at 23:06:15.

- The weight sync worked and validation ran with the `\boxed{…}` scorer: 0.676 (173 of 256)
  before training.
- The first actor update crashed with the **same** error as attempt 7 (bf16 gradient assigned
  to an fp32 tensor in FSDP2 `foreach_reduce`), although the actor weights were now fp32. The
  attempt-7 [INFERENCE] that `model_dtype=bf16` caused it is therefore wrong. No optimizer step
  ran.
- [INFERENCE] The error matches two known FSDP2 problems, neither confirmed for this run:
  verl's FSDP2 path does not shard LoRA modules separately as its FSDP1 wrap policy does
  ([verl #3470](https://github.com/verl-project/verl/issues/3470)), and FSDP2 fixes its
  reduce dtype at the first forward, so a first forward with no trainable parameters later
  reduces gradients in bf16 ([pytorch #186998](https://github.com/pytorch/pytorch/issues/186998)).
- Process layout (9 samples): trainer GPU 2 held one process of ours (up to 18,266 MiB, with
  19.4 GB free at launch); rollout GPU 3 held two (up to 4,466 MiB and 7,346 MiB). No `dtgssm`
  or minigpt job on GPU 2 or 3; amended rule 6 held. Nothing remained afterwards.

Attempt 10 (2026-12-01, the attempt-9 setup with an FSDP1 actor; logs in `attempt10/`). GPU 2
trainer, GPU 3 rollout, started 23:11:11 KST, exited with code 0 at 23:22:28.

| Step | `critic/score/mean` | `response_length/mean` | `actor/pg_loss` | `actor/grad_norm` | `actor/kl_loss` | Step time, s |
|---|---|---|---|---|---|---|
| 1 | 0.711 | 263.9 | 0.0029 | 0.0716 | 0.0052 | 185.5 |
| 2 | 0.883 | 243.4 | −0.0101 | 0.0774 | 0.0033 | 129.3 |
| 3 | 0.797 | 241.7 | −0.0148 | 0.0676 | 0.0068 | 138.4 |

Held-out (256 GSM8K test prompts, greedy, `\boxed{…}` scorer): 0.684 (175 of 256) before step 1
and 0.684 after step 3. Process layout (22 samples, 30 s apart): trainer GPU 2 held one process
of ours (up to 19,370 MiB) next to another user's 4,813 MiB `llama serve`; rollout GPU 3 held
two (up to 4,466 MiB and 7,252 MiB). The `dtgssm` jobs stayed on GPUs 0 and 1. Nothing of this
run remained afterwards.

## Results

**Framework functional check: pass (attempt 10).** Against the verdict rule:

1. `training/global_step` reached 3 and the run exited 0.
2. Rollouts were real (`response_length/mean` 242–264 tokens) and scored by the committed
   `\boxed{…}` scorer; the training reward varied (0.711, 0.883, 0.797).
3. `actor/pg_loss` and `actor/grad_norm` were finite on every step; `grad_norm` was 0.068–0.077.
4. `actor/kl_loss` was finite and positive after the first step (0.0033, 0.0068). It was
   already 0.0052 at step 1, when the LoRA `B` matrices are still zero: each step is one
   optimizer update, because the trainer's mini-batch (`ppo_mini_batch_size` 32 × `rollout.n` 8
   = 256 samples, `ppo_epochs` 1; `verl/trainer/ppo/ray_trainer.py` `_update_actor`) is the
   whole step's batch, so step 1's KL is computed before any update. Positive KL here is
   therefore not clean evidence that the adapter moved. [INFERENCE] The actor (fp32 weights,
   bf16 compute) and the reference pass differ numerically; this was not checked.
5. Held-out 0.684 before and 0.684 after: **no measurable difference**, as expected from three
   steps (noise bound about 6 points).
6. Met under the amendment: one process of ours on the trainer GPU, two on the rollout GPU, no
   `dtgssm` job on either.

Items 1–6 failed or were not reached in attempts 1–9 (no optimizer step; item 6 failed in
attempts 1–7).

Held-out score before training, strict `####` scorer: 0.0039 (1 of 256 prompts, greedy) in
attempts 5 and 7. The attempt-7 generations show why: the model answers in `\boxed{…}` or in
forms like `#### **Answer: 12 gallons**`, which the strict scorer does not accept (see attempt 7
above). A GRPO run with this reward would start from almost no reward signal; the prompt or the
scorer must change first.

With the `\boxed{…}` scorer (attempt 9, measured before training as verdict item 5 requires):
0.676, 173 of 256. The same scorer on the attempt-7 dump gave 183 of 256. [INFERENCE] Greedy
vLLM outputs differ between runs (batching and numerics), so the two numbers are not
identical; attempt 9 is the protocol number.

## Can slime do trainer on GPU 0 and one SGLang worker on GPU 1 with no separate receiver?

Read from source only (slime commit `e3b669fd1919b12e9c30749cbb11becfd6a271ce`, 2026-11-27,
Apache-2.0); nothing was installed or run.

- **Topology: yes, in principle.** slime sends weights with `init_weights_update_group` and
  `update_weights_from_distributed` HTTP calls to the SGLang engine
  (`slime/backends/sglang_utils/sglang_engine.py`, `.../update_weight_from_distributed.py`).
  SGLang handles these in its scheduler / model-runner process (`scheduler.py` routes them to
  `weight_updater`), the process that already owns the model, so the rollout GPU would hold one
  CUDA process. [INFERENCE] I read the call chain in slime and the dispatch in SGLang's
  `scheduler.py`, but did not trace the broadcast into the model parameters in SGLang.
- **Install: no, not on this server.**
  - slime's only trainer backend is Megatron (`--train-backend` accepts `megatron`).
  - The current Dockerfile builds on SGLang v0.5.21 images with CUDA 13 and relies on CUDA 13
    forward-compatibility libraries that the docs say work "on supported data-center GPUs". The RTX
    4090 is not one, and the driver here is 535.
  - PyPI `sglang` 0.5.23 pins `torch==2.14.1` and `flashinfer_python[cu13]`.
  - The image also compiles Transformer Engine bindings, apex and `torch_memory_saver` from source;
    the server's `nvcc` is CUDA 10.1 and the free disk is about 16 GB, with a 10 GB floor, plus a
    Megatron-format copy of the weights.
  - The docs name an older CUDA 12 commit (`2f4280e3`) built with Docker; the `docker` binary is
    installed but this account is denied access to the daemon socket (`permission denied`), and
    free disk is far below an image build.
- **OpenRLHF** (`83b31eca…`, Apache-2.0; release 0.12.0 pins `vllm==0.34.0`, `deepspeed==0.20.1`,
  `transformers==5.22.2`) has the same version problem, and its reference model is a separate Ray
  actor, so it would need a third GPU or `--train.colocate_actor_ref` (two processes on one GPU).
  Not tested.

## Where this leaves the issue

verl is installed and one short GRPO run on Qwen3-1.7B finished under verl's own trainer:
vLLM rollouts, a GSM8K reward, NCCL weight sync, three LoRA optimizer steps with finite losses
and gradients. That is what issue #81 asked for. It needed two CUDA processes on the rollout
GPU (owner-approved), FSDP1 instead of FSDP2 for the LoRA actor, fp32 actor weights with a
1,300 MB sync bucket (bf16 weights were not retried under FSDP1), and a scorer that accepts
`\boxed{…}`. It says nothing about whether GRPO
improves GSM8K here: the held-out score did not move in three steps. A run that does needs
many more steps, more than one seed and its own committed protocol.

Disk: `~/mg/framework-env` 3.2 GB, model cache 3.9 GB, verl checkout 12 MB, data 8 MB.
