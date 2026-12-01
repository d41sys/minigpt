#!/usr/bin/env bash
# verl 0.7.1 one_step_off_policy GRPO smoke: GPU0 = FSDP LoRA actor, GPU1 = standalone vLLM rollout.
# usage: run_smoke.sh [extra hydra overrides...]   (set DRY=1 to only print the composed config)
set -euo pipefail
cd $HOME/mg/framework-src/verl-src  # hydra searchpath file://verl/trainer/config is cwd-relative
R=${MG_RUN:-$HOME/mg/framework-run}
mkdir -p $R/logs $HOME/mg/framework-cache $HOME/mg/framework-tmp/r
export CUDA_VISIBLE_DEVICES=${MG_GPUS:-1,0}
export PYTHONPATH=$HOME/mg/framework-src/verl-src:$HOME/mg/framework-shim  # shim: upstream flash_attn/bert_padding.py only (no kernels)
export PATH=$HOME/mg/framework-env/bin:$PATH
export HF_HOME=$HOME/mg/framework-hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=$HOME/mg/framework-tmp RAY_TMPDIR=$HOME/mg/framework-tmp/r
export XDG_CACHE_HOME=$HOME/mg/framework-cache VLLM_CACHE_ROOT=$HOME/mg/framework-cache/vllm
export TRITON_CACHE_DIR=$HOME/mg/framework-cache/triton TORCHINDUCTOR_CACHE_DIR=$HOME/mg/framework-cache/inductor
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export RAY_DISABLE_DASHBOARD=1 RAY_USAGE_STATS_ENABLED=0 WANDB_MODE=disabled WANDB_DISABLED=true
export VERL_FILE_LOGGER_PATH=$R/logs/metrics.jsonl
MODEL=$HOME/mg/framework-hf/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
D=$HOME/mg/framework-data/gsm8k
CFG=""; [ "${DRY:-0}" = 1 ] && CFG="--cfg job"
exec python -m verl.experimental.one_step_off_policy.main_ppo $CFG \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
  data.train_files=$D/train.parquet data.val_files=$D/test.parquet \
  data.train_batch_size=32 data.val_max_samples=256 data.max_prompt_length=512 data.max_response_length=512 \
  data.filter_overlong_prompts=True data.truncation=error data.seed=1 \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.hybrid_engine=False \
  actor_rollout_ref.model.path=$MODEL \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.lora_rank=32 actor_rollout_ref.model.lora_alpha=64 \
  actor_rollout_ref.model.target_modules=all-linear \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.optim.lr=5e-5 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.28 actor_rollout_ref.rollout.max_num_seqs=64 actor_rollout_ref.rollout.max_num_batched_tokens=2048 actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.max_model_len=1024 actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.enforce_eager=True actor_rollout_ref.rollout.agent.num_workers=2 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=700 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  trainer.critic_warmup=0 trainer.val_before_train=True trainer.test_freq=3 trainer.save_freq=-1 \
  trainer.total_epochs=1 trainer.total_training_steps=3 \
  trainer.logger='["console","file"]' trainer.project_name=mg_framework trainer.experiment_name=q3_1p7b_grpo_lora_1step_off \
  trainer.validation_data_dir=$R/logs/val_gen trainer.rollout_data_dir=$R/logs/rollout_gen \
  trainer.nnodes=1 trainer.n_gpus_per_node=1 rollout.nnodes=1 rollout.n_gpus_per_node=1 "$@"
