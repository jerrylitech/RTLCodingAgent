#!/usr/bin/env bash
# Student SFT on ms-swift. Default is 4-bit QLoRA on Qwen/Qwen3.5-9B (thinking-capable).
#   bash rtlcodingagent/train/swift_sft.sh                       # QLoRA (default)
#   SFT_MODE=full MODEL=... bash rtlcodingagent/train/swift_sft.sh  # ZeRO-3 full-param alternative
set -euo pipefail
MODE="${SFT_MODE:-qlora}"
MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
COMMON=(
  --model "$MODEL"
  --dataset "${SFT_TRAIN_FILE:-artifacts/sft/train_set.jsonl}"
  --val_dataset "${SFT_VAL_FILE:-artifacts/sft/val.jsonl}"
  --torch_dtype bfloat16
  --num_train_epochs "${SFT_EPOCHS:-2}" --per_device_train_batch_size "${PER_DEVICE_BS:-1}"
  --max_length "${SFT_MAX_LENGTH:-16384}" --gradient_checkpointing true --save_steps 200
)
if [ "$MODE" = "full" ]; then
  exec torchrun     --nnodes="${NNODES:-1}" --nproc_per_node="${NPROC_PER_NODE:-8}"     --node_rank="${NODE_RANK:-0}" --master_addr="${MASTER_ADDR:-127.0.0.1}"     --master_port="${MASTER_PORT:-29500}"     -m swift.cli.sft "${COMMON[@]}"     --train_type full --learning_rate "${SFT_LR:-1.0e-5}"     --gradient_accumulation_steps 8 --deepspeed rtlcodingagent/train/configs/zero3.json     --output_dir "${SFT_OUT_DIR:-artifacts/ckpt/sft-pro}"
fi
exec torchrun   --nnodes="${NNODES:-1}" --nproc_per_node="${NPROC_PER_NODE:-1}"   --node_rank="${NODE_RANK:-0}" --master_addr="${MASTER_ADDR:-127.0.0.1}"   --master_port="${MASTER_PORT:-29500}"   -m swift.cli.sft "${COMMON[@]}"   --train_type lora --quant_method bnb --quant_bits 4   --lora_rank "${LORA_RANK:-32}" --lora_alpha "${LORA_ALPHA:-64}"   --target_modules all-linear --learning_rate "${SFT_LR:-1.0e-4}"   --gradient_accumulation_steps "${GRAD_ACCUM:-16}"   --output_dir "${SFT_OUT_DIR:-artifacts/ckpt/sft-qlora}"
