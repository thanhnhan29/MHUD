export CUDA_VISIBLE_DEVICES=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_DISABLE_FLASHINFER=1
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

export MHUD_REFLECTION=false
if [[ "${VLLM_BATCH_INVARIANT:-0}" == "1" ]]; then
  export VLLM_BATCH_INVARIANT=1
else
  unset VLLM_BATCH_INVARIANT || true
fi

if [[ "${VLLM_ENABLE_LORA:-0}" == "1" ]]; then
  export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
  VLLM_LORA_FLAGS=(
    --enable-lora
    --max-loras "${VLLM_MAX_LORAS:-8}"
    --max-cpu-loras "${VLLM_MAX_CPU_LORAS:-16}"
    --max-lora-rank "${VLLM_MAX_LORA_RANK:-64}"
  )
else
  unset VLLM_ALLOW_RUNTIME_LORA_UPDATING || true
  VLLM_LORA_FLAGS=()
fi

vllm serve ../Qwen3.5-4B \
  --attention-backend FLASH_ATTN \
  --host 0.0.0.0 \
  --port 22002 \
  --allowed-local-media-path / \
  --mm-processor-kwargs '{"max_pixels": 230400, "fps": 1.0}' \
  --limit-mm-per-prompt '{"image": 8192, "video": 8192}' \
  --max-model-len 25000 \
  --max-num-seqs 5 \
  --gpu-memory-utilization 0.7 \
  --max-num-batched-tokens 12288
