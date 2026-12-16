#!/bin/bash
#SBATCH -J qwen_step
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:2
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o qwen_step_%j.log
# Run from the repo folder:
#   sbatch -A YOUR_ALLOCATION lastyear/run_qwen.sbatch [MODEL] [extra qwen_step.py options]
# Default MODEL: Qwen/Qwen3.8-27B on two A100s (40 or 80 GB); the model is split over all GPUs of the job.
# Qwen/Qwen4-35B-A3B-FP8 needs one H100 / H200 (add --gres=gpu:h100:1 after sbatch) and vLLM nightly.
# Needs once (in its own environment):
#   pip install --user uv
#   uv venv .venv-llm
#   uv pip install --python .venv-llm/bin/python -U vllm --torch-backend=auto
# Starts a vLLM server (in .venv-llm) on this job's GPU, then runs qwen_step.py (in .venv) against it.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL=${1:-Qwen/Qwen3.8-27B}
shift || true
export HF_HOME=${HF_HOME:-$PWD/.hf}
LOG="qwen_server_${SLURM_JOB_ID}.log"
NGPU=$(nvidia-smi -L | wc -l)
case "$MODEL" in
  *Qwen4*)   # flags from the vLLM recipe for Qwen4-35B-A3B on one H100 / H200, text only
    export VLLM_USE_RUST_FRONTEND=1
    .venv-llm/bin/vllm serve "$MODEL" --port 8000 --trust-remote-code --enable-prefix-caching \
        --tensor-parallel-size 1 --max-model-len 32768 --disable-flashinfer-autotune \
        --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
        --language-model-only > "$LOG" 2>&1 &
    ;;
  *Qwen3*)  # Qwen3.x (e.g. Qwen3.8-27B): vLLM recipe flags, text only, split over the job's GPUs
    export VLLM_USE_RUST_FRONTEND=1
    .venv-llm/bin/vllm serve "$MODEL" --port 8000 --tensor-parallel-size "$NGPU" --reasoning-parser qwen3 \
        --language-model-only --max-model-len 8192 --gpu-memory-utilization 0.9 --enable-prefix-caching \
        > "$LOG" 2>&1 &
    ;;
  *)
    .venv-llm/bin/vllm serve "$MODEL" --port 8000 --tensor-parallel-size "$NGPU" --trust-remote-code \
        --max-model-len 8192 --gpu-memory-utilization 0.9 --enable-prefix-caching > "$LOG" 2>&1 &
    ;;
esac
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 240); do
    if curl -sf localhost:8000/v1/models > /dev/null; then break; fi
    if ! kill -0 $SERVER 2>/dev/null; then echo "vLLM server stopped, see $LOG"; exit 1; fi
    sleep 10
done
curl -sf localhost:8000/v1/models > /dev/null || { echo "vLLM server not up after 40 min, see $LOG"; exit 1; }
echo "server up: $MODEL"
.venv/bin/python lastyear/qwen_step.py --graph graph_UT_state --out graph_UT_state/lastyear \
    --backend openai --model "$MODEL" "$@"
