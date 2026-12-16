#!/bin/bash
#SBATCH -J qwen_step
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o qwen_step_%j.log
# Run from the repo folder:  sbatch -A YOUR_ALLOCATION lastyear/run_qwen.sbatch [MODEL] [extra qwen_step.py options]
# Needs once:  python3 -m venv .venv-llm && .venv-llm/bin/pip install vllm
# Starts a vLLM server (in .venv-llm) on this job's GPU, then runs qwen_step.py (in .venv) against it.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL=${1:-Qwen/Qwen2.5-7B-Instruct}
shift || true
export HF_HOME=${HF_HOME:-$PWD/.hf}
.venv-llm/bin/vllm serve "$MODEL" --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.9 \
    > "qwen_server_${SLURM_JOB_ID}.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
    if curl -sf localhost:8000/v1/models > /dev/null; then break; fi
    if ! kill -0 $SERVER 2>/dev/null; then echo "vLLM server stopped, see qwen_server_${SLURM_JOB_ID}.log"; exit 1; fi
    sleep 10
done
echo "server up: $MODEL"
.venv/bin/python lastyear/qwen_step.py --graph graph_UT_state --out graph_UT_state/lastyear \
    --backend openai --model "$MODEL" "$@"
