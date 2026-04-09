#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:3
#SBATCH --job-name=llama_3d_inference
#SBATCH --output=llama_3d_inference_%j.out
#SBATCH --error=llama_3d_inference_%j.err
#SBATCH --signal=SIGUSR1@300  # Send SIGUSR1 5 minutes before time limit

# ============================================================
# SLURM job script for Llama 3.2 Vision caption generation.
#
# Before running:
#   1. Update CONDA_ENV_PATH to point to your conda environment.
#   2. Adjust GPU count/type and --time to match your cluster.
#   3. (Optional) Create a .env with TELEGRAM_BOT_TOKEN and
#      TELEGRAM_CHAT_ID for Telegram progress notifications.
# ============================================================

CONDA_ENV_PATH="/path/to/your/conda/env"   # <-- EDIT THIS

# ---------- optional Telegram notifications ----------
if [ -f .env ]; then
    source .env
fi

send_telegram() {
    if [ -n "$TELEGRAM_BOT_TOKEN" ] && [ -n "$TELEGRAM_CHAT_ID" ]; then
        local message="$1"
        curl -s -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
            -d chat_id="${TELEGRAM_CHAT_ID}" \
            -d text="${message}" \
            -d parse_mode="Markdown" > /dev/null 2>&1
    fi
}

# ---------- signal handler for graceful shutdown ----------
cleanup() {
    echo "SLURM time limit approaching — saving progress."
    send_telegram "Job \`${SLURM_JOB_ID}\` approaching time limit. Saving progress."
    if [ -n "$inference_pid" ]; then
        kill -TERM $inference_pid
    fi
}
trap cleanup SIGUSR1

# ---------- environment setup ----------
START_TIME=$(date)
send_telegram "Llama caption job \`${SLURM_JOB_ID}\` started on \`${SLURM_NODELIST}\` at \`${START_TIME}\`."

module purge
module load gcc/13.3.0
module load python/3.12.8
module load cuda/12.6.3

export CUDA_HOME=/usr/local/cuda-12.6.3
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

nvidia-smi
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "GPUs available: $(nvidia-smi -L | wc -l)"

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV_PATH"

echo "Python: $(which python)"
echo "PyTorch CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"

if [ -f .env ]; then
    set -a; source .env; set +a
fi

# ---------- background progress monitor ----------
{
    sleep 60
    model_count=0
    while kill -0 $inference_pid 2>/dev/null; do
        if [ -f "llama_3d_inference_${SLURM_JOB_ID}.out" ]; then
            current_count=$(grep -c "Done" "llama_3d_inference_${SLURM_JOB_ID}.out" 2>/dev/null || echo 0)
            error_count=$(grep -c "Error" "llama_3d_inference_${SLURM_JOB_ID}.out" 2>/dev/null || echo 0)
            if [ "$current_count" != "$model_count" ]; then
                gpu_usage=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
                send_telegram "Progress: ${current_count} processed, ${error_count} errors, GPU ${gpu_usage}%"
                model_count=$current_count
            fi
        fi
        sleep 300
    done
} &

# ---------- run inference ----------
echo "Starting Llama 3.2 caption generation ..."
python generate_llama_captions.py &
inference_pid=$!

wait $inference_pid
exit_status=$?

END_TIME=$(date)

if [ $exit_status -eq 0 ]; then
    send_telegram "Job \`${SLURM_JOB_ID}\` completed successfully at \`${END_TIME}\`."
else
    send_telegram "Job \`${SLURM_JOB_ID}\` failed (exit ${exit_status}) at \`${END_TIME}\`."
fi

exit $exit_status
