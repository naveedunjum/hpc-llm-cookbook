#!/bin/bash -l
#SBATCH --job-name=sglang
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:4
#SBATCH --partition=h100
#SBATCH --time=02:00:00
#SBATCH --export=NONE
# Unset SLURM export environment
unset SLURM_EXPORT_ENV

# Set system limits
ulimit -n 131072

# Export necessary environment variables
export http_proxy="http://proxy.nhr.fau.de:80"
export https_proxy="http://proxy.nhr.fau.de:80"
export TRITON_CACHE_DIR=$TMPDIR/.triton
export HOME=$TMPDIR
export home=$TMPDIR
export OUTLINES_CACHE_DIR=$TMPDIR
#export VLLM_ATTENTION_BACKEND="XFORMERS"
# Define model tag and model directory

# Apptainer configuration
SIF_PATH="/hnvme/workspace/slcl100h-vllm/apptainer_images/sglang_latest.sif"

# Get the IP address of the compute node
HOST_IP=$(hostname -I | awk '{print $1}')

# Log the IP address
echo "Determined host IP: $HOST_IP"

export no_proxy="localhost,127.0.0.1,0.0.0.0,::1"
export NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1"

# Start the vLLM server
apptainer exec --nv $SIF_PATH \
  python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-4B-Instruct-2507 \
  --tp 4 \
  --host 0.0.0.0 \
  --port 6000
