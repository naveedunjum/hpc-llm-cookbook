#!/bin/bash
#SBATCH --job-name=vllm_inference
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=h100
#SBATCH --time=4:00:00
#SBATCH --export=NONE
#SBATCH --gres=gpu:4

# Path to .sif apptainer. Use your own container or the prebuilt container below
CONTAINER_PATH=/hnvme/workspace/slcl100h-vllm/apptainer_images/vllm.sif
# In case data is on project space define this such that apptainer binds the project space

# Prevent models from saving it /home/<user>/.cache
DOWNLOAD_DIR=/hnvme/workspace/slcl100h-vllm/

export HF_HOME=$DOWNLOAD_DIR
mkdir -p $DOWNLOAD_DIR
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80

MODEL_CHECKPOINT=mistralai/Mistral-Small-3.2-24B-Instruct-2506
PORT=6000
VLLM_BASE_URL=http://localhost:$PORT/v1
TEMPERATURE=0.7
MAX_TOKENS=256
MAX_CONCURRENT=64
OUTPUT_JSON=predictions.json

VLLM_INFERENCE_SCRIPT=/hnvme/workspace/slcl100h-vllm/apptainer_images/main.py

# Get the IP address of the compute node
HOST_IP=$(hostname -I | awk '{print $1}')

# Log the IP address
echo "Determined host IP: $HOST_IP"
export no_proxy="localhost,127.0.0.1,0.0.0.0,::1"
export NO_PROXY="localhost,127.0.0.1,0.0.0.0,::1"

apptainer exec --nv \
  "${CONTAINER_PATH}" \
  vllm serve $MODEL_CHECKPOINT \
  --tensor-parallel-size $SLURM_GPUS_ON_NODE \
  --download-dir $DOWNLOAD_DIR \
  --uvicorn-log-level warning \
  --host 0.0.0.0 \
  --port $PORT
