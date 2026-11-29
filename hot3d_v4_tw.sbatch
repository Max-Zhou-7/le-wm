#!/bin/bash
#SBATCH -J v4tw
#SBATCH -p short
#SBATCH --constraint=ib
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%A_%a.log
# v4 TimeWarp images + pixel errors, one val recording per array task (0-based index into the sorted recordings).
# Usage: sbatch --array=0-15 hot3d_v4_tw.sbatch <fisheye_dir>
source ~/.bashrc
conda activate lewm
set -e
cd "$SLURM_SUBMIT_DIR"
export STABLEWM_HOME=/scratch/$USER/stable-wm
python hot3d_tools/v4_eval.py tw $STABLEWM_HOME/datasets ${1:-/scratch/$USER/hot3d/fisheye512} /scratch/$USER/hot3d/v4_tw \
  --index $SLURM_ARRAY_TASK_ID
