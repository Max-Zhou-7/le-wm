#!/bin/bash
#SBATCH -J v4dino
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:55:00
#SBATCH -o logs/%x_%j.log

# Experiment v4, DINOv2 track: train the predictor for every action variant with one seed (person split, action2).
# Usage: sbatch -J v4dino-<S> hot3d_v4_dino.sbatch <seed> [variants]
#        NOGT=1 ...: v4b, 11 people (+ no-GT recordings); checkpoints v4b11_dino_<V>_s<S>
S=${1:?seed}
VARS=${2:-"none head head_wrists head_wrists_fingers head_gaze all"}
source ~/.bashrc
conda activate lewm
set -e
cd "$SLURM_SUBMIT_DIR"
export STABLEWM_HOME=/scratch/$USER/stable-wm
export HF_HOME=/scratch/$USER/hf_cache
DS=$STABLEWM_HOME/datasets
F=/scratch/$USER/hot3d/emb/dinov2s_all
PRE=v4_dino; EXTRA=""
if [ "${NOGT:-0}" = 1 ]; then F=/scratch/$USER/hot3d/emb/dinov2s_v4; PRE=v4b11_dino; EXTRA="--nogt"; fi
O=~/hot3d_results/v4/train_hist
mkdir -p $O
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
for V in $VARS; do
  CK=$STABLEWM_HOME/checkpoints/${PRE}_${V}_s$S
  [ -f $CK/train_hist.json ] || python hot3d_tools/train_feat_v4.py $F $DS $CK --variant $V --seed $S $EXTRA
  cp $CK/train_hist.json $O/${PRE#v4_}_${V}_s$S.json
done
echo "V4 DINO JOB OK $S"
