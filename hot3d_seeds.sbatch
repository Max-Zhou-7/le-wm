#!/bin/bash
#SBATCH -J seeds
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:55:00
#SBATCH -o logs/%x_%j.log

# POST HOC seed check (not the frozen protocol). Trains the 3 DINOv2 predictors (none / head / head_hands) with the
# FROZEN sweep-winner config and another seed, then scores them on the frozen test windows (posthoc3.py score).
# Usage: sbatch -J seed-<S> hot3d_seeds.sbatch <S> [also score seed 3072 = frozen: 1]
S=${1:?seed}
source ~/.bashrc
conda activate lewm
set -e
cd "$SLURM_SUBMIT_DIR"
export STABLEWM_HOME=/scratch/$USER/stable-wm
DS=$STABLEWM_HOME/datasets
F=/scratch/$USER/hot3d/emb/dinov2s_all
O=~/hot3d_results/v3_posthoc3/seeds
mkdir -p $O
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
for V in none head head_hands; do
  CK=$STABLEWM_HOME/checkpoints/dino_seed${S}_$V
  [ -f $CK/train_hist.json ] || python hot3d_tools/train_feat.py $F $DS $CK --version cls_grid --variant $V \
      --epochs 12 --patience 3 --hidden 384 --depth 6 --mlp-dim 2048 --dropout 0.3 --wd 1e-3 --lr 3e-4 --batch 256 \
      --seed $S
  cp $CK/train_hist.json $O/train_hist_seed${S}_$V.json
done
python hot3d_tools/posthoc3.py score $S $DS $O
[ "${2:-0}" = 1 ] && python hot3d_tools/posthoc3.py score 3072 $DS $O
echo "SEEDS JOB OK $S"
