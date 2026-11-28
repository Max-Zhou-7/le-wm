#!/bin/bash
#SBATCH -J lopo
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:55:00
#SBATCH -o logs/%x_%j.log

# POST HOC person-generalization check (not the frozen protocol; no test data).
# Retrains the DINOv2 head+hands predictor with the frozen sweep-winner config WITHOUT one training participant
# (train clips, val-table early stopping and feature stats all exclude that person), then evaluates it on that
# person's train+val recordings (posthoc.py lopo). Usage: sbatch -J lopo-<P> hot3d_lopo.sbatch <P>
P=${1:?participant, e.g. P0011}
source ~/.bashrc
conda activate lewm
set -e
cd "$SLURM_SUBMIT_DIR"
export STABLEWM_HOME=/scratch/$USER/stable-wm
DS=$STABLEWM_HOME/datasets
F=/scratch/$USER/hot3d/emb/dinov2s_all
CK=$STABLEWM_HOME/checkpoints/dino_lopo_${P}_head_hands
O=~/hot3d_results/v3_posthoc/lopo
mkdir -p $O
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
[ -f $CK/train_hist.json ] || python hot3d_tools/train_feat.py $F $DS $CK --version cls_grid --variant head_hands \
    --epochs 12 --patience 3 --hidden 384 --depth 6 --mlp-dim 2048 --dropout 0.3 --wd 1e-3 --lr 3e-4 --batch 256 \
    --exclude-person $P
cp $CK/train_hist.json $O/train_hist_$P.json
python hot3d_tools/posthoc.py lopo $P feat:dino_lopo_${P}_head_hands feat:dino_best_head_hands $F $DS $O
echo "LOPO JOB OK $P"
