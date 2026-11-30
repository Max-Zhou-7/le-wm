#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.log
# v4b LeWM pilot, after training one variant (val P0001 only; nothing on test):
#   1. eval folder <name>_ep40 = weights_epoch_40.pt + config.json + v4.json (variant + the 11p action stats)
#   2. frozen encoder+projector features: train + val tables stride 1, nogt stride 3
#   3. decoder (same recipe as decoder_v4b11_dino: 11 people at stride 3, early stop on P0001 at stride 6)
#   4. val eval on P0001 (v4b windows): decoded metric + breakdowns + own feature error; warps re-encoded with LeWM
# Usage: sbatch -J lewm4post-<V> hot3d_lewm_v4_post.sbatch <V> [seed]
source ~/.bashrc
conda activate lewm
set -e
cd "$SLURM_SUBMIT_DIR"
export STABLEWM_HOME=/scratch/$USER/stable-wm HF_HOME=/scratch/$USER/hf_cache PYTHONUNBUFFERED=1
unset V4_SPLIT
V=$1; S=${2:-3072}
NAME=${NAME:-v4b11_lewm_${V}_s$S}
EP=${EP:-40}            # SMOKE=1 EP=2 NAME=v4b11_lewm_rtest: pipeline test on the resume-test weights
SM_DEC=""; SM_EV=""
if [ "${SMOKE:-0}" = 1 ]; then SM_DEC="--max-train 2000 --epochs 1"; SM_EV="--smoke 8"; fi
CK=$STABLEWM_HOME/checkpoints
EV=$CK/${NAME}_ep$EP
L=$STABLEWM_HOME/datasets
E=/scratch/$USER/hot3d/emb/$NAME
O=/scratch/$USER/hot3d/v4b
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
[ -f $CK/$NAME/weights_epoch_$EP.pt ] || { echo "no weights_epoch_$EP.pt in $CK/$NAME"; exit 1; }
mkdir -p $EV
ln -sfn $CK/$NAME/weights_epoch_$EP.pt $EV/weights_epoch_$EP.pt
cp $CK/$NAME/config.json $EV/config.json
python - <<EOF
import json
v = json.load(open("$HOME/lewm_checkpoints/v4b11/v4b11_dino_head_s3072/v4.json"))
v["variant"] = "$V"; v["model"] = "LeWM end to end (train.py data=hot3d_v4), epoch $EP"; v["seed"] = $S
json.dump(v, open("$EV/v4.json", "w"), indent=1)
EOF
if [ ! -f $E/emb_val.npy ]; then
  python hot3d_tools/encode.py $EV $L $E --splits nogt --stride 3
  python hot3d_tools/encode.py $EV $L $E --splits train,val --stride 1
fi
DEC=$CK/decoder_$NAME
[ -f $DEC/decoder.pt ] || python hot3d_tools/decoder.py train lewm_head $L --v4 --nogt --src $E --out-name $NAME $SM_DEC
mkdir -p $O/lewm
python hot3d_tools/v4b_eval.py $L /scratch/$USER/hot3d/v4_tw $O/dwf $O/geom.npz "" $O/lewm/samples_val_$NAME${SMOKE:+_smoke}.npz \
  --probe "" --encoder lewm:$EV --feat-dir $E --decoder $DEC --region-dw $O/dw --models $EV $SM_EV
# home backup as soon as this run is done (BACKUP=0 to skip): weights every 5th epoch + 40, config, v4.json, decoder, samples
if [ "${BACKUP:-1}" = 1 ] && [ "${SMOKE:-0}" != 1 ]; then
  H=~/lewm_checkpoints/v4b11_lewm/$NAME; mkdir -p $H ~/hot3d_results/v4b/lewm
  for e in 5 10 15 20 25 30 35 40; do [ -f $CK/$NAME/weights_epoch_$e.pt ] && cp $CK/$NAME/weights_epoch_$e.pt $H/; done
  cp $CK/$NAME/config.json $EV/v4.json $H/
  cp -r $DEC ~/lewm_checkpoints/v4b11_lewm/
  cp $O/lewm/samples_val_$NAME.npz ~/hot3d_results/v4b/lewm/
  du -sh $H; du -sh ~
fi
echo "LEWM POST OK $NAME"
