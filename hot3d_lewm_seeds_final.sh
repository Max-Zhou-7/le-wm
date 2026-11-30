#!/bin/bash
# LeWM head, 3 seeds (val P0001): pooled report vs repeat / TW-fill / DW-fill, then home backup of the report.
# Run on a short node: sbatch -J lewm-seeds run_short.sbatch bash hot3d_lewm_seeds_final.sh
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
O=/scratch/$USER/hot3d/v4b/lewm; H=~/hot3d_results/v4b/lewm
S=""; for s in 3072 3073 3074; do
  f=$O/samples_val_v4b11_lewm_head_s$s.npz; [ -f $f ] || f=$H/samples_val_v4b11_lewm_head_s$s.npz   # home copy after a wipe
  S="$S $s=$f"; done
DINO=/scratch/$USER/hot3d/v4b/samples_val_v2.npz; [ -f $DINO ] || DINO=~/hot3d_results/v4b/v2/samples_val_v2.npz
python hot3d_tools/lewm_pilot.py seeds $H/seeds --samples $S --dino $DINO --split val
du -sh ~
echo "LEWM SEEDS FINAL OK"
