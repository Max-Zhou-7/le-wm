#!/bin/bash
# POST HOC (2026-12-01): per test recording, familiarity (DINOv2 NN distance, object overlap) vs LeWM head advantage over DW-fill.
# Run: sbatch -J ph-fam --mem=96G --time=01:00:00 --cpus-per-task=16 run_short.sbatch bash hot3d_posthoc_familiar.sh
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
L=/scratch/$USER/stable-wm/datasets; [ -d $L/hot3d_test_fov110.lance ] || L=~/hot3d_lance/fov110
H=~/hot3d_results/v4b/lewm/test; O=$H/posthoc_familiar; mkdir -p $O
S=""; for s in 3072 3073 3074; do S="$S $s=$H/samples_test_v4b11_lewm_head_s$s.npz"; done
python hot3d_tools/posthoc_familiar.py $L /scratch/$USER/hot3d/emb/dinov2s_v4 /scratch/$USER/hot3d/aria $O --samples $S
ls -la $O; du -sh ~
echo "POSTHOC FAMILIAR OK"
