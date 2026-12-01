#!/bin/bash
# POST HOC visualization of the LeWM head test run (2026-12-01; no metric changes). GPU, ~10 min.
# Run: sbatch -J vis-lt --time=01:00:00 --gres=gpu:a100:1 --mem=64G run_gpu.sbatch bash hot3d_vis_lewm_test.sh
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
export V4_SPLIT=test STABLEWM_HOME=/scratch/$USER/stable-wm HF_HOME=/scratch/$USER/hf_cache
L=$STABLEWM_HOME/datasets; [ -d $L/hot3d_test_fov110.lance ] || L=~/hot3d_lance/fov110
H=~/hot3d_results/v4b/lewm/test; O=figs/v4b/lewm/vis_test
S=""; for s in 3072 3073 3074; do S="$S $s=$H/samples_test_v4b11_lewm_head_s$s.npz"; done
python hot3d_tools/vis_lewm_test.py $L /scratch/$USER/hot3d/v4_tw /scratch/$USER/hot3d/v4b/test/dwf $O \
  --seed-samples $S --dino-samples /scratch/$USER/hot3d/v4b/test/samples_test.npz --seed 3072
mkdir -p $H/vis_test && cp $O/* $H/vis_test/ && du -sh $H/vis_test ~
echo "VIS LEWM TEST OK"
