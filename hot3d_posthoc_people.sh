#!/bin/bash
# POST HOC (2026-12-01, after the LeWM head test run; no training; test choices unchanged):
#   1) LeWM head test tables split by person (P0003, P0010); 2) motion of P0001 vs P0003 vs P0010.
# Run: sbatch -J ph-people --mem=64G --time=01:00:00 run_short.sbatch bash hot3d_posthoc_people.sh
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
export STABLEWM_HOME=/scratch/$USER/stable-wm
L=$STABLEWM_HOME/datasets; [ -d $L/hot3d_test_fov110.lance ] || L=~/hot3d_lance/fov110
H=~/hot3d_results/v4b/lewm/test; O=$H/posthoc_people; mkdir -p $O
T=/scratch/$USER/hot3d/v4b/test; [ -f $T/samples_test.npz ] || T=~/hot3d_results/v4b/test
S=""; for s in 3072 3073 3074; do S="$S $s=$H/samples_test_v4b11_lewm_head_s$s.npz"; done
for P in P0003 P0010; do [ -f $O/lewm_seeds_test_$P.md ] && continue
  V4_SPLIT=test python hot3d_tools/lewm_pilot.py seeds $O --samples $S --dino $T/samples_test.npz --split test --person $P
done
VG=/scratch/$USER/hot3d/v4b/geom.npz; [ -f $VG ] || VG=~/hot3d_results/v4b/geom.npz
TG=/scratch/$USER/hot3d/v4b/test/geom.npz; [ -f $TG ] || TG=~/hot3d_results/v4b/test/geom.npz
GJ=/scratch/$USER/hot3d/v4b/geom.json; [ -f $GJ ] || GJ=~/hot3d_results/v4b/geom.json
V4_SPLIT=test python hot3d_tools/posthoc_motion.py $L $VG $TG $GJ $O
ls -la $O; du -sh ~
echo "POSTHOC PEOPLE OK"
