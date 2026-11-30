#!/bin/bash
# Single v4b TEST run (user OK 2026-11-29). Everything frozen on val; nothing is changed after seeing test.
# Inputs rebuilt for the test people (P0003 + P0010, old test table) with V4_SPLIT=test:
#   features: DINOv2-small cls_grid test features (dinov2s_all/emb_test.npy, same encoder/frames as v3 test prep) linked
#             into dinov2s_v4; geometry + hand masks (thresholds = train medians, checked equal to val's);
#   TimeWarp (CPU array), DepthWarp v1 (regions) + v2 (method), then the eval with all 30 frozen predictors,
#   a warps-only pass with DepthWarp v1 (the v1 row), and the report (same format as val).
# Outputs: scratch /scratch/$USER/hot3d/v4b/test/ (+ TW images in /scratch/$USER/hot3d/v4_tw, per recording).
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
export V4_SPLIT=test
export STABLEWM_HOME=/scratch/$USER/stable-wm
L=$STABLEWM_HOME/datasets
F=/scratch/$USER/hot3d/fisheye512
O=/scratch/$USER/hot3d/v4b
T=$O/test
E=/scratch/$USER/hot3d/emb/dinov2s_v4
mkdir -p $T
ln -sfn /scratch/$USER/hot3d/emb/dinov2s_all/emb_test.npy $E/emb_test.npy
ln -sfn /scratch/$USER/hot3d/emb/dinov2s_all/rows_test.npy $E/rows_test.npy
MODELS=""
for s in 3072 3073 3074; do
  for v in none head head_wrists head_wrists_fingers head_gaze all; do MODELS="$MODELS v4_dino_${v}_s$s"; done
  for v in none head head_gaze all; do MODELS="$MODELS v4b11_dino_${v}_s$s"; done
done
sb() { sbatch --parsable "$@"; }
g=$(sb -J v4bt-geom --mem=32G --time=02:00:00 run_short.sbatch python hot3d_tools/v4b.py geom $L $F /scratch/$USER/hot3d/aria $T --ref-json $O/geom.json)
tw=$(sb -J v4bt-tw --array=0-20%21 hot3d_v4_tw.sbatch $F)
dw=$(sb -J v4bt-dw --time=00:40:00 --gres=gpu:a100:1 --mem=64G run_gpu.sbatch python hot3d_tools/v4b.py depthwarp $L $T/dw)
dwf=$(sb --dependency=afterok:$dw -J v4bt-dwf --time=00:40:00 --gres=gpu:a100:1 --mem=64G run_gpu.sbatch \
      python hot3d_tools/v4b.py depthwarp_fish $L $F $T/dwf --v1-dir $T/dw)
OPT="--probe /home/$USER/hot3d_results/v4/probe_dino.npz --decoder $STABLEWM_HOME/checkpoints/decoder_v4b11_dino --region-dw $T/dw"
ev=$(sb --dependency=afterok:$g:$tw:$dwf -J v4bt-ev --time=02:00:00 --gres=gpu:a100:1 --cpus-per-task=8 --mem=180G run_gpu.sbatch \
     python hot3d_tools/v4b_eval.py $L /scratch/$USER/hot3d/v4_tw $T/dwf $T/geom.npz $O/rotprobe.npz $T/samples_test.npz $OPT --models $MODELS)
ev1=$(sb --dependency=afterok:$ev -J v4bt-ev1 --time=01:00:00 --gres=gpu:a100:1 --cpus-per-task=8 --mem=180G run_gpu.sbatch \
      python hot3d_tools/v4b_eval.py $L /scratch/$USER/hot3d/v4_tw $T/dw $T/geom.npz $O/rotprobe.npz $T/samples_test_dwv1.npz $OPT --base $T/samples_test.npz)
rp=$(sb --dependency=afterok:$ev1 -J v4bt-rep --mem=32G run_short.sbatch python hot3d_tools/v4b_report.py $T/samples_test.npz $T/report \
     --split test --geom-json $T/geom.json --rot-json $O/rotprobe.json --dw-json $T/dwf/depthwarp_info.json \
     --v1-samples $T/samples_test_dwv1.npz --fig-dir $T/report)
echo "geom $g tw $tw dw $dw dwf $dwf eval $ev eval_v1 $ev1 report $rp"
