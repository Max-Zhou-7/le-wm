#!/bin/bash
# v4b LeWM pilot final step (GPU node; val P0001 only): speed/size bench, wrist probes, summary report, home backup.
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
export STABLEWM_HOME=/scratch/$USER/stable-wm
CK=$STABLEWM_HOME/checkpoints; EMB=/scratch/$USER/hot3d/emb; O=/scratch/$USER/hot3d/v4b/lewm
L=$STABLEWM_HOME/datasets
[ -f $O/bench.json ] || python hot3d_tools/lewm_pilot.py bench $CK/v4b11_lewm_head_s3072_ep40 $CK/v4b11_dino_head_s3072 $O/bench.json --cpu-threads 8
[ -f $O/probe.json ] || python hot3d_tools/lewm_pilot.py probe $L $O/probe.json --feat "LeWM head=$EMB/v4b11_lewm_head_s3072" \
  "LeWM all=$EMB/v4b11_lewm_all_s3072" "DINOv2-small (cls_grid)=$EMB/dinov2s_v4"
python hot3d_tools/lewm_pilot.py report $O/report --dino /scratch/$USER/hot3d/v4b/samples_val_v2.npz \
  --lewm "LeWM head=$O/samples_val_v4b11_lewm_head_s3072.npz" "LeWM all=$O/samples_val_v4b11_lewm_all_s3072.npz" \
  --bench $O/bench.json --probe $O/probe.json --fig-dir $O/report
# home backup (scratch wipe): weights every 5th epoch + 40, configs, decoders, samples, report (features rebuild in minutes)
H=~/lewm_checkpoints/v4b11_lewm; mkdir -p $H ~/hot3d_results/v4b/lewm
for V in head all; do
  N=v4b11_lewm_${V}_s3072; mkdir -p $H/$N
  for e in 5 10 15 20 25 30 35 40; do cp $CK/$N/weights_epoch_$e.pt $H/$N/; done
  cp $CK/$N/config.json $CK/${N}_ep40/v4.json $H/$N/
  cp -r $CK/decoder_$N $H/
done
cp $O/*.json $O/*.npz ~/hot3d_results/v4b/lewm/ 2>/dev/null || true
cp -r $O/report ~/hot3d_results/v4b/lewm/
du -sh $H ~/hot3d_results/v4b/lewm; du -sh ~
echo "LEWM PILOT FINAL OK"
