#!/bin/bash
# After both decoder trainings: figures + demo with the decoded panel (CPU), copies to home.
# Usage (on a short node via run_short.sbatch): bash hot3d_decoder_post.sh
set -e
L=$STABLEWM_HOME/datasets
FE=~/hot3d_fisheye/fisheye512
python hot3d_tools/decoder.py figs $L $FE figs/decoded
python hot3d_tools/demo.py $L $FE figs/demo_decoded --seconds 15 --gif-seconds 5
for n in lewm_head dino; do
  mkdir -p ~/lewm_checkpoints/decoder_$n
  cp $STABLEWM_HOME/checkpoints/decoder_$n/{decoder.pt,history.json,decoder_${n}_train.png} ~/lewm_checkpoints/decoder_$n/
done
mkdir -p ~/hot3d_results/decoded ~/hot3d_results/demo_decoded
cp figs/decoded/* ~/hot3d_results/decoded/
cp figs/decoder_*_train.png ~/hot3d_results/decoded/
cp figs/demo_decoded/* ~/hot3d_results/demo_decoded/
echo "DECODER POST OK"
