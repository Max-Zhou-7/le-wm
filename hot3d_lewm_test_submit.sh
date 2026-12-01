#!/bin/bash
# Single TEST run of the frozen LeWM head track (user OK 2026-12-01): 3 seeds at epoch 40, their own decoders, no selection.
# Reuses the frozen v4b test inputs (windows, TW images, DepthWarp v1 regions + v2, geom.npz); only new: LeWM test features.
# Nothing is changed after seeing test. SEEDS="3072 3074" reruns only those (jobs killed by the node), reusing the others.
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
export V4_SPLIT=test STABLEWM_HOME=/scratch/$USER/stable-wm
L=$STABLEWM_HOME/datasets; CK=$STABLEWM_HOME/checkpoints
T=/scratch/$USER/hot3d/v4b/test; OL=$T/lewm; mkdir -p $OL logs
for f in $T/geom.npz $T/samples_test.npz $T/dwf/depthwarp_info.json; do [ -e $f ] || { echo "missing $f"; exit 1; }; done
[ -d $T/dw ] || { echo "missing $T/dw"; exit 1; }
sb() { sbatch --parsable "$@"; }
deps=""
for s in 3072 3073 3074; do
  N=v4b11_lewm_head_s$s; SM="$SM $s=$OL/samples_test_$N.npz"
  case " ${SEEDS:-3072 3073 3074} " in *" $s "*) ;; *) echo "seed $s: reuse $OL/samples_test_$N.npz"; [ -f $OL/samples_test_$N.npz ] || exit 1; continue;; esac
  N=v4b11_lewm_head_s$s; EV=$CK/${N}_ep40; E=/scratch/$USER/hot3d/emb/$N; DEC=$CK/decoder_$N
  for f in $EV/weights_epoch_40.pt $EV/v4.json $E/emb_train.npy $E/emb_val.npy $DEC/decoder.pt; do [ -e $f ] || { echo "missing $f"; exit 1; }; done
  j=$(sb -J lewmt-$s --time=02:00:00 --gres=gpu:a100:1 --cpus-per-task=16 --mem=180G run_gpu.sbatch bash -c "
    set -e
    [ -f $E/emb_test.npy ] || python hot3d_tools/encode.py $EV $L $E --splits test --stride 1
    python hot3d_tools/v4b_eval.py $L /scratch/$USER/hot3d/v4_tw $T/dwf $T/geom.npz '' $OL/samples_test_$N.npz \
      --probe '' --encoder lewm:$EV --feat-dir $E --decoder $DEC --region-dw $T/dw --models $EV")
  deps="$deps:$j"; echo "seed $s eval $j"
done
H=~/hot3d_results/v4b/lewm/test
r=$(sb --dependency=afterok$deps -J lewmt-rep --mem=32G run_short.sbatch bash -c "
  set -e
  python hot3d_tools/lewm_pilot.py seeds $H/seeds --samples$SM --dino $T/samples_test.npz --split test
  cp $OL/samples_test_v4b11_lewm_head_s*.npz $H/
  for s in 3072 3073 3074; do cp /scratch/$USER/hot3d/emb/v4b11_lewm_head_s\$s/emb_test.npy $H/emb_test_s\$s.npy; done
  du -sh $H; du -sh ~; echo LEWM TEST OK")
echo "report $r"
