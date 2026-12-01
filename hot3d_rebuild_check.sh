#!/bin/bash
# Wipe check: rebuild TimeWarp + DepthWarp (v1 and v2) from HOME inputs only and compare with the scratch originals.
#   tables  ~/hot3d_lance/fov110 ; fisheye: P0001 ~/hot3d_fisheye/p0001_anchor15, test ~/hot3d_fisheye/fisheye512
#   fresh empty HF cache (the depth model must download); outputs to node-local /tmp. Nothing on scratch is written.
# Usage (GPU): sbatch -J rebuild-chk --gres=gpu:a100:1 --time=01:30:00 --mem=96G run_gpu.sbatch bash hot3d_rebuild_check.sh
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
L=~/hot3d_lance/fov110
T=/tmp/rebuild_$SLURM_JOB_ID; mkdir -p $T; trap "rm -rf $T" EXIT
export HF_HOME=$T/hf STABLEWM_HOME=$T/swm      # nothing from the scratch caches
S=/scratch/$USER/hot3d
for SPLIT in val test; do
  if [ $SPLIT = val ]; then unset V4_SPLIT; F=~/hot3d_fisheye/p0001_anchor15; REF_DW=$S/v4b/dw; REF_DWF=$S/v4b/dwf
  else export V4_SPLIT=test; F=~/hot3d_fisheye/fisheye512; REF_DW=$S/v4b/test/dw; REF_DWF=$S/v4b/test/dwf; fi
  O=$T/$SPLIT; mkdir -p $O/tw $O/dw $O/dwf
  for i in 0 1; do python hot3d_tools/v4_eval.py tw $L $F $O/tw --index $i; done
  python hot3d_tools/v4b.py depthwarp $L $O/dw
  python hot3d_tools/v4b.py depthwarp_fish $L $F $O/dwf --v1-dir $O/dw
  python - $O $S/v4_tw $REF_DW $REF_DWF <<'PY'
import sys, glob, os, numpy as np
O, rtw, rdw, rdwf = sys.argv[1:]
worst = {}
for sub, ref in [("tw", rtw), ("dw", rdw), ("dwf", rdwf)]:
    fs = sorted(glob.glob(f"{O}/{sub}/*.npz"))
    assert fs, sub
    for f in fs:
        a, b = np.load(f), np.load(f"{ref}/{os.path.basename(f)}")
        assert set(a.files) == set(b.files), (f, set(a.files) ^ set(b.files))
        for k in a.files:
            x, y = a[k], b[k]
            assert x.shape == y.shape, (f, k, x.shape, y.shape)
            if x.dtype.kind in "fiub":
                d = np.abs(x.astype(np.float64) - y.astype(np.float64))
                m = float(d.mean()); worst[(sub, k)] = max(worst.get((sub, k), (0, 0)), (m, float(d.max())))
            else:
                assert (x == y).all(), (f, k)
    print(f"{sub}: {len(fs)} files compared")
for (sub, k), (m, mx) in sorted(worst.items()):
    print(f"  {sub}.{k}: worst-file mean abs diff {m:.4g}, max {mx:.4g}")
PY
  echo "REBUILD $SPLIT OK"
done
echo "REBUILD CHECK OK"
