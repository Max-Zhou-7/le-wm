#!/bin/bash
# POST HOC diagnostics after the single test run (not the frozen protocol; frozen test results unchanged).
# Outputs in ~/hot3d_results/v3_posthoc/. Usage (login node, only submits): bash hot3d_posthoc_submit.sh
set -e
cd ~/ondemand/dev/LeWM_forecasting/le-wm
E=/scratch/$USER/hot3d/emb
DS=/scratch/$USER/stable-wm/datasets
O=~/hot3d_results/v3_posthoc
mkdir -p $O/rq2_matched $O/person $O/speed $O/lopo
# 1. person generalization: hold out the two training participants with the most recordings (P0011 21, P0012 19+3 val)
L=""
for P in P0011 P0012; do L="$L:$(sbatch --parsable -J lopo-$P hot3d_lopo.sbatch $P)"; done
sbatch --dependency=afterok$L -J ph-lopoboot run_short.sbatch python hot3d_tools/posthoc.py lopoboot $O/lopo P0011 P0012
# 2. per-participant test breakdown + wrist speed
sbatch -J ph-person run_short.sbatch python hot3d_tools/posthoc.py person ~/hot3d_results/v3 $O/person
sbatch -J ph-speed --mem=64G run_short.sbatch python hot3d_tools/posthoc.py speed $DS $O/speed
# 3. RQ2 budget-matched on test
J=""
for V in none head head_hands; do
    for M in lewm dino_best; do
        if [ $M = lewm ]; then POL=hot3d_$V/weights_epoch_40.pt; ED=$E/hot3d_${V}_ep40; else POL=feat:dino_best_$V; ED=$E/dino_best_$V; fi
        N=${M}_$V; mkdir -p $O/rq2_matched/$N
        J="$J:$(sbatch --parsable -J ph-rq2-$N --cpus-per-task=8 --mem=48G --time=03:00:00 run_short.sbatch \
            python hot3d_tools/rq2.py $POL $V $ED $DS figs/posthoc_rq2_matched_$N --split test --posthoc-match \
            --json-out $O/rq2_matched/$N/rq2_test_matched.json)"
    done
done
sbatch --dependency=afterok$J -J ph-rq2boot run_short.sbatch python hot3d_tools/posthoc.py rq2boot $O/rq2_matched $O/rq2_matched/rq2_matched_test.md
squeue -u $USER
