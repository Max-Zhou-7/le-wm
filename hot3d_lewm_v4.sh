#!/bin/bash
# v4b LeWM pilot (val P0001 only): end-to-end LeWM on the 11-person v4 split, v3 settings (40 epochs, A100, bf16).
# Usage: bash hot3d_lewm_v4.sh <variant> <n_jobs> [seed]   -> chain of n_jobs 8 h jobs; each stops itself after
# 7 h 25 min and the next resumes from its last.ckpt (full state). Jobs after the run ends exit fast.
# Lightning restores the elapsed time from the checkpoint, so part k gets max_time = k x 7 h 25 (total, not per job).
# Continue a chain: RESUME_JOB0=<last finished part's job id> PART0=<parts already done> bash hot3d_lewm_v4.sh <V> <n>
set -e
V=$1; N=${2:-2}; S=${3:-3072}
NAME=v4b11_lewm_${V}_s$S
export DATA=hot3d_v4 SPT_CACHE_DIR=${SPT_CACHE_DIR:-/scratch/$USER/spt_cache}
export LOCAL_COPY="hot3d_train_fov110.lance hot3d_val_fov110.lance hot3d_nogt_fov110.lance"
ARGS="full output_model_name=$NAME data.hot3d.action_variant=$V seed=$S num_workers=14 +val_num_workers=2 \
trainer.max_epochs=40"
prev=${RESUME_JOB0:-}; P0=${PART0:-0}
for j in $(seq 1 $N); do
  i=$((P0 + j)); MIN=$((i * 445)); MT=$(printf "%02d:%02d:%02d:00" $((MIN / 1440)) $((MIN % 1440 / 60)) $((MIN % 60)))
  DEP=""; [ -n "$prev" ] && [ $j -gt 1 ] && DEP="--dependency=afterany:$prev"   # RESUME_JOB0 has already ended
  RJ=""; [ -n "$prev" ] && RJ="RESUME_JOB=$prev"
  prev=$(env $RJ sbatch --parsable $DEP -J lewm4-$V-$i --time=08:00:00 --gres=gpu:a100:1 --cpus-per-task=16 --mem=96G \
         train_pusht.sbatch $ARGS +trainer.max_time=$MT)
  echo "$NAME part $i: job $prev (max_time $MT total)"
done
