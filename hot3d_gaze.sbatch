#!/bin/bash
#SBATCH -J gaze
#SBATCH -p short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%A_%a.log

# Eye gaze per recording -> /scratch/$USER/hot3d/gaze/<seq>.npz (aligned to the 30 fps RGB rows).
# Usage: sbatch --array=1-198%30 hot3d_gaze.sbatch hot3d_tools/all_sequences.txt
LIST=${1:?sequence list}
SEQ=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST" | tr -d '[:space:]')
source ~/.bashrc
conda activate ~/envs/hot3d
set -e
cd "$SLURM_SUBMIT_DIR"
ROOT=/scratch/$USER/hot3d
mkdir -p $ROOT/gaze
OUT=$ROOT/gaze/$SEQ.npz
[ -f "$OUT" ] && { echo "already done: $OUT"; exit 0; }
PYTHONPATH=$HOME/ondemand/dev/LeWM_forecasting/hot3d/hot3d \
  python hot3d_tools/gaze.py extract $ROOT/aria/$SEQ $ROOT/assets/assets $OUT.tmp.npz
mv $OUT.tmp.npz $OUT
echo "GAZE OK $SEQ"
