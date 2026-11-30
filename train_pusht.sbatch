#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -o logs/%x_%j.log

MODE=${1:-full}
source ~/.bashrc
conda activate lewm
export PYTHONUNBUFFERED=1
export STABLEWM_HOME=/scratch/zhou.zilu/stable-wm
cd "$SLURM_SUBMIT_DIR"

echo "Mode: $MODE  Node: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'; print('torch', torch.__version__, 'GPU OK:', torch.cuda.get_device_name(0))" || exit 1

# LOCAL_COPY=<table.lance>: copy that dataset to node-local /tmp first (avoids re-reading it from
# scratch over the network when page cache is short; two HOT3D runs on one node fell to <1 it/s).
if [ -n "$LOCAL_COPY" ]; then
    LD=/tmp/lewm_$SLURM_JOB_ID
    mkdir -p $LD/datasets
    trap "rm -rf $LD" EXIT
    t0=$(date +%s)
    for T in $LOCAL_COPY; do                       # space-separated list; home copy if scratch lost it (wipe)
        SRC="$STABLEWM_HOME/datasets/$T"; [ -d "$SRC" ] || SRC="$HOME/hot3d_lance/fov110/$T"
        echo "local copy source: $SRC"; cp -r "$SRC" $LD/datasets/
    done
    echo "local copy of $LOCAL_COPY: $(du -sh $LD/datasets | cut -f1) in $(( $(date +%s) - t0 )) s"
    export LOCAL_DATASET_DIR=$LD
fi

# SPT_CACHE_DIR: Lightning checkpoints (last.ckpt, used to resume) go to scratch instead of ~/.cache (home quota)
[ -n "$SPT_CACHE_DIR" ] && echo "SPT_CACHE_DIR=$SPT_CACHE_DIR"
# RESUME_JOB=<slurm job id>: continue that job's run from its Lightning last.ckpt (full state: epoch, optimizer, LR)
EXTRA=""
if [ -n "$RESUME_JOB" ]; then
    META=$(grep -l "\"slurm_job_id\": \"$RESUME_JOB\"" ${SPT_CACHE_DIR:-$HOME/.cache/stable-pretraining}/runs/*/*/*/run_meta.json | head -1)
    CK=$(dirname "$META")/checkpoints/last.ckpt
    [ -f "$CK" ] || { echo "RESUME: no last.ckpt for job $RESUME_JOB ($META)"; exit 1; }
    echo "RESUME from job $RESUME_JOB: $CK"
    EXTRA="+resume_from=$CK"
fi
CMD="python train.py data=${DATA:-pusht} wandb.enabled=false ${*:2} $EXTRA"
if [ "$MODE" = "smoke" ]; then
    timeout ${SMOKE_MIN:-15}m $CMD; rc=$?
    [ $rc -eq 124 ] && { echo "SMOKE OK"; exit 0; }
    exit $rc
else
    $CMD
fi
