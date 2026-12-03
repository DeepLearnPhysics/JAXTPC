#!/bin/bash
# Closure stage 1 as a Slurm array: task i fits muons 20 i .. 20 i + 19 (or the ids on line i + 1 of $IDS_FILE)
# and writes <out prefix>_<i>.npy.
#   usage (from closure/cosmic): [SIF=<container>] sbatch --array 0-49 <resources> s1.sh <out prefix> --truth <truth.npz> [run_stage1 args]
#   env: SIF (container image; unset: python3 on the node), SIF_BIND (singularity -B list), IDS_FILE, JAX_COMPILATION_CACHE_DIR
set -euo pipefail
D=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}; [ -f $D/run_stage1.py ] || { echo "submit from closure/cosmic"; exit 1; }
P=$1; shift; ID=$SLURM_ARRAY_TASK_ID
cd $D
if [ -n "${IDS_FILE:-}" ]; then SEL="--ids $(sed -n "$((ID + 1))p" $IDS_FILE)"; else SEL="--muons 20 --first $((20 * ID))"; fi
RUN=${SIF:+singularity exec --nv ${SIF_BIND:+-B $SIF_BIND} $SIF}
PYTHONPATH= $RUN python3 run_stage1.py $SEL "$@" --out ${P}_${ID}.npy
