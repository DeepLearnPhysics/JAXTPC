#!/bin/bash
# Closure stage 2 on one stage-1 dataset: reads <in prefix>_<i>.npy, saves <out.npz>.
#   usage (from closure/cosmic): [SIF=<container>] sbatch <resources> s2.sh <in prefix> <out.npz> --truth <truth.npz> [run_stage2 args]
#   env: SIF (container image; unset: python3 on the node), SIF_BIND (singularity -B list), JAX_COMPILATION_CACHE_DIR
set -euo pipefail
D=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}; [ -f $D/run_stage2.py ] || { echo "submit from closure/cosmic"; exit 1; }
P=$1; O=$2; shift 2
cd $D
RUN=${SIF:+singularity exec --nv ${SIF_BIND:+-B $SIF_BIND} $SIF}
PYTHONPATH= $RUN python3 run_stage2.py --inputs "${P}_*.npy" --save $O "$@"
