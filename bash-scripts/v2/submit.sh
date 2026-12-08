#!/bin/bash
# Usage: ./submit.sh <job.sh>
# Builds selection from the sources in the repo root, then submits the job.
set -e
[[ -r "$1" ]] || { echo "Usage: $0 <job.sh>" >&2; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
# sources next to this script (flat copy) or one level up (repo layout)
SRC="$HERE"
while [[ ! -r "$SRC/selection_big_gen.c" && "$SRC" != / ]]; do SRC="$(dirname "$SRC")"; done
module unload MPICH/3.4.2-GCC-10.3.0
module load MPICH/3.4.2-GCC-10.3.0
mpicc -O3 -march=haswell -fopenmp -I"$SRC" \
    "$SRC"/selection_big_gen.c "$SRC"/io_gen.c "$SRC"/kernels.c "$SRC"/pivot.c -lm \
    -o selection
mpicc -O3 -march=haswell -fopenmp -I"$SRC" \
    "$SRC"/selection_seq.c "$SRC"/io_gen.c "$SRC"/kernels.c -lm \
    -o selection_seq
chmod +x mpi_wrapper.sh
mkdir -p logs
name=$(basename "$1" .sh)
for i in $(seq 1 ${2:-5}); do
    qsub -o logs/${name}_j$i.txt -e logs/${name}_j${i}_err.txt "$1" 
done
