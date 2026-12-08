#!/bin/bash
#PBS -N cfg_layout
#PBS -l select=16:ncpus=16:mpiprocs=16:mem=72gb
#PBS -l walltime=01:30:00
#PBS -l place=scatter
#PBS -q shortHPC4DS
#PBS -o logs/cfg_layout.txt
#PBS -e logs/cfg_layout_err.txt

cd $PBS_O_WORKDIR
mkdir -p logs
export OMP_NUM_THREADS=4
module load MPICH/3.4.2-GCC-10.3.0
source ./cfg_lib.sh

for ppn in 16 8 4 2; do
    export PPN=$ppn OMP_NUM_THREADS=$((16/ppn))
    RANKS=$((16*ppn)) bench "layout=${ppn}x$OMP_NUM_THREADS" -g 240000000000
done
