#!/bin/bash
#PBS -N cfg_weak
#PBS -l select=16:ncpus=16:mpiprocs=8:mem=72gb
#PBS -l walltime=01:00:00
#PBS -l place=scatter
#PBS -q shortHPC4DS
#PBS -o logs/cfg_weak.txt
#PBS -e logs/cfg_weak_err.txt

cd $PBS_O_WORKDIR
mkdir -p logs
export OMP_NUM_THREADS=4
module load MPICH/3.4.2-GCC-10.3.0
source ./cfg_lib.sh

export OMP_NUM_THREADS=2 PPN=8
for n in 1 2 4 8 16; do RANKS=$((n*8)) bench "nodes=$n" -g $((n*15000000000)); done
