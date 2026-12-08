#!/bin/bash
#PBS -N cfg_switch
#PBS -l select=16:ncpus=8:mpiprocs=4:mem=16gb
#PBS -l walltime=00:40:00
#PBS -l place=scatter
#PBS -q shortHPC4DS
#PBS -o logs/cfg_switch.txt
#PBS -e logs/cfg_switch_err.txt

cd $PBS_O_WORKDIR
mkdir -p logs
export OMP_NUM_THREADS=4
module load MPICH/3.4.2-GCC-10.3.0
source ./cfg_lib.sh

export OMP_NUM_THREADS=2
RANKS=64
for s in 500000 4000000 16000000 64000000; do bench "s=$s" -g 10000000000 -s $s; done