#!/bin/bash
#PBS -N cfg_strong
#PBS -l select=8:ncpus=16:mpiprocs=16:mem=48gb
#PBS -l walltime=03:00:00
#PBS -l place=scatter
#PBS -q shortHPC4DS
#PBS -o logs/cfg_strong.txt
#PBS -e logs/cfg_strong_err.txt

cd $PBS_O_WORKDIR
mkdir -p logs
export OMP_NUM_THREADS=4
module load MPICH/3.4.2-GCC-10.3.0
source ./cfg_lib.sh

N=10000000000
# sequential baseline (T1 for speedup): plain quickselect, no MPI, no OpenMP
for rep in 1 2 3; do
    echo "### seq cores=1 | rep=$rep"
    ./selection_seq -g $N
done
export PPN=16
for t in 1 2 4 8 16; do OMP_NUM_THREADS=$t RANKS=1 bench "threads cores=$t" -g $N; done
export OMP_NUM_THREADS=1
for r in 1 2 4 8 16; do RANKS=$r bench "mpi cores=$r" -g $N; done
export OMP_NUM_THREADS=4 PPN=4
for r in 8 16 32; do RANKS=$r bench "hybrid cores=$((r*4))" -g $N; done
