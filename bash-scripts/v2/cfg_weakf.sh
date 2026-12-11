#!/bin/bash
#PBS -N cfg_weakf
#PBS -l select=16:ncpus=16:mpiprocs=8:mem=72gb
#PBS -l walltime=00:20:00
#PBS -l place=scatter
#PBS -q shortHPC4DS
#PBS -o logs/cfg_weakf.txt
#PBS -e logs/cfg_weakf_err.txt

cd $PBS_O_WORKDIR
mkdir -p logs
module load MPICH/3.4.2-GCC-10.3.0
export OMP_NUM_THREADS=2

# frR only: default sample vs -f 250000, alternated
for rep in 1 2 3; do
    for n in 1 2 4 8 16; do
        for f in default 250000; do
            extra=""
            [[ $f != default ]] && extra="-f $f"
            echo "### nodes=$n f=$f | pivot=frR | rep=$rep"
            mpirun -n $((n*8)) -ppn 8 ./mpi_wrapper.sh ./selection -p fr -R $extra -d -V -g $((n*15000000000))
        done
    done
done
