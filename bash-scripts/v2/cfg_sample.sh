#!/bin/bash
#PBS -N cfg_sample
#PBS -l select=8:ncpus=8:mpiprocs=2:mem=16gb
#PBS -l walltime=00:40:00
#PBS -l place=scatter
#PBS -q shortHPC4DS
#PBS -o logs/cfg_sample.txt
#PBS -e logs/cfg_sample_err.txt

cd $PBS_O_WORKDIR
mkdir -p logs
export OMP_NUM_THREADS=4
module load MPICH/3.4.2-GCC-10.3.0

# FR sample-size sweep at N=2e10, k=N/2 (-f 0 is not allowed: "default" = no -f)
N=20000000000
run(){
    echo "### sample=$1 | pivot=$2 | rep=$rep"; shift 2
    mpirun -n 16 ./mpi_wrapper.sh ./selection -d -V -g $N "$@"
}
for rep in 1 2 3; do
    run - mom -p mom
    run - rand -p rand
    for f in default 250000 500000 1000000 2000000 4000000 8000000; do
        extra=""
        [[ $f != default ]] && extra="-f $f"
        run $f fr -p fr $extra
        run $f frR -p fr -R $extra
    done
done
