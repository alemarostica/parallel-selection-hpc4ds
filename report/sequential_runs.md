# Single-core selection runs on one machine

Date: 2026-11-27

## Setup

- Machine: Intel Core i7-1195G7 (4 cores, 8 hardware threads, 12 MB L3), 15 GB RAM, Ubuntu 26.04.1
- Build: `mpicc -O3 -march=native -fopenmp` (GCC 15.2)
- Input: uniform random 32-bit integers generated in memory (default seed 42), median (k = N/2)
- Timed: selection only, not data generation
- 3 runs per case; tables give the median
- CPU governor `powersave`, no core pinning, ordinary desktop session

## Programs

- **Sequential:** `selection_seq`, in-place quickselect (Hoare partition, median-of-3 pivot), no MPI, no OpenMP threads
- **1 x 1:** the parallel program with 1 MPI rank and 1 OpenMP thread, in its four modes

## Selection time (seconds)

| N | Data | Sequential | mom | rand | fr | fr -R |
|---|---|---|---|---|---|---|
| 1e8 | 0.4 GB | 2.31 | 6.18 | 2.41 | 1.23 | **0.40** |
| 2e8 | 0.8 GB | 4.26 | 12.52 | 5.02 | 2.39 | **0.69** |
| 4e8 | 1.6 GB | 7.97 | 25.01 | 8.41 | 4.76 | **1.34** |
| 8e8 | 3.2 GB | 17.67 | 49.35 | 18.54 | 9.28 | **2.41** |

Sequential quickselect, range over the 3 runs: 2.31-2.38, 4.19-4.33, 7.88-7.99, 17.53-17.78 s
(20-23 ns per element).

## Observations

- Sequential time grows roughly linearly: 8x more data takes 7.6x more time.
- On one core, `fr -R` is 5.8-7.3 times faster than the sequential quickselect, and `fr` about 1.8 times.
  This gain is algorithmic and implementation-related, not parallelism.
- Likely reasons (not profiled): Floyd-Rivest discards almost all data in one round, and the `-R` pass
  only reads and is branch-free.
- `rand` is close to the sequential code; `mom` is about 2.7-3.1 times slower.

## Consequence for speedup

Speedup should use the best sequential time as T1. Among the programs measured here that is `fr -R`
on 1 x 1 at the median, not `selection_seq`; for other k see the table below. Using quickselect as T1 would overstate the speedup by about 7x at N = 8e8.

## Different values of k (N = 4e8)

Separate batch, same setup, 1 x 1 for the four modes, 3 runs each; median selection time in seconds.

| k | Sequential | mom | rand | fr | fr -R |
|---|---|---|---|---|---|
| 0 (minimum) | 5.26 | 23.70 | 8.50 | **0.80** | 1.24 |
| N/100 | 5.54 | 23.83 | 8.49 | **0.92** | 1.26 |
| N/10 | 6.40 | 23.98 | 8.26 | 1.61 | **1.25** |
| N/2 (median) | 7.68 | 24.00 | 8.08 | 4.52 | **1.25** |
| 9N/10 | 4.44 | 23.86 | 9.00 | 1.57 | **1.25** |
| N-1 (maximum) | 3.41 | 24.59 | 9.09 | **0.75** | 1.15 |

- `fr -R` (1.15-1.26 s), `mom` and `rand` depend little on k.
- `fr` varies about 6x: fastest at the extremes, slowest at the median.
- The sequential quickselect varies from 3.4 to 7.7 s.
- The best single-core program depends on k: `fr` near the extremes, `fr -R` elsewhere.
- All 72 parallel-program runs passed `-V`, and all five programs returned the same value at each k.

Raw log: `bash-scripts/results/local_k.txt`.

## Correctness

In the median runs, all 48 runs of the 1 x 1 program passed the counting check (`-V`) and returned the same value as the
sequential program at each size. The sequential program was checked against `qsort` at N = 1e8.

## Limits

- One machine, one seed, one distribution; k was varied only at N = 4e8.
- N stops at 8e8, so these times are not directly comparable with the cluster runs (N = 1e10 and above,
  different CPUs).

## Reproduce

```bash
mpicc -O3 -march=native -fopenmp -o selection_seq selection_seq.c io_gen.c kernels.c -lm
mpicc -O3 -march=native -fopenmp -o selection selection_big_gen.c io_gen.c kernels.c pivot.c -lm
./selection_seq -g 800000000
OMP_NUM_THREADS=1 mpirun -n 1 ./selection -g 800000000 -p fr -R -V
```

Raw logs: `bash-scripts/results/local_seq.txt`, `bash-scripts/results/local_1x1.txt`.
