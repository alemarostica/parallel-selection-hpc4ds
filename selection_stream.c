#include "core.h"
#include "selection.h"
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int32_t select_stream_exact(StreamReader *sr, int64_t k,
                                   int64_t switch_size, int *out_passes) {
    const int p = sr->size, me = sr->rank;
    const int64_t CH =
        1 << 22; /* 4M int32s = 16MB per rank buffer, TODO: customize? */
    int32_t *buf = xmalloc((size_t)CH * sizeof(int32_t));

    int32_t lo_val = INT32_MIN, hi_val = INT32_MAX;
    int64_t rem_k = k;
    uint64_t rng = 0x9E3779B97F4A7C15ULL * ((uint64_t)me + 1);
    int passes = 0;

    while (1) {
        passes++;
        stream_open_pass(sr);

        /* Pass A: count active elements in [lo_val, hi_val] and pick one exact
         * candidate */
        int64_t loc_act = 0;
        int32_t loc_cand = lo_val;
        int has_cand = 0;
        int64_t nread = 0;

        while (stream_next_chunk(sr, buf, CH, &nread)) {
            int64_t chunk_act = 0;
#pragma omp parallel for reduction(+ : chunk_act) schedule(static)
            for (int64_t i = 0; i < nread; i++) {
                int32_t x = buf[i];
                if (x >= lo_val && x <= hi_val)
                    chunk_act++;
            }
            if (chunk_act > 0 && !has_cand) {
                uint64_t pick = rng_next(&rng) % (uint64_t)nread;
                for (int64_t i = 0; i < nread; i++) {
                    int32_t x = buf[(pick + (uint64_t)i) % (uint64_t)nread];
                    if (x >= lo_val && x <= hi_val) {
                        loc_cand = x;
                        has_cand = 1;
                        break;
                    }
                }
            }
            loc_act += chunk_act;
        }
        stream_close_pass(sr);

        int64_t glob_act = 0;
        MPI_Allreduce(&loc_act, &glob_act, 1, MPI_INT64_T, MPI_SUM,
                      MPI_COMM_WORLD);

        /* Exact finish: survivors fit in switch_size -> gather and quickselect
         */
        if (glob_act > 0 && glob_act <= switch_size && glob_act <= INT_MAX) {
            int32_t *keep =
                xmalloc((size_t)(loc_act > 0 ? loc_act : 1) * sizeof(int32_t));
            int64_t kpos = 0;
            stream_open_pass(sr);
            while (stream_next_chunk(sr, buf, CH, &nread)) {
                for (int64_t i = 0; i < nread; i++) {
                    int32_t x = buf[i];
                    if (x >= lo_val && x <= hi_val)
                        keep[kpos++] = x;
                }
            }
            stream_close_pass(sr);

            int *rc = xmalloc((size_t)p * sizeof(int)),
                *rd = xmalloc((size_t)p * sizeof(int));
            int loc_cnt = (int)kpos;
            MPI_Gather(&loc_cnt, 1, MPI_INT, rc, 1, MPI_INT, 0, MPI_COMM_WORLD);
            int64_t disp = 0;
            if (me == 0) {
                for (int r = 0; r < p; r++) {
                    rd[r] = (int)disp;
                    disp += rc[r];
                }
            }
            int32_t *all =
                (me == 0)
                    ? xmalloc((size_t)(disp > 0 ? disp : 1) * sizeof(int32_t))
                    : NULL;
            MPI_Gatherv(keep, loc_cnt, MPI_INT32_T, all, rc, rd, MPI_INT32_T, 0,
                        MPI_COMM_WORLD);

            int32_t ans = 0;
            if (me == 0)
                ans = quickselect(all, disp, rem_k);
            MPI_Bcast(&ans, 1, MPI_INT32_T, 0, MPI_COMM_WORLD);

            free(all);
            free(rc);
            free(rd);
            free(keep);
            free(buf);
            *out_passes = passes;
            return ans;
        }

        /* Elect pivot via weighted median over ranks that hold >= 1 active
         * element */
        int64_t mine[2] = {(int64_t)loc_cand, has_cand ? loc_act : 0};
        int64_t *vw = xmalloc((size_t)(2 * p) * sizeof(int64_t));
        int *order = xmalloc((size_t)p * sizeof(int));
        MPI_Allgather(mine, 2, MPI_INT64_T, vw, 2, MPI_INT64_T, MPI_COMM_WORLD);
        int32_t pivot = weighted_median(vw, order, p, glob_act);
        free(vw);
        free(order);

        /* Pass B: exact 3-way counts relative to pivot inside [lo_val, hi_val]
         */
        int64_t loc_tri[3] = {0, 0, 0};
        stream_open_pass(sr);
        while (stream_next_chunk(sr, buf, CH, &nread)) {
            int64_t l = 0, e = 0, g = 0;
#pragma omp parallel for reduction(+ : l, e, g) schedule(static)
            for (int64_t i = 0; i < nread; i++) {
                int32_t x = buf[i];
                if (x < lo_val || x > hi_val)
                    continue;
                if (x < pivot)
                    l++;
                else if (x == pivot)
                    e++;
                else
                    g++;
            }
            loc_tri[0] += l;
            loc_tri[1] += e;
            loc_tri[2] += g;
        }
        stream_close_pass(sr);

        int64_t tri[3] = {0, 0, 0};
        MPI_Allreduce(loc_tri, tri, 3, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

        if (rem_k < tri[0]) {
            if (pivot == INT32_MIN) {
                free(buf);
                *out_passes = passes;
                return INT32_MIN;
            }
            hi_val = pivot - 1;
        } else if (rem_k < tri[0] + tri[1]) {
            free(buf);
            *out_passes = passes;
            return pivot;
        } else {
            rem_k -= (tri[0] + tri[1]);
            if (pivot == INT32_MAX) {
                free(buf);
                *out_passes = passes;
                return INT32_MAX;
            }
            lo_val = pivot + 1;
        }
    }
}

int main(int argc, char **argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    omp_set_dynamic(0);

    StreamReader sr = {0};
    MPI_Comm_rank(MPI_COMM_WORLD, &sr.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &sr.size);
    sr.opt.seed = 42;
    sr.opt.maxv = 2147483647ULL;
    sr.opt.mode = GEN_RANDOM;
    int64_t switch_size = 1 << 22;

    int opt;
    while ((opt = getopt(argc, argv, "g:S:M:m:s:")) != -1) {
        switch (opt) {
        case 'g':
            sr.kind = SRC_GEN_COUNTER;
            sr.global_n = strtoll(optarg, NULL, 10);
            break;
        case 'S':
            sr.opt.seed = strtoull(optarg, NULL, 10);
            break;
        case 'M':
            sr.opt.maxv = strtoull(optarg, NULL, 10);
            break;
        case 'm':
            if (!strcmp(optarg, "sorted"))
                sr.opt.mode = GEN_SORTED;
            else if (!strcmp(optarg, "reverse"))
                sr.opt.mode = GEN_REVERSE;
            else
                sr.opt.mode = GEN_RANDOM;
            break;
        case 's':
            switch_size = strtoll(optarg, NULL, 10);
            break;
        default:
            MPI_Finalize();
            return 1;
        }
    }

    int64_t k = -1;
    if (sr.kind != SRC_GEN_COUNTER) {
        if (optind >= argc) {
            MPI_Finalize();
            return 1;
        }
        if (argc - optind == 1) {
            sr.kind = SRC_MPI_FILE;
            sr.single_path = argv[optind];
        } else {
            sr.kind = SRC_FILE_LIST;
            sr.files = (const char *const *)(argv + optind);
            sr.num_files = argc - optind - 1;
            k = strtoll(argv[argc - 1], NULL, 10);
        }
    }

    /* Probe total size for default median when using single file or -g */
    if (sr.kind == SRC_MPI_FILE) {
        stream_open_pass(&sr);
        stream_close_pass(&sr);
        if (optind + 1 < argc)
            k = strtoll(argv[optind + 1], NULL, 10);
        else
            k = sr.global_n / 2;
    } else if (sr.kind == SRC_GEN_COUNTER) {
        if (optind < argc)
            k = strtoll(argv[optind], NULL, 10);
        else
            k = sr.global_n / 2;
    }

    int passes = 0;
    double t0 = MPI_Wtime();
    int32_t ans = select_stream_exact(&sr, k, switch_size, &passes);
    double dt = MPI_Wtime() - t0;

    if (sr.rank == 0)
        printf("exact stream k-th (k=%" PRId64 ") = %d in %d passes (%.3f s)\n",
               k, ans, passes, dt);

    MPI_Finalize();
    return 0;
}
