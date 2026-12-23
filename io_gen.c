#include "selection.h"
#include <stdint.h>

void suicide(const char *msg) {

    fprintf(stderr, "Error: %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

void *xmalloc(size_t bytes) {

    void *p = malloc(bytes > 0 ? bytes : 1);
    if (!p)
        suicide("out of memory");
    return p;
}

// DATA LOADING

/* Block distribution: the first (n % size) ranks get one extra element. */
void compute_partition(DistArray *a) {

    int64_t base = a->global_n / a->size;
    int64_t rem = a->global_n % a->size;
    a->local_n = base + (a->rank < rem ? 1 : 0);
    a->offset = (int64_t)a->rank * base + (a->rank < rem ? a->rank : rem);
}

void load_array(const char *path, DistArray *a) {

    MPI_File fh;
    if (MPI_File_open(MPI_COMM_WORLD, path, MPI_MODE_RDONLY, MPI_INFO_NULL,
                      &fh) != MPI_SUCCESS)
        suicide("cannot open input file");

    /* Every rank reads its own slice of the file. */
    MPI_Comm_rank(MPI_COMM_WORLD, &a->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &a->size);

    /* rank 0 reads and validates the header, then broadcasts n */
    int64_t n = 0;
    if (a->rank == 0) {

        MPI_Offset fsize;
        MPI_File_get_size(fh, &fsize);
        if (fsize < HEADER_BYTES)
            suicide("file too small to contain a header");
        MPI_File_read_at(fh, 0, &n, 1,

                         MPI_INT64_T, MPI_STATUS_IGNORE);
        if (n <= 0 ||
            fsize != HEADER_BYTES + (MPI_Offset)n * (MPI_Offset)sizeof(int32_t))
            suicide("header does not match file size (corrupt file?)");
    }
    MPI_Bcast(&n, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
    a->global_n = n;

    compute_partition(a);
    a->data = xmalloc(a->local_n * sizeof(int32_t));

    /* chuncked reads: the MPI count is an int */
    int64_t done = 0;
    while (done < a->local_n) {

        int64_t left = a->local_n - done;
        int cnt = (int)(left < READ_CHUNK ? left : READ_CHUNK);
        MPI_Offset byte_off =
            HEADER_BYTES + (MPI_Offset)(a->offset + done) * sizeof(int32_t);
        MPI_File_read_at(fh, byte_off, a->data + done, cnt, MPI_INT32_T,
                         MPI_STATUS_IGNORE);
        done += cnt;
    }
    MPI_File_close(&fh);
}

void free_array(DistArray *a) {

    free(a->data);
    a->data = NULL;
}
// IN-MEMORY DATA GENERATION

/* gen_fill spread over the OpenMP threads */
void gen_fill_parallel(int32_t *dst, int64_t start, int64_t cnt, int64_t n,
                       const Options *opt) {

    const int64_t BLOCK = 1 << 16;
    int64_t nb = (cnt + BLOCK - 1) / BLOCK;
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nb; b++) {

        int64_t s = b * BLOCK, c = cnt - s < BLOCK ? cnt - s : BLOCK;
        gen_fill(dst + s, start + s, c, n, opt->seed, opt->maxv, opt->mode);
    }
}

/* Replaces load_array: every rank generates its own slice, no file, no I/O. */
void generate_array(DistArray *a, const Options *opt) {

    MPI_Comm_rank(MPI_COMM_WORLD, &a->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &a->size);
    a->global_n = opt->gen_n;
    compute_partition(a);
    a->data = xmalloc(a->local_n * sizeof(int32_t));
    gen_fill_parallel(a->data, a->offset, a->local_n, a->global_n, opt);
}

int stream_open_pass(StreamReader *sr) {
    sr->file_idx = 0;
    sr->fh = MPI_FILE_NULL;
    sr->file_elems = 0;
    sr->file_pos = 0;
    sr->global_cursor = 0;

    if (sr->kind == SRC_MPI_FILE) {
        if (MPI_File_open(MPI_COMM_WORLD, sr->single_path, MPI_MODE_RDONLY,
                          MPI_INFO_NULL, &sr->fh) != MPI_SUCCESS)
            suicide("stream: cannot open input file");
        int64_t n = 0;
        if (sr->rank == 0) {
            MPI_Offset fsize = 0;
            MPI_File_get_size(sr->fh, &fsize);
            if (fsize < HEADER_BYTES)
                suicide("stream: file too small for header");
            if (MPI_File_read_at(sr->fh, 0, &n, 1, MPI_INT64_T,
                                 MPI_STATUS_IGNORE) != MPI_SUCCESS)
                suicide("stream: header read failed");
            if (n <= 0 ||
                fsize !=
                    HEADER_BYTES + (MPI_Offset)n * (MPI_Offset)sizeof(int32_t))
                suicide("stream: header/size mismatch");
        }
        MPI_Bcast(&n, 1, MPI_INT64_T, 0, MPI_COMM_WORLD);
        sr->global_n = n;
        int64_t base = n / sr->size, rem = n % sr->size;
        sr->file_elems = base + (sr->rank < rem ? 1 : 0);
        sr->global_cursor =
            (int64_t)sr->rank * base + (sr->rank < rem ? sr->rank : rem);
    } else if (sr->kind == SRC_FILE_LIST && sr->num_files > 0) {
        if (MPI_File_open(MPI_COMM_WORLD, sr->files[0], MPI_MODE_RDONLY,
                          MPI_INFO_NULL, &sr->fh) != MPI_SUCCESS)
            suicide("stream: cannot oper first segment");
        MPI_Offset fsize = 0;
        MPI_File_get_size(sr->fh, &fsize);
        sr->file_elems = fsize / (MPI_Offset)sizeof(int32_t);
    }
    return 0;
}

int stream_next_chunk(StreamReader *sr, int32_t *dst, int64_t cap,
                      int64_t *out_n) {
    *out_n = 0;
    if (sr->kind == SRC_GEN_COUNTER) {
        int64_t rem = sr->global_n - sr->global_cursor;
        if (rem <= 0)
            return 0;
        int64_t cnt = rem < cap ? rem : cap;
        gen_fill_parallel(dst, sr->global_cursor, cnt, sr->global_n, &sr->opt);
        sr->global_cursor += cnt;
        *out_n = cnt;
        return 1;
    }
    if (sr->kind == SRC_MPI_FILE) {
        int64_t rem = sr->file_elems - sr->file_pos;
        if (rem <= 0)
            return 0;
        int cnt = (int)(rem < cap ? rem : cap);
        MPI_Offset off =
            HEADER_BYTES +
            (MPI_Offset)(sr->global_cursor + sr->file_pos) * sizeof(int32_t);
        if (MPI_File_read_at(sr->fh, off, dst, cnt, MPI_INT32_T,
                             MPI_STATUS_IGNORE) != MPI_SUCCESS)
            suicide("stream: MPI_File_read_at failed");
        sr->file_pos += cnt;
        *out_n = cnt;
        return 1;
    }
    /* SRC_FILE_LIST: round-robin segment ownership across ranks */
    while (sr->file_idx < sr->num_files) {
        while (sr->file_pos < sr->file_elems) {
            if ((sr->file_idx % sr->size) == sr->rank) {
                int64_t rem = sr->file_elems - sr->file_pos;
                int cnt = (int)(rem < cap ? rem : cap);
                MPI_Offset off = (MPI_Offset)sr->file_pos * sizeof(int32_t);
                if (MPI_File_read_at(sr->fh, off, dst, cnt, MPI_INT32_T,
                                     MPI_STATUS_IGNORE) != MPI_SUCCESS)
                    suicide("stream: segment read failed");
                sr->file_pos += cnt;
                *out_n = cnt;
                return 1;
            }
            sr->file_pos = sr->file_elems;
        }
        if (sr->fh != MPI_FILE_NULL)
            MPI_File_close(&sr->fh);
        sr->file_idx++;
        sr->file_pos = 0;
        sr->file_elems = 0;
        if (sr->file_idx < sr->num_files) {
            if (MPI_File_open(MPI_COMM_WORLD, sr->files[sr->file_idx],
                              MPI_MODE_RDONLY, MPI_INFO_NULL,
                              &sr->fh) != MPI_SUCCESS)
                suicide("stream: cannot open segment");
            MPI_Offset fsize = 0;
            MPI_File_get_size(sr->fh, &fsize);
            sr->file_elems = fsize / (MPI_Offset)sizeof(int32_t);
        }
    }
    return 0;
}

void stream_close_pass(StreamReader *sr) {
    if (sr->fh != MPI_FILE_NULL) {
        MPI_File_close(&sr->fh);
        sr->fh = MPI_FILE_NULL;
    }
}
