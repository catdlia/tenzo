#define _POSIX_C_SOURCE 200809L
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

int main(int argc, char** argv) {
    const size_t N = 16777216; /* 128 MiB per double array */
    const int REPS = 10;
    const int threads = (argc > 1) ? atoi(argv[1]) : omp_get_max_threads();
    omp_set_num_threads(threads);

    double *a = NULL, *b = NULL, *c = NULL;
    if (posix_memalign((void**)&a, 64, N * sizeof(double)) ||
        posix_memalign((void**)&b, 64, N * sizeof(double)) ||
        posix_memalign((void**)&c, 64, N * sizeof(double))) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }

    double copy_gbps[10], triad_gbps[10];
    const double copy_gb = 2.0 * (double)N * sizeof(double) / 1e9;
    const double triad_gb = 3.0 * (double)N * sizeof(double) / 1e9;

    for (int r = -1; r < REPS; ++r) {
        double t0 = now_sec();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) c[i] = a[i];
        double dt = now_sec() - t0;
        if (r >= 0) {
            copy_gbps[r] = copy_gb / dt;
            printf("stream_rep,copy,%d,%d,%.6f,%.4f\n", threads, r, dt, copy_gbps[r]);
        }
        t0 = now_sec();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) a[i] = b[i] + 3.0 * c[i];
        dt = now_sec() - t0;
        if (r >= 0) {
            triad_gbps[r] = triad_gb / dt;
            printf("stream_rep,triad,%d,%d,%.6f,%.4f\n", threads, r, dt, triad_gbps[r]);
        }
    }
    volatile double sink = a[0] + c[N - 1];
    (void)sink;

    qsort(copy_gbps, REPS, sizeof(double), cmp_double);
    qsort(triad_gbps, REPS, sizeof(double), cmp_double);
    double copy_med = 0.5 * (copy_gbps[4] + copy_gbps[5]);
    double triad_med = 0.5 * (triad_gbps[4] + triad_gbps[5]);
    printf("stream_summary,copy,%d,%.4f,%.4f,%.4f,%.4f\n",
           threads, copy_med, copy_gbps[7] - copy_gbps[2], copy_gbps[0], copy_gbps[9]);
    printf("stream_summary,triad,%d,%.4f,%.4f,%.4f,%.4f\n",
           threads, triad_med, triad_gbps[7] - triad_gbps[2], triad_gbps[0], triad_gbps[9]);
    free(a); free(b); free(c);
    return 0;
}
