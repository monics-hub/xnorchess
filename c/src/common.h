/*
 * xnorchess C port - shared helpers (errors, memory, time, random numbers,
 * float16 conversion, paths, a small thread pool and matrix multiplication).
 */
#ifndef XC_COMMON_H
#define XC_COMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XC_PATH_MAX 1024

void die(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));
void *xmalloc(size_t n);
void *xcalloc(size_t count, size_t size);
float *falloc(size_t n);                 /* 64-byte aligned, zero filled */
double now_sec(void);                    /* monotonic clock, seconds */
long peak_rss_kb(void);                  /* highest resident memory so far (kB) */

/* splitmix64 random numbers: reproducible on every machine */
typedef struct { uint64_t s; } Rng;
void rng_seed(Rng *r, uint64_t seed);
uint64_t rng_next(Rng *r);
uint64_t rng_below(Rng *r, uint64_t n);  /* uniform 0..n-1 */
double rng_uniform(Rng *r);              /* [0, 1) */
double rng_normal(Rng *r);               /* mean 0, std 1 */

/* IEEE half precision, round to nearest even (same as numpy astype("<f2")) */
uint16_t f32_to_f16(float f);
float f16_to_f32(uint16_t h);

/* paths (unix "/" separators) */
void path_join(char *out, size_t n, const char *dir, const char *rel);
void path_dirname(char *out, size_t n, const char *path);
void path_normalize(char *p);            /* removes "." and "dir/.." parts in place */
int file_exists(const char *path);
int dir_exists(const char *path);
int mkdirs(const char *path);            /* mkdir -p */
long long file_size(const char *path);
int str_ends_with(const char *s, const char *suffix);

/* thread pool: run fn(ctx, task, thread) for task = 0..ntasks-1 */
typedef void (*task_fn)(void *ctx, int task, int thread);
void pool_init(int nthreads);
int pool_threads(void);
void pool_run(int ntasks, task_fn fn, void *ctx);

/* C[M x N] += A[M x K] * B[K x N], row-major with leading dimensions */
void gemm_acc(int M, int N, int K, const float *A, int lda, const float *B, int ldb,
              float *C, int ldc);
/* dst[c][r] = src[r][c] */
void transpose(const float *src, int rows, int cols, int lds, float *dst, int ldd);

#endif
