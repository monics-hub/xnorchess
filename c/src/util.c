#include "common.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#ifndef XC_NO_THREADS
#include <pthread.h>
#include <stdatomic.h>
#endif

void die(const char *fmt, ...) {
    va_list ap;
    fflush(stdout);
    va_start(ap, fmt);
    fputs("error: ", stderr);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(1);
}

void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory (%zu bytes)", n);
    return p;
}

void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p) die("out of memory (%zu x %zu bytes)", count, size);
    return p;
}

float *falloc(size_t n) {
    void *p = NULL;
    size_t bytes = (n ? n : 1) * sizeof(float);
    bytes = (bytes + 63) & ~(size_t)63;
    if (posix_memalign(&p, 64, bytes)) die("out of memory (%zu floats)", n);
    memset(p, 0, bytes);
    return p;
}

double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

long peak_rss_kb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss;   /* kB on Linux */
}

/* ---- random numbers ------------------------------------------------------ */
void rng_seed(Rng *r, uint64_t seed) { r->s = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL; }

uint64_t rng_next(Rng *r) {
    uint64_t z = (r->s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t rng_below(Rng *r, uint64_t n) {
    if (n <= 1) return 0;
    uint64_t limit = UINT64_MAX - UINT64_MAX % n, x;
    do x = rng_next(r); while (x >= limit);
    return x % n;
}

double rng_uniform(Rng *r) { return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

double rng_normal(Rng *r) {
    double u1, u2;
    do u1 = rng_uniform(r); while (u1 <= 1e-300);
    u2 = rng_uniform(r);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/* ---- float16 --------------------------------------------------------------- */
uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000, mant = x & 0x7fffff;
    int32_t exp = (x >> 23) & 0xff;
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00 | (mant ? 0x200 : 0));
    int32_t e = exp - 127 + 15;
    if (e >= 0x1f) return (uint16_t)(sign | 0x7c00);
    if (e <= 0) {                               /* subnormal half */
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000;
        int shift = 14 - e;
        uint32_t half = mant >> shift, rem = mant & ((1u << shift) - 1), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = ((uint32_t)e << 10) | (mant >> 13), rem = mant & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) half++;
    return (uint16_t)(sign | half);
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ff, x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            int e = 1;
            while (!(mant & 0x400)) { mant <<= 1; e--; }
            mant &= 0x3ff;
            x = sign | ((uint32_t)(e + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) x = sign | 0x7f800000 | (mant << 13);
    else x = sign | ((exp + 112) << 23) | (mant << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}

/* ---- paths ------------------------------------------------------------------- */
void path_join(char *out, size_t n, const char *dir, const char *rel) {
    if (rel[0] == '/' || !dir || !dir[0]) snprintf(out, n, "%s", rel);
    else snprintf(out, n, "%s/%s", dir, rel);
    path_normalize(out);
}

void path_dirname(char *out, size_t n, const char *path) {
    snprintf(out, n, "%s", path);
    char *slash = strrchr(out, '/');
    if (!slash) snprintf(out, n, ".");
    else if (slash == out) out[1] = 0;
    else *slash = 0;
}

void path_normalize(char *p) {
    int absolute = p[0] == '/';
    char *parts[256];
    int np = 0;
    char buf[XC_PATH_MAX];
    snprintf(buf, sizeof buf, "%s", p);
    for (char *tok = strtok(buf, "/"); tok; tok = strtok(NULL, "/")) {
        if (!strcmp(tok, ".")) continue;
        if (!strcmp(tok, "..") && np > 0 && strcmp(parts[np - 1], "..")) { np--; continue; }
        if (!strcmp(tok, "..") && absolute) continue;
        if (np < 256) parts[np++] = tok;
    }
    char out[XC_PATH_MAX];
    size_t len = 0;
    out[0] = 0;
    if (absolute) out[len++] = '/', out[len] = 0;
    for (int i = 0; i < np; i++) {
        len += snprintf(out + len, sizeof out - len, "%s%s", i ? "/" : "", parts[i]);
        if (len >= sizeof out) break;
    }
    if (!out[0]) snprintf(out, sizeof out, ".");
    strcpy(p, out);
}

int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

int dir_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

int mkdirs(const char *path) {
    char buf[XC_PATH_MAX];
    snprintf(buf, sizeof buf, "%s", path);
    for (char *p = buf + 1; *p; p++) {
        if (*p == '/') {
            *p = 0;
            if (mkdir(buf, 0755) && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(buf, 0755) && errno != EEXIST) return -1;
    return 0;
}

long long file_size(const char *path) {
    struct stat st;
    return stat(path, &st) ? -1 : (long long)st.st_size;
}

int str_ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

/* ---- thread pool ------------------------------------------------------------ */
#ifdef XC_NO_THREADS
void pool_init(int nthreads) { (void)nthreads; }
int pool_threads(void) { return 1; }
void pool_run(int ntasks, task_fn fn, void *ctx) {
    for (int t = 0; t < ntasks; t++) fn(ctx, t, 0);
}
#else
static struct {
    int n, quit, workers_done;
    unsigned gen;
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t cv, done_cv;
    task_fn fn;
    void *ctx;
    int ntasks;
    atomic_int next;
} P = {1, 0, 0, 0, NULL, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER,
       PTHREAD_COND_INITIALIZER, NULL, NULL, 0, 0};

static void run_tasks(int tid) {
    int t;
    while ((t = atomic_fetch_add(&P.next, 1)) < P.ntasks) P.fn(P.ctx, t, tid);
}

static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    unsigned seen = 0;
    pthread_mutex_lock(&P.mu);
    for (;;) {
        while (P.gen == seen && !P.quit) pthread_cond_wait(&P.cv, &P.mu);
        if (P.quit) break;
        seen = P.gen;
        pthread_mutex_unlock(&P.mu);
        run_tasks(tid);
        pthread_mutex_lock(&P.mu);
        if (++P.workers_done == P.n - 1) pthread_cond_signal(&P.done_cv);
    }
    pthread_mutex_unlock(&P.mu);
    return NULL;
}

void pool_init(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (P.th || nthreads == 1) { if (!P.th) P.n = 1; return; }
    P.n = nthreads;
    P.th = xcalloc(nthreads, sizeof(pthread_t));
    for (int i = 1; i < nthreads; i++)
        if (pthread_create(&P.th[i], NULL, worker, (void *)(intptr_t)i)) die("cannot start threads");
}

int pool_threads(void) { return P.n; }

void pool_run(int ntasks, task_fn fn, void *ctx) {
    if (P.n <= 1 || ntasks <= 1) {
        for (int t = 0; t < ntasks; t++) fn(ctx, t, 0);
        return;
    }
    pthread_mutex_lock(&P.mu);
    P.fn = fn;
    P.ctx = ctx;
    P.ntasks = ntasks;
    atomic_store(&P.next, 0);
    P.workers_done = 0;
    P.gen++;
    pthread_cond_broadcast(&P.cv);
    pthread_mutex_unlock(&P.mu);
    run_tasks(0);
    pthread_mutex_lock(&P.mu);
    while (P.workers_done < P.n - 1) pthread_cond_wait(&P.done_cv, &P.mu);
    pthread_mutex_unlock(&P.mu);
}
#endif

/* ---- matrix multiplication ------------------------------------------------------ */
/* C[M x N] += A[M x K] * B[K x N]. Register-blocked micro-kernels: with AVX2/FMA a
 * 6 x 16 block (12 vector accumulators, the classic Haswell layout); otherwise a
 * portable C version. Accumulation over k is sequential, so results do not depend
 * on the number of threads. */
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static inline void kern6x16(int K, const float *A, int lda, const float *B, int ldb, float *C, int ldc) {
    __m256 c[6][2];
    for (int r = 0; r < 6; r++) {
        c[r][0] = _mm256_loadu_ps(C + (size_t)r * ldc);
        c[r][1] = _mm256_loadu_ps(C + (size_t)r * ldc + 8);
    }
    const float *a0 = A, *a1 = A + lda, *a2 = A + 2 * (size_t)lda, *a3 = A + 3 * (size_t)lda,
                *a4 = A + 4 * (size_t)lda, *a5 = A + 5 * (size_t)lda;
    for (int k = 0; k < K; k++) {
        const float *b = B + (size_t)k * ldb;
        __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8), a;
        a = _mm256_broadcast_ss(a0 + k); c[0][0] = _mm256_fmadd_ps(a, b0, c[0][0]); c[0][1] = _mm256_fmadd_ps(a, b1, c[0][1]);
        a = _mm256_broadcast_ss(a1 + k); c[1][0] = _mm256_fmadd_ps(a, b0, c[1][0]); c[1][1] = _mm256_fmadd_ps(a, b1, c[1][1]);
        a = _mm256_broadcast_ss(a2 + k); c[2][0] = _mm256_fmadd_ps(a, b0, c[2][0]); c[2][1] = _mm256_fmadd_ps(a, b1, c[2][1]);
        a = _mm256_broadcast_ss(a3 + k); c[3][0] = _mm256_fmadd_ps(a, b0, c[3][0]); c[3][1] = _mm256_fmadd_ps(a, b1, c[3][1]);
        a = _mm256_broadcast_ss(a4 + k); c[4][0] = _mm256_fmadd_ps(a, b0, c[4][0]); c[4][1] = _mm256_fmadd_ps(a, b1, c[4][1]);
        a = _mm256_broadcast_ss(a5 + k); c[5][0] = _mm256_fmadd_ps(a, b0, c[5][0]); c[5][1] = _mm256_fmadd_ps(a, b1, c[5][1]);
    }
    for (int r = 0; r < 6; r++) {
        _mm256_storeu_ps(C + (size_t)r * ldc, c[r][0]);
        _mm256_storeu_ps(C + (size_t)r * ldc + 8, c[r][1]);
    }
}

/* rows x 8 block, rows <= 6 */
static inline void kernRx8(int R, int K, const float *A, int lda, const float *B, int ldb, float *C, int ldc) {
    __m256 c[6];
    for (int r = 0; r < R; r++) c[r] = _mm256_loadu_ps(C + (size_t)r * ldc);
    for (int k = 0; k < K; k++) {
        __m256 b0 = _mm256_loadu_ps(B + (size_t)k * ldb);
        for (int r = 0; r < R; r++)
            c[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(A + (size_t)r * lda + k), b0, c[r]);
    }
    for (int r = 0; r < R; r++) _mm256_storeu_ps(C + (size_t)r * ldc, c[r]);
}

/* rows x 16 block, rows < 6 */
static inline void kernRx16(int R, int K, const float *A, int lda, const float *B, int ldb, float *C, int ldc) {
    kernRx8(R, K, A, lda, B, ldb, C, ldc);
    kernRx8(R, K, A, lda, B + 8, ldb, C + 8, ldc);
}

void gemm_acc(int M, int N, int K, const float *A, int lda, const float *B, int ldb,
              float *C, int ldc) {
    int N16 = N & ~15, N8 = N & ~7;
    for (int j = 0; j < N16; j += 16) {
        int i = 0;
        for (; i + 6 <= M; i += 6)
            kern6x16(K, A + (size_t)i * lda, lda, B + j, ldb, C + (size_t)i * ldc + j, ldc);
        if (i < M) kernRx16(M - i, K, A + (size_t)i * lda, lda, B + j, ldb, C + (size_t)i * ldc + j, ldc);
    }
    if (N8 > N16)
        for (int i = 0; i < M; i += 6)
            kernRx8(M - i < 6 ? M - i : 6, K, A + (size_t)i * lda, lda, B + N16, ldb, C + (size_t)i * ldc + N16, ldc);
    if (N8 < N)
        for (int i = 0; i < M; i++) {
            float *c = C + (size_t)i * ldc;
            const float *a = A + (size_t)i * lda;
            for (int k = 0; k < K; k++) {
                const float *b = B + (size_t)k * ldb;
                for (int j = N8; j < N; j++) c[j] += a[k] * b[j];
            }
        }
}

#else   /* portable version */

void gemm_acc(int M, int N, int K, const float *A, int lda, const float *B, int ldb,
              float *C, int ldc) {
    int N16 = N & ~15;
    for (int j = 0; j < N16; j += 16)
        for (int i = 0; i < M; i += 4) {
            int R = M - i < 4 ? M - i : 4;
            float c[4][16];
            for (int r = 0; r < R; r++) memcpy(c[r], C + (size_t)(i + r) * ldc + j, sizeof c[r]);
            for (int k = 0; k < K; k++) {
                const float *b = B + (size_t)k * ldb + j;
                for (int r = 0; r < R; r++) {
                    float a = A[(size_t)(i + r) * lda + k];
                    for (int q = 0; q < 16; q++) c[r][q] += a * b[q];
                }
            }
            for (int r = 0; r < R; r++) memcpy(C + (size_t)(i + r) * ldc + j, c[r], sizeof c[r]);
        }
    if (N16 < N)
        for (int i = 0; i < M; i++) {
            float *c = C + (size_t)i * ldc;
            const float *a = A + (size_t)i * lda;
            for (int k = 0; k < K; k++) {
                const float *b = B + (size_t)k * ldb;
                for (int j = N16; j < N; j++) c[j] += a[k] * b[j];
            }
        }
}
#endif

void transpose(const float *src, int rows, int cols, int lds, float *dst, int ldd) {
    for (int r0 = 0; r0 < rows; r0 += 16)
        for (int c0 = 0; c0 < cols; c0 += 16) {
            int r1 = r0 + 16 < rows ? r0 + 16 : rows, c1 = c0 + 16 < cols ? c0 + 16 : cols;
            for (int r = r0; r < r1; r++)
                for (int c = c0; c < c1; c++) dst[(size_t)c * ldd + r] = src[(size_t)r * lds + c];
        }
}
