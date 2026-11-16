#include "net.h"
#include "common.h"
#include "encode.h"

#include <math.h>
#ifndef MINIMAL
#include "config.h"
#endif

/* boards per convolution task: 4 for training (big batches), 1 for playing (small
   tiles keep the engine's memory low). Set by net_forward/net_backward. */
static int g_ch = 4;
#define CHN (g_ch * 64)      /* columns per convolution task */
#define LDT (CHN + 16)       /* padded leading dimension of column tiles (avoids cache conflicts) */
#define ROWS 16              /* batch rows per linear-layer task */
#define MAX_THREADS 128

static int imax(int a, int b) { return a > b ? a : b; }

/* time per phase, printed by `xnorc train --benchmark` */
double net_prof[8];
const char *net_prof_names[8] = {"conv fwd", "conv bwd", "batchnorm", "linear", "elementwise", "grad map", "adam", ""};
#define PROF_BEGIN double prof_t0 = now_sec()
#define PROF_END(i) net_prof[i] += now_sec() - prof_t0
static int imin(int a, int b) { return a < b ? a : b; }

/* ---- architecture ------------------------------------------------------------ */
#ifndef MINIMAL
void arch_from_config(Arch *a) {
    memset(a, 0, sizeof *a);
    a->xnor = cfg_bool("xnor_net", 1);
    a->fp_ends = cfg_bool("full_precision_first_last", 0);
    const char *head = cfg_str("policy_head", "conv");
    if (strcmp(head, "conv") && strcmp(head, "fc")) die("policy_head must be conv or fc, not %s", head);
    a->policy_fc = !strcmp(head, "fc");
    a->blocks = (int)cfg_int("num_blocks", 1);
    a->filters = (int)cfg_int("num_filters", 24);
    a->planes = (int)cfg_int("input_planes", 16);
    a->stem_k = (int)cfg_int("alpha_kernel_size", 3);
    a->res_k = (int)cfg_int("resnet_kernel_size", 3);
    a->res_bn = cfg_bool("resnet_batchnorm", 1);
    a->vk = (int)cfg_int("value_conv_kernel_size", 1);
    a->vc = (int)cfg_int("value_conv_output_channels", 1);
    a->vmid = (int)cfg_int("value_linear_mid", 256);
    a->vout = (int)cfg_int("value_linear_out", 1);
    a->pk = a->policy_fc ? (int)cfg_int("policy_fc_conv_kernel_size", 1)
                         : (int)cfg_int("policy_conv_kernel_size", 3);
    a->pc = (int)cfg_int("policy_conv_output_channels", 1);
    a->plin = (int)cfg_int("policy_linear_output_channels", 4608);
    if (cfg_int("resnet_stride", 1) != 1 || cfg_int("resnet_padding", a->res_k / 2) != a->res_k / 2)
        die("resnet_stride must be 1 and resnet_padding must be resnet_kernel_size // 2 "
            "(the board must stay 8x8)");
    arch_check(a);
}
#endif

void arch_check(const Arch *a) {
    if (a->planes != NUM_PLANES) die("input_planes must be 16");
    if (a->stem_k != 3) die("alpha_kernel_size must be 3 (alpha_net.py pads the input convolution by 1)");
    if (a->res_k < 1 || !(a->res_k & 1)) die("resnet_kernel_size must be odd");
    if (a->vk != 1) die("value_conv_kernel_size must be 1 (alpha_net.py uses padding 0)");
    if (a->vout != 1) die("value_linear_out must be 1 (one tanh value)");
    if (a->policy_fc && a->pk != 1) die("policy_fc_conv_kernel_size must be 1");
    if (!a->policy_fc && (a->pk < 1 || !(a->pk & 1))) die("policy_conv_kernel_size must be odd");
    if (a->policy_fc && a->plin != POLICY_SIZE) die("policy_linear_output_channels must be 4608");
    if (a->blocks < 0 || a->blocks > 32 || a->filters < 1 || a->filters > 1024 || a->vc < 1 ||
        a->vmid < 1 || a->pc < 1)
        die("unsupported architecture sizes");
}

void arch_to_header(const Arch *a, uint16_t h[ARCH_FIELDS]) {
    memset(h, 0, ARCH_FIELDS * sizeof *h);
    int v[] = {1, a->xnor, a->fp_ends, a->policy_fc, a->blocks, a->filters, a->planes, a->stem_k,
               a->res_k, a->res_bn, a->vk, a->vc, a->vmid, a->vout, a->pk, a->pc, a->plin, a->xnor};
    for (size_t i = 0; i < sizeof v / sizeof v[0]; i++) h[i] = (uint16_t)v[i];
}

int arch_from_header(Arch *a, const uint16_t h[ARCH_FIELDS]) {
    if (h[0] != 1) return -1;
    a->xnor = h[1]; a->fp_ends = h[2]; a->policy_fc = h[3]; a->blocks = h[4]; a->filters = h[5];
    a->planes = h[6]; a->stem_k = h[7]; a->res_k = h[8]; a->res_bn = h[9]; a->vk = h[10];
    a->vc = h[11]; a->vmid = h[12]; a->vout = h[13]; a->pk = h[14]; a->pc = h[15]; a->plin = h[16];
    return 0;
}

int arch_equal(const Arch *x, const Arch *y) {
    uint16_t a[ARCH_FIELDS], b[ARCH_FIELDS];
    arch_to_header(x, a);
    arch_to_header(y, b);
    return !memcmp(a, b, sizeof a);
}

void arch_print_mismatch(const Arch *f, const Arch *c, const char *what) {
    fprintf(stderr, "%s was trained with a different architecture.\n"
                    "Set these keys in the config (or use the matching profile in configs/):\n", what);
#define D(field, key, val) if (f->field != c->field) fprintf(stderr, "    %s: %s\n", key, val)
    char buf[32];
#define DI(field, key) do { snprintf(buf, sizeof buf, "%d", f->field); D(field, key, buf); } while (0)
    D(xnor, "xnor_net", f->xnor ? "True" : "False");
    D(fp_ends, "full_precision_first_last", f->fp_ends ? "True" : "False");
    D(policy_fc, "policy_head", f->policy_fc ? "fc" : "conv");
    DI(blocks, "num_blocks");
    DI(filters, "num_filters");
    D(res_bn, "resnet_batchnorm", f->res_bn ? "True" : "False");
    DI(res_k, "resnet_kernel_size");
    DI(vc, "value_conv_output_channels");
    DI(vmid, "value_linear_mid");
    DI(pk, f->policy_fc ? "policy_fc_conv_kernel_size" : "policy_conv_kernel_size");
    DI(pc, "policy_conv_output_channels");
#undef D
#undef DI
}

void arch_describe(const Arch *a, char *out, size_t n) {
    snprintf(out, n, "%dx%d, xnor=%s%s, policy_head=%s (kernel %d)%s", a->blocks, a->filters,
             a->xnor ? "True" : "False", a->fp_ends ? " (full-precision first/last)" : "",
             a->policy_fc ? "fc" : "conv", a->pk,
             (a->xnor && !a->res_bn) ? ", no residual batch norm" : "");
}

/* ---- per-thread workspace ------------------------------------------------------------ */
static struct { float *a[MAX_THREADS], *b[MAX_THREADS], *c[MAX_THREADS]; size_t na, nb, nc; } WS;

static void ws_ensure(size_t na, size_t nb, size_t nc) {
    int T = imin(pool_threads(), MAX_THREADS);
    if (na > WS.na || nb > WS.nb || nc > WS.nc) {
        for (int t = 0; t < MAX_THREADS; t++) {
            free(WS.a[t]); free(WS.b[t]); free(WS.c[t]);
            WS.a[t] = WS.b[t] = WS.c[t] = NULL;
        }
        WS.na = na > WS.na ? na : WS.na;
        WS.nb = nb > WS.nb ? nb : WS.nb;
        WS.nc = nc > WS.nc ? nc : WS.nc;
    }
    for (int t = 0; t < T; t++) {
        if (!WS.a[t]) WS.a[t] = falloc(WS.na);
        if (!WS.b[t] && WS.nb) WS.b[t] = falloc(WS.nb);
        if (!WS.c[t] && WS.nc) WS.c[t] = falloc(WS.nc);
    }
}

/* ---- construction -------------------------------------------------------------- */
static Param *add_param(Net *n, const char *name, size_t count, int trainable) {
    if (n->np >= (int)(sizeof n->params / sizeof n->params[0])) die("too many parameters");
    Param *p = &n->params[n->np++];
    snprintf(p->name, sizeof p->name, "%s", name);
    p->n = count;
    p->trainable = trainable;
    p->data = falloc(count);
    if (n->training_buffers && trainable) {
        p->grad = falloc(count);
        p->m = falloc(count);
        p->v = falloc(count);
    }
    return p;
}

static void make_lin(Net *n, Lin *L, const char *prefix, int in, int out, int k, int linear,
                     int binary, int bias) {
    char name[96];
    L->in = in; L->out = out; L->k = k; L->linear = linear; L->binary = binary; L->has_bias = bias;
    L->fan = in * k * k;
    snprintf(name, sizeof name, binary ? "%s.fp_weights" : "%s.weight", prefix);
    L->w = add_param(n, name, (size_t)out * L->fan, 1);
    L->b = NULL;
    if (bias) {
        snprintf(name, sizeof name, binary ? (linear ? "%s.linear.bias" : "%s.conv.bias") : "%s.bias", prefix);
        L->b = add_param(n, name, out, 1);
    }
    L->wb = falloc((size_t)out * L->fan);
    /* transposed weights: needed by linear layers, and by convolutions only for training */
    L->wt = (linear || n->training_buffers) ? falloc((size_t)out * L->fan) : NULL;
    L->alpha = falloc(out);
    L->gwb = n->training_buffers ? falloc((size_t)out * L->fan) : NULL;
}

static void make_bn(Net *n, BN *bn, const char *prefix, int c, float eps) {
    char name[96];
    bn->c = c;
    bn->eps = eps;
    snprintf(name, sizeof name, "%s.weight", prefix);       bn->g = add_param(n, name, c, 1);
    snprintf(name, sizeof name, "%s.bias", prefix);         bn->b = add_param(n, name, c, 1);
    snprintf(name, sizeof name, "%s.running_mean", prefix); bn->rm = add_param(n, name, c, 0);
    snprintf(name, sizeof name, "%s.running_var", prefix);  bn->rv = add_param(n, name, c, 0);
    for (int i = 0; i < c; i++) bn->g->data[i] = 1.0f, bn->rv->data[i] = 1.0f;
    bn->mean = falloc(c);
    bn->invstd = falloc(c);
    bn->s = falloc(c);
    bn->t = falloc(c);
}

Net *net_create(const Arch *a, int maxB, int training) {
    arch_check(a);
    Net *n = xcalloc(1, sizeof *n);
    n->a = *a;
    n->maxB = maxB;
    n->training_buffers = training;
    n->use_res_bn = a->res_bn || !a->xnor;
    int F = a->filters, X = a->xnor;
    float bn_eps = X ? 1e-4f : 1e-5f;
    char pre[96];
    make_lin(n, &n->stem, "conv", a->planes, F, a->stem_k, 0, X && !a->fp_ends, 1);
    make_bn(n, &n->stem_bn, "bn", F, bn_eps);
    n->c1 = xcalloc(imax(a->blocks, 1), sizeof(Lin));
    n->c2 = xcalloc(imax(a->blocks, 1), sizeof(Lin));
    n->bn1 = xcalloc(imax(a->blocks, 1), sizeof(BN));
    n->bn2 = xcalloc(imax(a->blocks, 1), sizeof(BN));
    for (int i = 0; i < a->blocks; i++) {   /* registration order of resnet.py: conv1, conv2, bn1, bn2 */
        snprintf(pre, sizeof pre, "residualBlocks.%d.conv1", i);
        make_lin(n, &n->c1[i], pre, F, F, a->res_k, 0, X, 0);
        snprintf(pre, sizeof pre, "residualBlocks.%d.conv2", i);
        make_lin(n, &n->c2[i], pre, F, F, a->res_k, 0, X, 1);
        if (n->use_res_bn) {
            snprintf(pre, sizeof pre, "residualBlocks.%d.bn1", i);
            make_bn(n, &n->bn1[i], pre, F, 1e-5f);
            snprintf(pre, sizeof pre, "residualBlocks.%d.bn2", i);
            make_bn(n, &n->bn2[i], pre, F, 1e-5f);
        }
    }
    make_lin(n, &n->vconv, "valueHead.conv", F, a->vc, 1, 0, X, 1);
    make_bn(n, &n->vbn, "valueHead.bn", a->vc, bn_eps);
    make_lin(n, &n->vfc1, "valueHead.fc1", a->vc * 64, a->vmid, 1, 1, X, 0);
    make_lin(n, &n->vfc2, "valueHead.fc2", a->vmid, a->vout, 1, 1, X, 0);
    if (!a->policy_fc) {
        make_lin(n, &n->pconv, "policyHead.conv", F, NUM_MOVE_PLANES, a->pk, 0, X && !a->fp_ends, 1);
    } else {
        make_lin(n, &n->pconv, "policyHead.conv", F, a->pc, 1, 0, X, 1);
        make_bn(n, &n->pbn, "policyHead.bn", a->pc, 1e-4f);
        make_lin(n, &n->pfc, "policyHead.fc", a->pc * 64, a->plin, 1, 1, X, !X);
    }

    size_t N = (size_t)maxB * 64;
    int maxC = imax(imax(F, a->vc), a->policy_fc ? a->pc : 1);
    n->in = falloc(a->planes * N);
    n->x0 = falloc(a->planes * N);
    n->z0 = falloc(F * N);
    n->h0 = falloc(F * N);
    n->bc1 = xcalloc(imax(a->blocks, 1), sizeof(float *));
    n->br1 = xcalloc(imax(a->blocks, 1), sizeof(float *));
    n->bc2 = xcalloc(imax(a->blocks, 1), sizeof(float *));
    n->bh = xcalloc(imax(a->blocks, 1), sizeof(float *));
    for (int i = 0; i < a->blocks; i++) {
        n->bc1[i] = falloc(F * N);
        n->br1[i] = falloc(F * N);
        n->bc2[i] = falloc(F * N);
        n->bh[i] = falloc(F * N);
    }
    n->vz = falloc(a->vc * N);
    n->vr = falloc(a->vc * N);
    n->vflat = falloc(a->vc * N);
    n->vf1 = falloc((size_t)maxB * a->vmid);
    n->vr1 = falloc((size_t)maxB * a->vmid);
    n->vf2 = falloc((size_t)maxB * a->vout);
    n->value = falloc(maxB);
    if (a->policy_fc) {
        n->pz = falloc(a->pc * N);
        n->pr = falloc(a->pc * N);
        n->pflat = falloc(a->pc * N);
    }
    n->logits = falloc(NUM_MOVE_PLANES * N);
    if (training) {
        n->gvalue = falloc(maxB);
        n->glogits = falloc(NUM_MOVE_PLANES * N);
        n->g1 = falloc(maxC * N);
        n->g2 = falloc(maxC * N);
        n->g3 = falloc(maxC * N);
        size_t g4 = imax(imax(a->vmid, a->vc * 64), imax(a->policy_fc ? a->pc * 64 : 1, a->vout));
        n->g4 = falloc((size_t)maxB * g4 * 3 + 64);
    }
    /* workspace */
    int Jmax = imax(imax(a->planes * a->stem_k * a->stem_k, F * a->res_k * a->res_k),
                    imax(F * a->pk * a->pk, F));
    int outMax = imax(imax(NUM_MOVE_PLANES, F), imax(a->vmid, a->policy_fc ? a->plin : 1));
    int Jback = imax(imax(F * a->res_k * a->res_k, NUM_MOVE_PLANES * a->pk * a->pk), a->vc);
    g_ch = training ? 4 : 1;
    ws_ensure((size_t)Jmax * LDT, training ? imax(CHN * (Jmax + 16), outMax * ROWS) : 0,
              training ? (size_t)Jback * LDT : 0);
    n->dirty = 1;
    return n;
}

Param *net_param(Net *n, const char *name) {
    for (int i = 0; i < n->np; i++)
        if (!strcmp(n->params[i].name, name)) return &n->params[i];
    return NULL;
}

size_t net_trainable_count(const Net *n) {
    size_t c = 0;
    for (int i = 0; i < n->np; i++)
        if (n->params[i].trainable) c += n->params[i].n;
    return c;
}

/* PyTorch's default initialisation (distributions, not the same random numbers):
   XNORConv2d: N(0, 0.05) weights, zero bias; nn.Linear / nn.Conv2d: U(+-1/sqrt(fan_in)). */
static void init_lin(Lin *L, Rng *r) {
    float bound = 1.0f / sqrtf((float)L->fan);
    for (size_t i = 0; i < L->w->n; i++)
        L->w->data[i] = (L->binary && !L->linear) ? (float)(0.05 * rng_normal(r))
                                                  : (float)((2 * rng_uniform(r) - 1) * bound);
    if (L->b)
        for (size_t i = 0; i < L->b->n; i++)
            L->b->data[i] = L->binary ? 0.0f : (float)((2 * rng_uniform(r) - 1) * bound);
}

void net_init_random(Net *n, uint64_t seed) {
    Rng r;
    rng_seed(&r, seed);
    init_lin(&n->stem, &r);
    for (int i = 0; i < n->a.blocks; i++) { init_lin(&n->c1[i], &r); init_lin(&n->c2[i], &r); }
    init_lin(&n->vconv, &r);
    init_lin(&n->vfc1, &r);
    init_lin(&n->vfc2, &r);
    init_lin(&n->pconv, &r);
    if (n->a.policy_fc) init_lin(&n->pfc, &r);
    n->dirty = 1;
}

/* ---- effective weights ------------------------------------------------------------ */
static void prepare_lin(Lin *L, int from_packed) {
    int out = L->out, fan = L->fan, kk = L->k * L->k, in = L->in;
    if (!from_packed) {
        float *W = L->w->data;
        if (L->binary) {
            /* xnor_cnn.py: W -= W.mean(dim=1) (over input channels); W.clamp_(-1, 1) */
            for (int o = 0; o < out; o++) {
                float *row = W + (size_t)o * fan;
                for (int q = 0; q < kk; q++) {
                    /* double accumulation: same signs as PyTorch for weights at the threshold */
                    double s = 0;
                    for (int c = 0; c < in; c++) s += row[c * kk + q];
                    float mean = (float)(s / in);
                    for (int c = 0; c < in; c++) {
                        float v = row[c * kk + q] - mean;
                        row[c * kk + q] = v > 1.0f ? 1.0f : v < -1.0f ? -1.0f : v;
                    }
                }
                double sa = 0;
                for (int j = 0; j < fan; j++) sa += fabsf(row[j]);
                float a = (float)(sa / fan);
                L->alpha[o] = a;
                for (int j = 0; j < fan; j++)
                    L->wb[(size_t)o * fan + j] = row[j] > 0 ? a : row[j] < 0 ? -a : 0.0f;
            }
        } else memcpy(L->wb, W, (size_t)out * fan * sizeof(float));
    }
    if (!L->wt) return;
    if (L->linear || L->k == 1) { transpose(L->wb, out, fan, fan, L->wt, out); return; }
    /* wt[c][(o * k + ky) * k + kx] = wb[o][c][k-1-ky][k-1-kx] */
    int k = L->k;
    for (int c = 0; c < in; c++)
        for (int o = 0; o < out; o++)
            for (int ky = 0; ky < k; ky++)
                for (int kx = 0; kx < k; kx++)
                    L->wt[(size_t)c * out * kk + (o * k + ky) * k + kx] =
                        L->wb[(size_t)o * fan + c * kk + (k - 1 - ky) * k + (k - 1 - kx)];
}

static void prepare_bn(BN *bn) {
    for (int c = 0; c < bn->c; c++) {
        float s = bn->g->data[c] / sqrtf(bn->rv->data[c] + bn->eps);
        bn->s[c] = s;
        bn->t[c] = bn->b->data[c] - bn->rm->data[c] * s;
    }
}

void net_prepare(Net *n) {
    int packed = n->packed;
    ws_ensure(0, 0, 0);
    prepare_lin(&n->stem, packed);
    if (!packed) prepare_bn(&n->stem_bn);
    for (int i = 0; i < n->a.blocks; i++) {
        prepare_lin(&n->c1[i], packed);
        prepare_lin(&n->c2[i], packed);
        if (n->use_res_bn && !packed) { prepare_bn(&n->bn1[i]); prepare_bn(&n->bn2[i]); }
    }
    prepare_lin(&n->vconv, packed);
    if (!packed) prepare_bn(&n->vbn);
    prepare_lin(&n->vfc1, packed);
    prepare_lin(&n->vfc2, packed);
    prepare_lin(&n->pconv, packed);
    if (n->a.policy_fc) {
        if (!packed) prepare_bn(&n->pbn);
        prepare_lin(&n->pfc, packed);
    }
    n->dirty = 0;
}

/* ---- convolution (8x8 boards, "same" padding) --------------------------------------- */
typedef struct {
    Lin *L;
    const float *X, *dY;
    float *Y, *dX, *part, *bpart;
    int N, B;
} Job;

/* tile[(c * k + ky) * k + kx][b * 64 + y * 8 + x] = X[c][b * 64 + (y + ky - p) * 8 + (x + kx - p)] */
static void im2col(int C, int k, const float *X, int N, int n0, int cn, float *tile, int ld) {
    int p = k / 2, nb = cn / 64;
    for (int c = 0; c < C; c++) {
        const float *src = X + (size_t)c * N + n0;
        for (int ky = 0; ky < k; ky++)
            for (int kx = 0; kx < k; kx++) {
                float *row = tile + (size_t)((c * k + ky) * k + kx) * ld;
                int shift = kx - p, x0 = shift < 0 ? -shift : 0, x1 = shift > 0 ? 8 - shift : 8;
                for (int bb = 0; bb < nb; bb++) {
                    const float *s = src + bb * 64;
                    float *d = row + bb * 64;
                    for (int y = 0; y < 8; y++) {
                        int sy = y + ky - p;
                        float *dy = d + y * 8;
                        if (sy < 0 || sy > 7) { memset(dy, 0, 8 * sizeof(float)); continue; }
                        const float *sr = s + sy * 8 + shift;
                        for (int x = 0; x < x0; x++) dy[x] = 0.0f;
                        for (int x = x0; x < x1; x++) dy[x] = sr[x];
                        for (int x = x1; x < 8; x++) dy[x] = 0.0f;
                    }
                }
            }
    }
}

static void conv_fwd_task(void *ctx, int task, int tid) {
    Job *J = ctx;
    Lin *L = J->L;
    int N = J->N, n0 = task * CHN, cn = imin(CHN, N - n0);
    float *Y = J->Y + n0;
    for (int o = 0; o < L->out; o++) {
        float v = L->b ? L->b->data[o] : 0.0f;
        float *y = Y + (size_t)o * N;
        for (int c = 0; c < cn; c++) y[c] = v;
    }
    if (L->k == 1) {
        gemm_acc(L->out, cn, L->in, L->wb, L->fan, J->X + n0, N, Y, N);
    } else {
        float *tile = WS.a[tid];
        im2col(L->in, L->k, J->X, N, n0, cn, tile, LDT);
        gemm_acc(L->out, cn, L->fan, L->wb, L->fan, tile, LDT, Y, N);
    }
}

static void conv_forward(Lin *L, const float *X, float *Y, int N) {
    PROF_BEGIN;
    Job J = {.L = L, .X = X, .Y = Y, .N = N};
    pool_run((N + CHN - 1) / CHN, conv_fwd_task, &J);
    PROF_END(0);
}

static void conv_bwd_task(void *ctx, int task, int tid) {
    Job *J = ctx;
    Lin *L = J->L;
    int N = J->N, n0 = task * CHN, cn = imin(CHN, N - n0), out = L->out, fan = L->fan;
    const float *dY = J->dY + n0;
    float *part = J->part + (size_t)task * out * fan;
    memset(part, 0, (size_t)out * fan * sizeof(float));
    if (L->b) {
        float *bp = J->bpart + (size_t)task * out;
        for (int o = 0; o < out; o++) {
            float s = 0;
            const float *d = dY + (size_t)o * N;
            for (int c = 0; c < cn; c++) s += d[c];
            bp[o] = s;
        }
    }
    /* part = dW^T [fan][out] = col [fan][cn] * dY^T [cn][out] */
    float *dYT = WS.b[tid];
    transpose(dY, out, cn, N, dYT, out);
    if (L->k == 1) {
        gemm_acc(fan, out, cn, J->X + n0, N, dYT, out, part, out);
    } else {
        float *tile = WS.a[tid];
        im2col(L->in, L->k, J->X, N, n0, cn, tile, LDT);
        gemm_acc(fan, out, cn, tile, LDT, dYT, out, part, out);
    }
    if (J->dX) {
        /* dX = convolution of dY with the 180-degree rotated weights (wt = [in][out*k*k]) */
        if (L->k == 1) {
            gemm_acc(L->in, cn, out, L->wt, out, dY, N, J->dX + n0, N);
        } else {
            float *tile = WS.c[tid];
            im2col(out, L->k, J->dY, N, n0, cn, tile, LDT);
            gemm_acc(L->in, cn, out * L->k * L->k, L->wt, out * L->k * L->k, tile, LDT, J->dX + n0, N);
        }
    }
}

/* accumulates dL/dW into L->gwb, dL/db into L->b->grad and (if dX) dL/dX into dX */
static float *g_part, *g_bpart;
static size_t g_part_n, g_bpart_n;

static void ensure_parts(size_t need, size_t bneed) {
    if (need > g_part_n) { free(g_part); g_part = falloc(need); g_part_n = need; }
    if (bneed > g_bpart_n) { free(g_bpart); g_bpart = falloc(bneed); g_bpart_n = bneed; }
}

typedef struct { Lin *L; int tasks, transposed; } RedJob;

/* gwb[o][j] += sum over tasks of part (conv parts are stored transposed [j][o]) */
static void reduce_task(void *ctx, int task, int tid) {
    RedJob *R = ctx;
    Lin *L = R->L;
    int out = L->out, fan = L->fan, per = (out + 15) / 16, o0 = task * per, o1 = imin(out, o0 + per);
    size_t W = (size_t)out * fan;
    for (int t = 0; t < R->tasks; t++) {
        const float *p = g_part + (size_t)t * W;
        for (int o = o0; o < o1; o++) {
            float *g = L->gwb + (size_t)o * fan;
            if (R->transposed) for (int j = 0; j < fan; j++) g[j] += p[(size_t)j * out + o];
            else for (int j = 0; j < fan; j++) g[j] += p[(size_t)o * fan + j];
        }
    }
}

static void reduce_parts(Lin *L, int tasks, int transposed) {
    RedJob R = {L, tasks, transposed};
    pool_run(imin(16, L->out), reduce_task, &R);
    if (L->b)
        for (int t = 0; t < tasks; t++) {
            const float *bp = g_bpart + (size_t)t * L->out;
            for (int o = 0; o < L->out; o++) L->b->grad[o] += bp[o];
        }
}

static void conv_backward(Lin *L, const float *X, const float *dY, float *dX, int N) {
    int tasks = (N + CHN - 1) / CHN;
    ensure_parts((size_t)tasks * L->out * L->fan, (size_t)tasks * L->out);
    PROF_BEGIN;
    Job J = {.L = L, .X = X, .dY = dY, .dX = dX, .N = N, .part = g_part, .bpart = g_bpart};
    pool_run(tasks, conv_bwd_task, &J);
    reduce_parts(L, tasks, 1);
    PROF_END(1);
}

/* ---- linear layers: X [B][in] -> Y [B][out] --------------------------------------- */
static void lin_fwd_task(void *ctx, int task, int tid) {
    Job *J = ctx;
    Lin *L = J->L;
    int r0 = task * ROWS, rows = imin(ROWS, J->B - r0);
    float *Y = J->Y + (size_t)r0 * L->out;
    for (int r = 0; r < rows; r++)
        for (int o = 0; o < L->out; o++) Y[(size_t)r * L->out + o] = L->b ? L->b->data[o] : 0.0f;
    gemm_acc(rows, L->out, L->in, J->X + (size_t)r0 * L->in, L->in, L->wt, L->out, Y, L->out);
}

static void linear_forward(Lin *L, const float *X, float *Y, int B) {
    PROF_BEGIN;
    Job J = {.L = L, .X = X, .Y = Y, .B = B};
    pool_run((B + ROWS - 1) / ROWS, lin_fwd_task, &J);
    PROF_END(3);
}

static void lin_bwd_task(void *ctx, int task, int tid) {
    Job *J = ctx;
    Lin *L = J->L;
    int r0 = task * ROWS, rows = imin(ROWS, J->B - r0), out = L->out, in = L->in;
    const float *dY = J->dY + (size_t)r0 * out;
    float *part = J->part + (size_t)task * out * in;
    memset(part, 0, (size_t)out * in * sizeof(float));
    if (L->b) {
        float *bp = J->bpart + (size_t)task * out;
        for (int o = 0; o < out; o++) {
            float s = 0;
            for (int r = 0; r < rows; r++) s += dY[(size_t)r * out + o];
            bp[o] = s;
        }
    }
    float *dYT = WS.b[tid];
    transpose(dY, rows, out, out, dYT, rows);
    gemm_acc(out, in, rows, dYT, rows, J->X + (size_t)r0 * in, in, part, in);
    if (J->dX) gemm_acc(rows, in, out, dY, out, L->wb, in, J->dX + (size_t)r0 * in, in);
}

static void linear_backward(Lin *L, const float *X, const float *dY, float *dX, int B) {
    int tasks = (B + ROWS - 1) / ROWS;
    ensure_parts((size_t)tasks * L->out * L->fan, (size_t)tasks * L->out);
    PROF_BEGIN;
    Job J = {.L = L, .X = X, .dY = dY, .dX = dX, .B = B, .part = g_part, .bpart = g_bpart};
    pool_run(tasks, lin_bwd_task, &J);
    reduce_parts(L, tasks, 0);
    PROF_END(3);
}

/* ---- batch norm ----------------------------------------------------------------- */
typedef struct { BN *bn; const float *X, *dY; float *Y, *dX; int N, train; } BNJob;

static void bn_fwd_task(void *ctx, int c, int tid) {
    BNJob *J = ctx;
    BN *bn = J->bn;
    int N = J->N;
    const float *x = J->X + (size_t)c * N;
    float *y = J->Y + (size_t)c * N;
    if (!J->train) {
        float s = bn->s[c], t = bn->t[c];
        for (int i = 0; i < N; i++) y[i] = x[i] * s + t;
        return;
    }
    double sum = 0, sq = 0;
    for (int i = 0; i < N; i++) sum += x[i];
    double mean = sum / N;
    for (int i = 0; i < N; i++) { double d = x[i] - mean; sq += d * d; }
    double var = sq / N;
    float invstd = (float)(1.0 / sqrt(var + bn->eps)), m = (float)mean;
    bn->mean[c] = m;
    bn->invstd[c] = invstd;
    float g = bn->g->data[c] * invstd, b = bn->b->data[c];
    for (int i = 0; i < N; i++) y[i] = (x[i] - m) * g + b;
    /* PyTorch: momentum 0.1, running_var uses the unbiased variance */
    bn->rm->data[c] = 0.9f * bn->rm->data[c] + 0.1f * m;
    bn->rv->data[c] = 0.9f * bn->rv->data[c] + 0.1f * (float)(var * N / (N > 1 ? N - 1 : 1));
}

static void bn_forward(BN *bn, const float *X, float *Y, int N, int train) {
    PROF_BEGIN;
    BNJob J = {.bn = bn, .X = X, .Y = Y, .N = N, .train = train};
    pool_run(bn->c, bn_fwd_task, &J);
    PROF_END(2);
}

static void bn_bwd_task(void *ctx, int c, int tid) {
    BNJob *J = ctx;
    BN *bn = J->bn;
    int N = J->N;
    const float *x = J->X + (size_t)c * N, *dy = J->dY + (size_t)c * N;
    float *dx = J->dX + (size_t)c * N;
    float m = bn->mean[c], is = bn->invstd[c];
    double sdy = 0, sdyx = 0;
    for (int i = 0; i < N; i++) { sdy += dy[i]; sdyx += dy[i] * (x[i] - m) * is; }
    bn->g->grad[c] += (float)sdyx;
    bn->b->grad[c] += (float)sdy;
    float k = bn->g->data[c] * is / N, fs = (float)sdy, fx = (float)sdyx;
    for (int i = 0; i < N; i++) dx[i] = k * (N * dy[i] - fs - (x[i] - m) * is * fx);
}

static void bn_backward(BN *bn, const float *X, const float *dY, float *dX, int N) {
    PROF_BEGIN;
    BNJob J = {.bn = bn, .X = X, .dY = dY, .dX = dX, .N = N};
    pool_run(bn->c, bn_bwd_task, &J);
    PROF_END(2);
}

static void relu(float *x, size_t n) {
    PROF_BEGIN;
    for (size_t i = 0; i < n; i++) x[i] = x[i] > 0 ? x[i] : 0.0f;
    PROF_END(4);
}

static void relu_mask(float *g, const float *y, size_t n) {
    PROF_BEGIN;
    for (size_t i = 0; i < n; i++) if (!(y[i] > 0)) g[i] = 0.0f;
    PROF_END(4);
}

/* [C][B*64] <-> [B][C*64] (PyTorch's reshape(B, C*64) of a B x C x 8 x 8 tensor) */
static void flatten(const float *src, float *dst, int C, int B) {
    for (int c = 0; c < C; c++)
        for (int b = 0; b < B; b++)
            memcpy(dst + ((size_t)b * C + c) * 64, src + ((size_t)c * B + b) * 64, 64 * sizeof(float));
}

static void unflatten(const float *src, float *dst, int C, int B) {
    for (int c = 0; c < C; c++)
        for (int b = 0; b < B; b++)
            memcpy(dst + ((size_t)c * B + b) * 64, src + ((size_t)b * C + c) * 64, 64 * sizeof(float));
}

/* ---- forward / backward ------------------------------------------------------------- */
void net_forward(Net *n, int B, int train) {
    if (B > n->maxB) die("batch %d larger than the network's buffers (%d)", B, n->maxB);
    if (n->dirty) net_prepare(n);
    g_ch = n->training_buffers ? 4 : 1;
    ws_ensure(0, 0, 0);                  /* buffers for threads started after net_create */
    const Arch *a = &n->a;
    int N = B * 64, F = a->filters;
    size_t FN = (size_t)F * N;
    n->N = N;
    size_t tot = (size_t)a->planes * N;
    if (a->xnor) for (size_t i = 0; i < tot; i++) n->x0[i] = n->in[i] * 2.0f - 1.0f;
    else memcpy(n->x0, n->in, tot * sizeof(float));

    conv_forward(&n->stem, n->x0, n->z0, N);
    bn_forward(&n->stem_bn, n->z0, n->h0, N, train);
    relu(n->h0, FN);
    float *cur = n->h0;
    for (int i = 0; i < a->blocks; i++) {
        conv_forward(&n->c1[i], cur, n->bc1[i], N);
        if (n->use_res_bn) bn_forward(&n->bn1[i], n->bc1[i], n->br1[i], N, train);
        else memcpy(n->br1[i], n->bc1[i], FN * sizeof(float));
        relu(n->br1[i], FN);
        conv_forward(&n->c2[i], n->br1[i], n->bc2[i], N);
        if (n->use_res_bn) bn_forward(&n->bn2[i], n->bc2[i], n->bh[i], N, train);
        else memcpy(n->bh[i], n->bc2[i], FN * sizeof(float));
        for (size_t j = 0; j < FN; j++) n->bh[i][j] += cur[j];
        relu(n->bh[i], FN);
        cur = n->bh[i];
    }
    /* value head */
    conv_forward(&n->vconv, cur, n->vz, N);
    bn_forward(&n->vbn, n->vz, n->vr, N, train);
    relu(n->vr, (size_t)a->vc * N);
    flatten(n->vr, n->vflat, a->vc, B);
    linear_forward(&n->vfc1, n->vflat, n->vf1, B);
    memcpy(n->vr1, n->vf1, (size_t)B * a->vmid * sizeof(float));
    relu(n->vr1, (size_t)B * a->vmid);
    linear_forward(&n->vfc2, n->vr1, n->vf2, B);
    for (int b = 0; b < B; b++) n->value[b] = tanhf(n->vf2[(size_t)b * a->vout]);
    /* policy head */
    if (!a->policy_fc) {
        conv_forward(&n->pconv, cur, n->logits, N);
    } else {
        conv_forward(&n->pconv, cur, n->pz, N);
        bn_forward(&n->pbn, n->pz, n->pr, N, train);
        relu(n->pr, (size_t)a->pc * N);
        flatten(n->pr, n->pflat, a->pc, B);
        linear_forward(&n->pfc, n->pflat, n->logits, B);
    }
}

float *net_logit_ptr(Net *n, int b, int idx) {
    if (n->a.policy_fc) return n->logits + (size_t)b * n->a.plin + idx;
    return n->logits + (size_t)(idx >> 6) * n->N + b * 64 + (idx & 63);
}

float net_logit(const Net *n, int b, int idx) {
    if (n->a.policy_fc) return n->logits[(size_t)b * n->a.plin + idx];
    return n->logits[(size_t)(idx >> 6) * n->N + b * 64 + (idx & 63)];
}

/* xnor_cnn.py update_gradient(): gradient of the effective weights -> fp weights */
static void lin_grad_to_param(Lin *L) {
    int out = L->out, fan = L->fan;
    if (!L->binary) {
        for (size_t i = 0; i < (size_t)out * fan; i++) L->w->grad[i] += L->gwb[i];
        return;
    }
    float factor = fan * (1.0f - 1.0f / L->in);
    for (int o = 0; o < out; o++) {
        const float *g = L->gwb + (size_t)o * fan, *wb = L->wb + (size_t)o * fan;
        const float *w = L->w->data + (size_t)o * fan;
        float *dw = L->w->grad + (size_t)o * fan;
        float mg = 0;
        for (int j = 0; j < fan; j++) mg += (wb[j] > 0 ? g[j] : wb[j] < 0 ? -g[j] : 0.0f);
        mg /= fan;
        float a = L->alpha[o];
        for (int j = 0; j < fan; j++) {
            float proxy = (w[j] != 0 && fabsf(w[j]) <= 1.0f) ? 1.0f : 0.0f;
            float sgn = wb[j] > 0 ? 1.0f : wb[j] < 0 ? -1.0f : 0.0f;
            dw[j] += (g[j] * a * proxy + sgn * mg) * factor;
        }
    }
}

void net_backward(Net *n, int B) {
    g_ch = 4;
    const Arch *a = &n->a;
    int N = B * 64, F = a->filters;
    size_t FN = (size_t)F * N;
    float *g4 = n->g4, *dvf2 = g4, *dvr1 = g4 + (size_t)B * a->vout + 16;
    float *dflat = dvr1 + (size_t)B * imax(a->vmid, 64) + 16;
    float *cur = a->blocks ? n->bh[a->blocks - 1] : n->h0;

    /* value head */
    for (int b = 0; b < B; b++) {
        float v = n->value[b];
        dvf2[(size_t)b * a->vout] = n->gvalue[b] * (1.0f - v * v);
    }
    memset(dvr1, 0, (size_t)B * a->vmid * sizeof(float));
    linear_backward(&n->vfc2, n->vr1, dvf2, dvr1, B);
    relu_mask(dvr1, n->vr1, (size_t)B * a->vmid);
    memset(dflat, 0, (size_t)B * a->vc * 64 * sizeof(float));
    linear_backward(&n->vfc1, n->vflat, dvr1, dflat, B);
    unflatten(dflat, n->g2, a->vc, B);
    relu_mask(n->g2, n->vr, (size_t)a->vc * N);
    bn_backward(&n->vbn, n->vz, n->g2, n->g3, N);
    memset(n->g1, 0, FN * sizeof(float));
    conv_backward(&n->vconv, cur, n->g3, n->g1, N);

    /* policy head */
    if (!a->policy_fc) {
        conv_backward(&n->pconv, cur, n->glogits, n->g1, N);
    } else {
        memset(dflat, 0, (size_t)B * a->pc * 64 * sizeof(float));
        linear_backward(&n->pfc, n->pflat, n->glogits, dflat, B);
        unflatten(dflat, n->g2, a->pc, B);
        relu_mask(n->g2, n->pr, (size_t)a->pc * N);
        bn_backward(&n->pbn, n->pz, n->g2, n->g3, N);
        conv_backward(&n->pconv, cur, n->g3, n->g1, N);
    }

    /* residual blocks, last to first; g1 = dL/d(block output) */
    for (int i = a->blocks - 1; i >= 0; i--) {
        const float *in = i ? n->bh[i - 1] : n->h0;
        relu_mask(n->g1, n->bh[i], FN);                       /* g1 = dL/d(sum) = dL/d(residual) */
        if (n->use_res_bn) bn_backward(&n->bn2[i], n->bc2[i], n->g1, n->g2, N);
        else memcpy(n->g2, n->g1, FN * sizeof(float));
        memset(n->g3, 0, FN * sizeof(float));
        conv_backward(&n->c2[i], n->br1[i], n->g2, n->g3, N);
        relu_mask(n->g3, n->br1[i], FN);
        if (n->use_res_bn) bn_backward(&n->bn1[i], n->bc1[i], n->g3, n->g2, N);
        else memcpy(n->g2, n->g3, FN * sizeof(float));
        conv_backward(&n->c1[i], in, n->g2, n->g1, N);         /* adds to the residual path */
    }
    /* stem */
    relu_mask(n->g1, n->h0, FN);
    bn_backward(&n->stem_bn, n->z0, n->g1, n->g2, N);
    conv_backward(&n->stem, n->x0, n->g2, NULL, N);

    PROF_BEGIN;
    lin_grad_to_param(&n->stem);
    for (int i = 0; i < a->blocks; i++) { lin_grad_to_param(&n->c1[i]); lin_grad_to_param(&n->c2[i]); }
    lin_grad_to_param(&n->vconv);
    lin_grad_to_param(&n->vfc1);
    lin_grad_to_param(&n->vfc2);
    lin_grad_to_param(&n->pconv);
    if (a->policy_fc) lin_grad_to_param(&n->pfc);
    PROF_END(5);
}

static void zero_lin(Lin *L) { memset(L->gwb, 0, (size_t)L->out * L->fan * sizeof(float)); }

void net_zero_grad(Net *n) {
    for (int i = 0; i < n->np; i++)
        if (n->params[i].grad) memset(n->params[i].grad, 0, n->params[i].n * sizeof(float));
    zero_lin(&n->stem);
    for (int i = 0; i < n->a.blocks; i++) { zero_lin(&n->c1[i]); zero_lin(&n->c2[i]); }
    zero_lin(&n->vconv);
    zero_lin(&n->vfc1);
    zero_lin(&n->vfc2);
    zero_lin(&n->pconv);
    if (n->a.policy_fc) zero_lin(&n->pfc);
}

/* torch.optim.Adam (betas 0.9/0.999, eps 1e-8, no weight decay) */
void net_adam_step(Net *n, float lr, long t) {
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    PROF_BEGIN;
    double bc1 = 1 - pow(b1, (double)t), bc2s = sqrt(1 - pow(b2, (double)t));
    float step = (float)(lr / bc1);
    for (int i = 0; i < n->np; i++) {
        Param *p = &n->params[i];
        if (!p->trainable) continue;
        for (size_t j = 0; j < p->n; j++) {
            float g = p->grad[j];
            p->m[j] = 0.9f * p->m[j] + 0.1f * g;
            p->v[j] = 0.999f * p->v[j] + 0.001f * g * g;
            float denom = sqrtf(p->v[j]) / (float)bc2s + (float)eps;
            p->data[j] -= step * p->m[j] / denom;
        }
    }
    n->dirty = 1;
    PROF_END(6);
}
