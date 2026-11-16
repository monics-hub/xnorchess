/*
 * The AlphaZero-style network of alpha_net.py / resnet.py / xnor_cnn.py in C,
 * with training (backpropagation, XNOR-Net gradient rule, batch norm, Adam).
 *
 * Every size comes from the config (same keys as Python). Activations are kept
 * channel-major for the whole batch: tensor[channel][board * 64 + square], so
 * every convolution is one matrix multiplication (im2col + gemm).
 *
 * Binary layers (XNORConv2d / XNORLinear), exactly as in xnor_cnn.py:
 *   forward : W <- W - mean over input channels; clamp W to [-1, 1];
 *             alpha[o] = mean |W[o]|; effective weight = sign(W) * alpha[o]
 *   backward: g = dL/d(effective weight);
 *             dW = (g * alpha * [W != 0, |W| <= 1] + sign * mean_row(sign * g))
 *                  * fan_in * (1 - 1 / in_channels)
 */
#ifndef XC_NET_H
#define XC_NET_H

#include <stddef.h>
#include <stdint.h>

#define ARCH_FIELDS 20

typedef struct {
    int xnor, fp_ends, policy_fc, blocks, filters, planes, stem_k, res_k, res_bn;
    int vk, vc, vmid, vout, pk, pc, plin;
} Arch;

typedef struct {
    char name[96];
    float *data, *grad, *m, *v;
    size_t n;
    int trainable;        /* 1: optimised by Adam; 0: buffer (batch norm running stats) */
} Param;

typedef struct {
    int in, out, k, binary, linear, has_bias, fan;
    Param *w, *b;
    float *wb;            /* effective weights [out][fan] used in forward */
    float *wt;            /* transposed effective weights [fan][out] */
    float *alpha;         /* binary: per output channel scale */
    float *gwb;           /* gradient w.r.t. effective weights */
} Lin;

typedef struct {
    int c;
    float eps;
    Param *g, *b, *rm, *rv;
    float *mean, *invstd; /* batch statistics of the last training forward */
    float *s, *t;         /* folded y = x * s + t (eval mode) */
} BN;

typedef struct {
    Arch a;
    int use_res_bn, training_buffers, maxB;
    int packed;           /* effective weights loaded from a packed file (no fp weights) */
    Param params[128];
    int np;
    Lin stem, *c1, *c2, vconv, vfc1, vfc2, pconv, pfc;
    BN stem_bn, *bn1, *bn2, vbn, pbn;
    /* activations, channel-major [C][N] with N = B * 64 */
    float *in;            /* caller fills 0/1 planes here: in[p * N + b * 64 + sq] */
    float *x0, *z0, *h0, **bc1, **br1, **bc2, **bh;
    float *vz, *vr, *vflat, *vf1, *vr1, *vf2, *value;
    float *pz, *pr, *pflat, *logits;
    /* gradients */
    float *gvalue, *glogits, *g1, *g2, *g3, *g4;
    int dirty;            /* parameters changed since effective weights were computed */
    int N;                /* columns of the last forward */
} Net;

/* architecture */
void arch_from_config(Arch *a);
void arch_check(const Arch *a);
void arch_to_header(const Arch *a, uint16_t h[ARCH_FIELDS]);
int arch_from_header(Arch *a, const uint16_t h[ARCH_FIELDS]);
int arch_equal(const Arch *x, const Arch *y);
void arch_print_mismatch(const Arch *file, const Arch *cfg, const char *what);
void arch_describe(const Arch *a, char *out, size_t n);

/* lifecycle */
Net *net_create(const Arch *a, int maxB, int training);
void net_init_random(Net *n, uint64_t seed);
Param *net_param(Net *n, const char *name);
size_t net_trainable_count(const Net *n);

/* compute */
void net_prepare(Net *n);                      /* effective weights + folded batch norm */
void net_forward(Net *n, int B, int train);    /* reads n->in, writes n->value, n->logits */
float net_logit(const Net *n, int b, int idx);
float *net_logit_ptr(Net *n, int b, int idx);
void net_backward(Net *n, int B);              /* reads n->gvalue, n->glogits (same layout as logits) */
void net_zero_grad(Net *n);
void net_adam_step(Net *n, float lr, long t);  /* t = 1-based step number */

extern double net_prof[8];
extern const char *net_prof_names[8];

/* files (netio.c) */
int net_save_ckpt(Net *n, const char *path, int epoch, long batch_in_epoch, long step);
Net *net_load_any(const char *path, int maxB, int training, int *epoch, long *batch_in_epoch, long *step);
int file_is_ckpt(const char *path);
size_t net_pack(Net *n, uint8_t **out, int print_table);   /* export_weights.py format */
Net *net_from_packed(const uint8_t *data, size_t size, int maxB);

#endif
