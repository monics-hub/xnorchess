/*
 * Network files.
 *
 * Training checkpoint (.ckpt, written by `xnorc train`):
 *     "XNCK" u32 version | u16 arch[20] | i32 epoch | i64 batch_in_epoch | i64 step
 *     u32 count, then per tensor: u16 name length, name (PyTorch state_dict name),
 *     u64 values, u8 has_adam, f32 data[values] (+ f32 adam_m[values], adam_v[values])
 *
 * Packed weights (.packed.bin, written by `xnorc export` AND by export_weights.py):
 *     "XNC1" | u16 arch[20] | layers in network order, exactly as export_weights.py:
 *     binary layer: f16 alpha[out] | sign bits (1 = +alpha, MSB first) | f16 bias[out]
 *     full precision: f16 scale[out] | int8 weights | f16 bias[out]
 *     batch norm folded to y = x * s + t: f16 s[c] | f16 t[c]
 */
#include "common.h"
#include "net.h"

#include <math.h>

static const char CKPT_MAGIC[4] = {'X', 'N', 'C', 'K'};
static const char PACK_MAGIC[4] = {'X', 'N', 'C', '1'};

static void wr(FILE *f, const void *p, size_t n) {
    if (n && fwrite(p, 1, n, f) != n) die("write failed (disk full?)");
}

static int rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n ? 0 : -1; }

int net_save_ckpt(Net *n, const char *path, int epoch, long batch_in_epoch, long step) {
    char dir[XC_PATH_MAX], tmp[XC_PATH_MAX + 8];
    path_dirname(dir, sizeof dir, path);
    mkdirs(dir);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) die("cannot write %s", tmp);
    uint32_t version = 1, count = (uint32_t)n->np;
    uint16_t h[ARCH_FIELDS];
    arch_to_header(&n->a, h);
    int32_t e = epoch;
    int64_t bi = batch_in_epoch, st = step;
    wr(f, CKPT_MAGIC, 4);
    wr(f, &version, 4);
    wr(f, h, sizeof h);
    wr(f, &e, 4);
    wr(f, &bi, 8);
    wr(f, &st, 8);
    wr(f, &count, 4);
    for (int i = 0; i < n->np; i++) {
        Param *p = &n->params[i];
        uint16_t len = (uint16_t)strlen(p->name);
        uint64_t cnt = p->n;
        uint8_t adam = p->m != NULL;
        wr(f, &len, 2);
        wr(f, p->name, len);
        wr(f, &cnt, 8);
        wr(f, &adam, 1);
        wr(f, p->data, cnt * sizeof(float));
        if (adam) { wr(f, p->m, cnt * sizeof(float)); wr(f, p->v, cnt * sizeof(float)); }
    }
    if (fclose(f)) die("write failed: %s", tmp);
    if (rename(tmp, path)) die("cannot rename %s", tmp);
    return 0;
}

int file_is_ckpt(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char m[4] = {0};
    int ok = fread(m, 1, 4, f) == 4 && !memcmp(m, CKPT_MAGIC, 4);
    fclose(f);
    return ok;
}

static Net *load_ckpt(const char *path, int maxB, int training, int *epoch, long *bie, long *step) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open %s", path);
    char magic[4];
    uint32_t version, count;
    uint16_t h[ARCH_FIELDS];
    int32_t e;
    int64_t bi, st;
    if (rd(f, magic, 4) || memcmp(magic, CKPT_MAGIC, 4) || rd(f, &version, 4) || version != 1 ||
        rd(f, h, sizeof h) || rd(f, &e, 4) || rd(f, &bi, 8) || rd(f, &st, 8) || rd(f, &count, 4))
        die("%s is not an xnorchess C checkpoint", path);
    Arch a;
    if (arch_from_header(&a, h)) die("%s: unknown architecture header", path);
    Net *n = net_create(&a, maxB, training);
    for (uint32_t i = 0; i < count; i++) {
        uint16_t len;
        char name[128];
        uint64_t cnt;
        uint8_t adam;
        if (rd(f, &len, 2) || len >= sizeof name || rd(f, name, len)) die("%s is truncated", path);
        name[len] = 0;
        if (rd(f, &cnt, 8) || rd(f, &adam, 1)) die("%s is truncated", path);
        Param *p = net_param(n, name);
        if (!p || p->n != cnt) die("%s: tensor %s does not fit the architecture", path, name);
        if (rd(f, p->data, cnt * sizeof(float))) die("%s is truncated", path);
        if (adam) {
            float *m = p->m ? p->m : xmalloc(cnt * sizeof(float));
            float *v = p->v ? p->v : xmalloc(cnt * sizeof(float));
            if (rd(f, m, cnt * sizeof(float)) || rd(f, v, cnt * sizeof(float))) die("%s is truncated", path);
            if (!p->m) { free(m); free(v); }
        }
    }
    fclose(f);
    int trainable_total = 0;
    for (int i = 0; i < n->np; i++) trainable_total++;
    if ((int)count < trainable_total)
        die("%s holds %u tensors but this architecture has %d (incomplete checkpoint)", path, count,
            trainable_total);
    if (epoch) *epoch = e;
    if (bie) *bie = (long)bi;
    if (step) *step = (long)st;
    n->dirty = 1;
    return n;
}

static uint8_t *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open %s", path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = xmalloc(sz > 0 ? sz : 1);
    if (sz > 0 && fread(buf, 1, sz, f) != (size_t)sz) die("cannot read %s", path);
    fclose(f);
    *size = (size_t)sz;
    return buf;
}

Net *net_load_any(const char *path, int maxB, int training, int *epoch, long *bie, long *step) {
    if (!file_exists(path)) {
        die("weights not found: %s\n"
            "Train with `c/xnorc train` (see c/README.md), set c_model in the config, or export a\n"
            "Python checkpoint with `./xnor.sh export_weights.py` and point c_model at the .packed.bin", path);
    }
    if (epoch) *epoch = 0;
    if (bie) *bie = 0;
    if (step) *step = 0;
    if (file_is_ckpt(path)) return load_ckpt(path, maxB, training, epoch, bie, step);
    size_t size;
    uint8_t *data = read_file(path, &size);
    if (size >= 4 && !memcmp(data, PACK_MAGIC, 4)) {
        if (training) die("%s holds packed (binarised, float16) weights, which cannot be trained.\n"
                          "Train from a .ckpt instead (tools/pt_to_ckpt.py converts a PyTorch .pt)", path);
        Net *n = net_from_packed(data, size, maxB);
        free(data);
        return n;
    }
    free(data);
    if (str_ends_with(path, ".pt"))
        die("%s is a PyTorch checkpoint. Convert it first:\n"
            "  ./xnor.sh c/tools/pt_to_ckpt.py %s     (training state, for c_model / fine-tuning)\n"
            "  ./xnor.sh export_weights.py --model %s (packed weights, for playing)", path, path, path);
    die("%s: unknown weights format (expected a .ckpt or a .packed.bin)", path);
}

/* ---- packed format ------------------------------------------------------------------- */
typedef struct { uint8_t *p; size_t n, cap; } Buf;

static void put(Buf *b, const void *d, size_t n) {
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 1024;
        b->p = realloc(b->p, b->cap);
        if (!b->p) die("out of memory");
    }
    memcpy(b->p + b->n, d, n);
    b->n += n;
}

static void put_f16(Buf *b, float v) {
    uint16_t h = f32_to_f16(v);
    put(b, &h, 2);
}

static void pack_lin(Buf *b, const Lin *L, const char *name, int print) {
    size_t start = b->n, W = (size_t)L->out * L->fan;
    if (L->binary) {
        for (int o = 0; o < L->out; o++) {
            float s = 0;
            for (int j = 0; j < L->fan; j++) s += fabsf(L->wb[(size_t)o * L->fan + j]);
            put_f16(b, s / L->fan);
        }
        uint8_t byte = 0;
        for (size_t i = 0; i < W; i++) {
            byte = (uint8_t)(byte << 1 | (L->wb[i] >= 0));
            if ((i & 7) == 7) { put(b, &byte, 1); byte = 0; }
        }
        if (W & 7) { byte = (uint8_t)(byte << (8 - (W & 7))); put(b, &byte, 1); }
    } else {
        float *scale = xmalloc(L->out * sizeof(float));
        for (int o = 0; o < L->out; o++) {
            float mx = 0;
            for (int j = 0; j < L->fan; j++) mx = fmaxf(mx, fabsf(L->wb[(size_t)o * L->fan + j]));
            scale[o] = fmaxf(mx, 1e-12f) / 127.0f;
            put_f16(b, scale[o]);
        }
        for (int o = 0; o < L->out; o++)
            for (int j = 0; j < L->fan; j++) {
                float q = nearbyintf(L->wb[(size_t)o * L->fan + j] / scale[o]);
                int8_t v = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
                put(b, &v, 1);
            }
        free(scale);
    }
    if (L->b)
        for (int o = 0; o < L->out; o++) put_f16(b, L->b->data[o]);
    if (print)
        printf("%-42s %-9s %9zu %8zu\n", name, L->binary ? "binary" : "int8", W, b->n - start);
}

static void pack_bn(Buf *b, const BN *bn, const char *name, int print) {
    size_t start = b->n;
    for (int c = 0; c < bn->c; c++) put_f16(b, bn->s[c]);
    for (int c = 0; c < bn->c; c++) put_f16(b, bn->t[c]);
    if (print) printf("%-42s %-9s %9d %8zu\n", name, "batchnorm", 2 * bn->c, b->n - start);
}

size_t net_pack(Net *n, uint8_t **out, int print) {
    if (n->dirty) net_prepare(n);
    Buf b = {0};
    uint16_t h[ARCH_FIELDS];
    arch_to_header(&n->a, h);
    put(&b, PACK_MAGIC, 4);
    put(&b, h, sizeof h);
    if (print) printf("%-42s %-9s %9s %8s\n", "layer", "format", "values", "bytes");
    char name[96];
    pack_lin(&b, &n->stem, "conv", print);
    pack_bn(&b, &n->stem_bn, "bn", print);
    for (int i = 0; i < n->a.blocks; i++) {
        snprintf(name, sizeof name, "residualBlocks.%d.conv1", i); pack_lin(&b, &n->c1[i], name, print);
        snprintf(name, sizeof name, "residualBlocks.%d.conv2", i); pack_lin(&b, &n->c2[i], name, print);
        if (n->use_res_bn) {
            snprintf(name, sizeof name, "residualBlocks.%d.bn1", i); pack_bn(&b, &n->bn1[i], name, print);
            snprintf(name, sizeof name, "residualBlocks.%d.bn2", i); pack_bn(&b, &n->bn2[i], name, print);
        }
    }
    pack_lin(&b, &n->vconv, "valueHead.conv", print);
    pack_bn(&b, &n->vbn, "valueHead.bn", print);
    pack_lin(&b, &n->vfc1, "valueHead.fc1", print);
    pack_lin(&b, &n->vfc2, "valueHead.fc2", print);
    pack_lin(&b, &n->pconv, "policyHead.conv", print);
    if (n->a.policy_fc) {
        pack_bn(&b, &n->pbn, "policyHead.bn", print);
        pack_lin(&b, &n->pfc, "policyHead.fc", print);
    }
    *out = b.p;
    return b.n;
}

typedef struct { const uint8_t *p; size_t n, pos; } Reader;

static const uint8_t *take(Reader *r, size_t n) {
    if (r->pos + n > r->n) die("packed weights are truncated (architecture header does not match the data)");
    const uint8_t *p = r->p + r->pos;
    r->pos += n;
    return p;
}

static float take_f16(Reader *r) {
    uint16_t h;
    memcpy(&h, take(r, 2), 2);
    return f16_to_f32(h);
}

static void unpack_lin(Reader *r, Lin *L) {
    size_t W = (size_t)L->out * L->fan;
    if (L->binary) {
        float *alpha = L->alpha;
        for (int o = 0; o < L->out; o++) alpha[o] = take_f16(r);
        const uint8_t *bits = take(r, (W + 7) / 8);
        for (size_t i = 0; i < W; i++) {
            int bit = bits[i >> 3] >> (7 - (i & 7)) & 1;
            float a = alpha[i / L->fan];
            L->wb[i] = bit ? a : -a;
        }
    } else {
        float *scale = xmalloc(L->out * sizeof(float));
        for (int o = 0; o < L->out; o++) scale[o] = take_f16(r);
        const int8_t *q = (const int8_t *)take(r, W);
        for (size_t i = 0; i < W; i++) L->wb[i] = q[i] * scale[i / L->fan];
        free(scale);
    }
    if (L->b)
        for (int o = 0; o < L->out; o++) L->b->data[o] = take_f16(r);
    free(L->w->data);           /* no fp weights for a packed network: alias the effective ones */
    L->w->data = L->wb;
}

static void unpack_bn(Reader *r, BN *bn) {
    for (int c = 0; c < bn->c; c++) bn->s[c] = take_f16(r);
    for (int c = 0; c < bn->c; c++) bn->t[c] = take_f16(r);
}

Net *net_from_packed(const uint8_t *data, size_t size, int maxB) {
    Reader r = {data, size, 0};
    if (size < 4 + 2 * ARCH_FIELDS || memcmp(data, PACK_MAGIC, 4))
        die("packed weights without the XNC1 header (re-export them with the current export_weights.py)");
    uint16_t h[ARCH_FIELDS];
    take(&r, 4);                /* magic */
    memcpy(h, take(&r, sizeof h), sizeof h);
    Arch a;
    if (arch_from_header(&a, h)) die("packed weights: unknown header version");
    Net *n = net_create(&a, maxB, 0);
    n->packed = 1;
    unpack_lin(&r, &n->stem);
    unpack_bn(&r, &n->stem_bn);
    for (int i = 0; i < a.blocks; i++) {
        unpack_lin(&r, &n->c1[i]);
        unpack_lin(&r, &n->c2[i]);
        if (n->use_res_bn) { unpack_bn(&r, &n->bn1[i]); unpack_bn(&r, &n->bn2[i]); }
    }
    unpack_lin(&r, &n->vconv);
    unpack_bn(&r, &n->vbn);
    unpack_lin(&r, &n->vfc1);
    unpack_lin(&r, &n->vfc2);
    unpack_lin(&r, &n->pconv);
    if (a.policy_fc) {
        unpack_bn(&r, &n->pbn);
        unpack_lin(&r, &n->pfc);
    }
    if (r.pos != size) die("packed weights: %zu unexpected trailing bytes", size - r.pos);
    n->dirty = 1;
    return n;
}
