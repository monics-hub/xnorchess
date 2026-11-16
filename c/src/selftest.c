/*
 * xnorc selftest: checks the pieces that must be exactly right.
 *   1. move generator: perft node counts of 6 standard positions
 *   2. SAN: every legal move of random games survives move_to_san -> parse_san
 *   3. training records decode exactly like encode_planes (CCRLDataset selftest)
 *   4. float16 conversion, matrix multiplication
 *   5. backpropagation: analytic vs numerical gradients of a small float network,
 *      and the XNOR gradient rule against a direct implementation of xnor_cnn.py
 */
#include "board.h"
#include "common.h"
#include "config.h"
#include "encode.h"
#include "net.h"

#include <math.h>

static long perft(const Board *b, int depth) {
    Move m[MAX_MOVES];
    int n = gen_legal(b, m);
    if (depth == 1) return n;
    long total = 0;
    for (int i = 0; i < n; i++) {
        Board c = *b;
        make_move(&c, m[i]);
        total += perft(&c, depth - 1);
    }
    return total;
}

static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("  FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static void test_perft(void) {
    struct { const char *fen; int depth; long nodes; } T[] = {
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3, 89890},
    };
    for (size_t i = 0; i < sizeof T / sizeof T[0]; i++) {
        Board b;
        CHECK(!board_from_fen(&b, T[i].fen), "fen %s", T[i].fen);
        long n = perft(&b, T[i].depth);
        CHECK(n == T[i].nodes, "perft(%d) of %s = %ld, expected %ld", T[i].depth, T[i].fen, n, T[i].nodes);
    }
    printf("perft: %zu positions checked\n", sizeof T / sizeof T[0]);
}

static void test_games(void) {
    Rng r;
    rng_seed(&r, 7);
    long san_checked = 0, rec_checked = 0;
    static float a[NUM_PLANES * 64], b2[NUM_PLANES * 64];
    for (int game = 0; game < 200; game++) {
        Board b;
        board_startpos(&b);
        for (int ply = 0; ply < 200; ply++) {
            Move m[MAX_MOVES];
            int n = gen_legal(&b, m);
            if (!n) break;
            for (int i = 0; i < n; i++) {
                char san[16];
                move_to_san(&b, m[i], san);
                Move back = parse_san(&b, san);
                CHECK(back == m[i], "SAN %s does not parse back", san);
                san_checked++;
                int idx = move_index(m[i], b.stm == BLACK);
                CHECK(idx >= 0 && idx < POLICY_SIZE, "move index out of range");
            }
            Move mv = m[rng_below(&r, n)];
            Record rec;
            pack_record(&b, mv, 1, ply, &rec);
            encode_planes(&b, a, 64);
            record_planes(&rec, b2, 64);
            CHECK(!memcmp(a, b2, sizeof a), "record decode differs at ply %d", ply);
            rec_checked++;
            char fen[128];
            board_to_fen(&b, fen);
            Board c;
            CHECK(!board_from_fen(&c, fen) && board_key(&c) == board_key(&b), "FEN roundtrip %s", fen);
            make_move(&b, mv);
        }
    }
    printf("SAN: %ld moves round-tripped; records: %ld positions decode like encode_planes\n", san_checked,
           rec_checked);
}

static void test_numeric(void) {
    float vals[] = {0.0f, 1.0f, -2.5f, 0.1f, 65504.0f, 1e-5f, 3.14159f, -0.000061035f};
    for (size_t i = 0; i < sizeof vals / sizeof vals[0]; i++) {
        float back = f16_to_f32(f32_to_f16(vals[i]));
        CHECK(fabsf(back - vals[i]) <= fabsf(vals[i]) * 1e-3f + 1e-7f, "f16 %g -> %g", vals[i], back);
    }
    CHECK(f32_to_f16(1.0f) == 0x3c00 && f32_to_f16(-2.0f) == 0xc000, "f16 bit patterns");
    Rng r;
    rng_seed(&r, 3);
    int M = 7, N = 37, K = 19;
    float *A = falloc(M * K), *B = falloc(K * N), *C = falloc(M * N), *D = falloc(M * N);
    for (int i = 0; i < M * K; i++) A[i] = (float)rng_normal(&r);
    for (int i = 0; i < K * N; i++) B[i] = (float)rng_normal(&r);
    gemm_acc(M, N, K, A, K, B, N, C, N);
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)A[i * K + k] * B[k * N + j];
            D[i * N + j] = (float)s;
        }
    float err = 0;
    for (int i = 0; i < M * N; i++) err = fmaxf(err, fabsf(C[i] - D[i]));
    CHECK(err < 1e-4f, "gemm error %g", err);
    printf("float16 and matrix multiplication OK\n");
}

/* loss of the current batch (train-mode forward), same formula as train.c */
static double loss_of(Net *n, int B, const int *pol, const float *val) {
    n->dirty = 1;
    net_forward(n, B, 1);
    double L = 0;
    for (int b = 0; b < B; b++) {
        double d = n->value[b] - val[b];
        L += d * d / B;
        double mx = -1e30, s = 0;
        for (int i = 0; i < POLICY_SIZE; i++) mx = fmax(mx, net_logit(n, b, i));
        for (int i = 0; i < POLICY_SIZE; i++) s += exp(net_logit(n, b, i) - mx);
        L += (log(s) + mx - net_logit(n, b, pol[b])) / B;
    }
    return L;
}

static void gradients(Net *n, int B, const int *pol, const float *val) {
    net_zero_grad(n);
    n->dirty = 1;
    net_forward(n, B, 1);
    for (int b = 0; b < B; b++) {
        n->gvalue[b] = 2.0f * (n->value[b] - val[b]) / B;
        double mx = -1e30, s = 0;
        for (int i = 0; i < POLICY_SIZE; i++) mx = fmax(mx, net_logit(n, b, i));
        for (int i = 0; i < POLICY_SIZE; i++) s += exp(net_logit(n, b, i) - mx);
        for (int i = 0; i < POLICY_SIZE; i++)
            n->glogits[net_logit_ptr(n, b, i) - n->logits] = (float)(exp(net_logit(n, b, i) - mx) / s / B);
        n->glogits[net_logit_ptr(n, b, pol[b]) - n->logits] -= 1.0f / B;
    }
    net_backward(n, B);
}

static void test_gradients(int policy_fc) {
    Arch a = {.xnor = 0, .fp_ends = 0, .policy_fc = policy_fc, .blocks = 1, .filters = 4, .planes = 16,
              .stem_k = 3, .res_k = 3, .res_bn = 1, .vk = 1, .vc = 1, .vmid = 8, .vout = 1,
              .pk = policy_fc ? 1 : 3, .pc = 1, .plin = POLICY_SIZE};
    int B = 3;
    Net *n = net_create(&a, B, 1);
    net_init_random(n, 11);
    Rng r;
    rng_seed(&r, 5);
    int pol[3];
    float val[3];
    for (int b = 0; b < B; b++) { pol[b] = (int)rng_below(&r, POLICY_SIZE); val[b] = (float)((int)rng_below(&r, 3) - 1); }
    for (int i = 0; i < NUM_PLANES * B * 64; i++) n->in[i] = rng_uniform(&r) < 0.15 ? 1.0f : 0.0f;
    gradients(n, B, pol, val);
    int checked = 0, bad = 0;
    double worst = 0;
    for (int pi = 0; pi < n->np; pi++) {
        Param *p = &n->params[pi];
        if (!p->trainable) continue;
        for (int t = 0; t < 3; t++) {
            size_t j = rng_below(&r, p->n);
            float orig = p->data[j], h = 5e-4f;   /* small step: fewer ReLU kinks crossed */
            p->data[j] = orig + h;
            double lp = loss_of(n, B, pol, val);
            p->data[j] = orig - h;
            double lm = loss_of(n, B, pol, val);
            p->data[j] = orig;
            double num = (lp - lm) / (2 * h), ana = p->grad[j];
            double err = fabs(num - ana) / fmax(1e-2, fabs(num) + fabs(ana));
            if (err > worst) worst = err;
            if (err > 0.05) { bad++; printf("  grad %s[%zu]: analytic %.6g numeric %.6g\n", p->name, j, ana, num); }
            checked++;
        }
    }
    CHECK(bad == 0, "%d of %d gradients differ (%s head)", bad, checked, policy_fc ? "fc" : "conv");
    printf("gradients (%s policy head): %d parameters checked, worst relative error %.3g\n",
           policy_fc ? "fc" : "conv", checked, worst);
}

/* the XNOR update rule vs a literal transcription of xnor_cnn.py update_gradient() */
static void test_xnor_rule(void) {
    Arch a = {.xnor = 1, .fp_ends = 0, .policy_fc = 0, .blocks = 1, .filters = 4, .planes = 16,
              .stem_k = 3, .res_k = 3, .res_bn = 1, .vk = 1, .vc = 1, .vmid = 8, .vout = 1,
              .pk = 3, .pc = 1, .plin = POLICY_SIZE};
    int B = 2;
    Net *n = net_create(&a, B, 1);
    net_init_random(n, 3);
    Rng r;
    rng_seed(&r, 9);
    int pol[2] = {100, 2000};
    float val[2] = {1, -1};
    for (int i = 0; i < NUM_PLANES * B * 64; i++) n->in[i] = rng_uniform(&r) < 0.15 ? 1.0f : 0.0f;
    gradients(n, B, pol, val);
    Lin *L = &n->c1[0];
    int out = L->out, fan = L->fan, in = L->in;
    float worst = 0;
    for (int o = 0; o < out; o++) {
        double mean = 0;
        for (int j = 0; j < fan; j++) {
            float sb = L->wb[o * fan + j] > 0 ? 1.f : L->wb[o * fan + j] < 0 ? -1.f : 0.f;
            mean += sb * L->gwb[o * fan + j];
        }
        mean /= fan;
        for (int j = 0; j < fan; j++) {
            float w = L->w->data[o * fan + j], g = L->gwb[o * fan + j];
            float proxy = (fabsf(w) > 0 && fabsf(w) <= 1) ? 1.f : 0.f;
            float sb = L->wb[o * fan + j] > 0 ? 1.f : L->wb[o * fan + j] < 0 ? -1.f : 0.f;
            float want = (float)((g * L->alpha[o] * proxy + sb * mean) * fan * (1.0 - 1.0 / in));
            worst = fmaxf(worst, fabsf(want - L->w->grad[o * fan + j]));
        }
    }
    CHECK(worst < 1e-5f, "xnor gradient rule differs by %g", worst);
    /* centring: every (output, kernel position) has zero mean over input channels */
    float m = 0;
    for (int o = 0; o < out; o++)
        for (int q = 0; q < 9; q++) {
            double s = 0;
            for (int c = 0; c < in; c++) s += L->w->data[o * fan + c * 9 + q];
            m = fmaxf(m, (float)fabs(s / in));
        }
    CHECK(m < 1e-5f, "binary weights not centred (%g)", m);
    printf("XNOR gradient rule and weight centring match xnor_cnn.py\n");
}

int cmd_selftest(int argc, char **argv) {
    (void)argc; (void)argv;
    pool_init(2);
    board_init_tables();
    test_perft();
    test_games();
    test_numeric();
    test_gradients(0);
    test_gradients(1);
    test_xnor_rule();
    if (failures) { printf("selftest FAILED (%d problems)\n", failures); return 1; }
    printf("selftest OK\n");
    return 0;
}
