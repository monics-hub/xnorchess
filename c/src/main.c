/*
 * xnorc - the xnorchess bot in C. One program, several commands:
 *
 *   xnorc prepare   [--split train|test|both]   CCRL PGN -> data/ccrl/train.bin, test.bin
 *   xnorc train     [--resume] [--benchmark [N]] supervised training -> models/<run>/latest.ckpt
 *   xnorc uci       [--model file]               UCI engine (minifish GUI, match.py)
 *   xnorc play      [--mode h|s|p] [--color w|b] [--rollouts N] [--fen FEN] [--verbose]
 *   xnorc export    [--model file] [--out file]  packed weights (+ size vs 64 KiB)
 *   xnorc eval      [--model file] FEN...        value and move priors of positions
 *   xnorc selftest                               move generator, encoding, gradients
 *   xnorc config    [--get key]                  show the settings in use
 *
 * Every command accepts --config <file> (default: xnorchess/config.yml, or
 * $XNORCHESS_CONFIG), the same settings files the Python code reads.
 *
 * Built with -DMINIMAL it becomes the Kaggle submission engine: UCI only, the
 * packed weights embedded in the binary, no config file.
 */
#include "board.h"
#include "common.h"
#include "encode.h"
#include "mcts.h"
#include "net.h"
#include "uci.h"

#include <math.h>

#ifdef MINIMAL
/* ---------------------------------------------------------------------------------- */
#ifndef DEF_BATCH
#define DEF_BATCH 8
#endif
#ifndef DEF_OVERHEAD_MS
#define DEF_OVERHEAD_MS 50
#endif
#ifndef DEF_DELAY_MS
#define DEF_DELAY_MS 100
#endif
#ifndef DEF_TREE_KB
#define DEF_TREE_KB 1536
#endif
#define STR2(x) #x
#define STR(x) STR2(x)
__asm__(".section .rodata\n.balign 16\n.global xc_weights\nxc_weights:\n.incbin \"" STR(EMBED_WEIGHTS)
        "\"\n.global xc_weights_end\nxc_weights_end:\n.previous\n");
extern const unsigned char xc_weights[], xc_weights_end[];

int main(void) {
    board_init_tables();
    pool_init(1);
    Net *net = net_from_packed(xc_weights, (size_t)(xc_weights_end - xc_weights), DEF_BATCH);
    EngineOptions o = {DEF_BATCH, DEF_OVERHEAD_MS, DEF_DELAY_MS, 100, (size_t)DEF_TREE_KB * 1024};
    return uci_loop(net, &o);
}

#else
/* ---------------------------------------------------------------------------------- */
#include "config.h"

int cmd_prepare(int argc, char **argv);
int cmd_train(int argc, char **argv);
int cmd_trainstep(int argc, char **argv);
int cmd_selftest(int argc, char **argv);

static const char *opt(int argc, char **argv, const char *name, const char *def) {
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], name)) return argv[i + 1];
    return def;
}

static int flag(int argc, char **argv, const char *name) {
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], name)) return 1;
    return 0;
}

static const char *model_path(int argc, char **argv, char *buf, int n) {
    const char *m = opt(argc, argv, "--model", NULL);
    if (m) return m;
    cfg_c_model(buf, n);
    return buf;
}

static EngineOptions engine_options(void) {
    EngineOptions o;
    o.batch = (int)cfg_int("threads", 8);
    o.overhead_ms = (int)cfg_int("uci_move_overhead_ms", 50);
    o.delay_ms = (int)cfg_int("uci_kaggle_delay_ms", 100);
    o.rollouts = (int)cfg_int("rollouts", 100);
    o.tree_bytes = (size_t)cfg_int("mcts_memory_kb", 1536) * 1024;
    return o;
}

static int cmd_uci(int argc, char **argv) {
    char buf[XC_PATH_MAX];
    pool_init((int)cfg_int("uci_torch_threads", 1));
    EngineOptions o = engine_options();
    Net *net = net_load_any(model_path(argc, argv, buf, sizeof buf), o.batch, 0, NULL, NULL, NULL);
    return uci_loop(net, &o);
}

/* ---- play in the terminal (playchess.py) -------------------------------------------- */
static int game_over(const Board *b, const uint64_t *hist, int nh, const char **why) {
    Move m[MAX_MOVES];
    if (!gen_legal(b, m)) { *why = in_check(b) ? "checkmate" : "stalemate"; return 1; }
    if (insufficient_material(b)) { *why = "insufficient material"; return 1; }
    if (b->halfmove >= 100) { *why = "50-move rule"; return 1; }
    int count = 1;
    for (int d = 2; d <= b->halfmove && d <= nh; d += 2)
        if (hist[nh - d] == board_key(b) && ++count >= 3) { *why = "threefold repetition"; return 1; }
    return 0;
}

static int cmd_play(int argc, char **argv) {
    char buf[XC_PATH_MAX];
    pool_init((int)cfg_int("uci_torch_threads", 1));
    const char *mode = opt(argc, argv, "--mode", cfg_str("mode", "h"));
    const char *color = opt(argc, argv, "--color", cfg_str("color", "w"));
    int rollouts = atoi(opt(argc, argv, "--rollouts", cfg_str("rollouts", "100")));
    int batch = atoi(opt(argc, argv, "--threads", cfg_str("threads", "8")));
    const char *fen = opt(argc, argv, "--fen", cfg_str("fen", NULL));
    int verbose = flag(argc, argv, "--verbose") || cfg_bool("verbose", 0);
    if (strcmp(mode, "h") && strcmp(mode, "s") && strcmp(mode, "p")) die("--mode must be h, s or p");
    int human = (color[0] == 'w' || color[0] == 'W') ? WHITE : (color[0] == 'b' || color[0] == 'B') ? BLACK : -1;
    if (human < 0) die("unrecognized color %s: use w or b", color);
    const char *path = model_path(argc, argv, buf, sizeof buf);
    Net *net = net_load_any(path, batch, 0, NULL, NULL, NULL);
    char desc[256];
    arch_describe(&net->a, desc, sizeof desc);
    printf("model: %s  (%s)\n", path, desc);
    static Search s;
    search_init(&s, net, batch, (size_t)cfg_int("mcts_memory_kb", 1536) * 1024);
    static uint64_t hist[HIST_MAX];
    int nh = 0;
    Board b;
    if (fen && board_from_fen(&b, fen)) die("invalid fen: %s", fen);
    if (!fen) board_startpos(&b);
    char line[256], u[8], san[16];
    for (;;) {
        const char *why;
        if (game_over(&b, hist, nh, &why)) {
            board_print(&b);
            printf("Game over (%s). Result: %s\n", why,
                   !strcmp(why, "checkmate") ? (b.stm == WHITE ? "0-1" : "1-0") : "1/2-1/2");
            if (strcmp(mode, "h")) break;
            printf("Press Enter for a new game ");
            fflush(stdout);
            if (!fgets(line, sizeof line, stdin)) break;
            if (fen) board_from_fen(&b, fen); else board_startpos(&b);
            nh = 0;
        }
        printf("%s's turn\n", b.stm == WHITE ? "White" : "Black");
        board_print(&b);
        Move m;
        if (!strcmp(mode, "h") && b.stm == human) {
            for (;;) {
                printf("Your move (e.g. e2e4 or Nf3): ");
                fflush(stdout);
                if (!fgets(line, sizeof line, stdin)) return 0;
                line[strcspn(line, "\r\n")] = 0;
                if (!strcmp(line, "quit")) return 0;
                m = parse_uci_move(&b, line);
                if (!m) m = parse_san(&b, line);
                if (m) break;
                Move ms[MAX_MOVES];
                int n = gen_legal(&b, ms);
                printf("Illegal move. Legal moves:");
                for (int i = 0; i < n; i++) { move_to_san(&b, ms[i], san); printf(" %s", san); }
                printf("\n");
            }
        } else {
            double t0 = now_sec();
            search_set_root(&s, &b, hist, nh);
            for (int r = 0; r < rollouts && !s.full; r++) search_batch(&s);
            m = search_best(&s);
            double el = now_sec() - t0;
            if (verbose) {
                search_print_stats(&s);
                printf("total rollouts %d Q %.3f duplicate paths %ld elapsed %.2f nps %.2f\n",
                       (int)search_root_n(&s), search_root_q(&s), s.same_paths, el, search_root_n(&s) / el);
            }
            move_to_san(&b, m, san);
            move_to_uci(m, u);
            printf("best move %s (%s)\n", san, u);
        }
        if (nh < HIST_MAX) hist[nh++] = board_key(&b);
        make_move(&b, m);
        if (!strcmp(mode, "p")) break;
    }
    return 0;
}

/* ---- export ---------------------------------------------------------------------- */
static long xz_size(const char *path) {
    char cmd[XC_PATH_MAX + 64];
    snprintf(cmd, sizeof cmd, "xz -9e -T1 -c '%s' 2>/dev/null | wc -c", path);
    FILE *p = popen(cmd, "r");
    if (!p) return -1;
    long n = -1;
    if (fscanf(p, "%ld", &n) != 1) n = -1;
    pclose(p);
    return n > 0 ? n : -1;
}

/* best move + value of a network on random positions (export_weights.py compare) */
static void eval_positions(Net *n, Board *boards, int count, Move *best, float *value) {
    for (int i = 0; i < count; i++) {
        encode_planes(&boards[i], n->in, 64);
        net_forward(n, 1, 0);
        value[i] = n->value[0];
        Move ms[MAX_MOVES];
        int k = gen_legal(&boards[i], ms);
        float bl = -INFINITY;
        best[i] = 0;
        for (int j = 0; j < k; j++) {
            float l = net_logit(n, 0, move_index(ms[j], boards[i].stm == BLACK));
            if (l > bl) bl = l, best[i] = ms[j];
        }
    }
}

static int cmd_export(int argc, char **argv) {
    char buf[XC_PATH_MAX], outbuf[XC_PATH_MAX];
    pool_init(1);
    const char *path = model_path(argc, argv, buf, sizeof buf);
    Net *n = net_load_any(path, 1, 0, NULL, NULL, NULL);
    const char *out = opt(argc, argv, "--out", NULL);
    if (!out) {
        snprintf(outbuf, sizeof outbuf, "%s", path);
        char *dot = strrchr(outbuf, '.'), *slash = strrchr(outbuf, '/');
        if (dot && (!slash || dot > slash)) *dot = 0;
        strncat(outbuf, ".packed.bin", sizeof outbuf - strlen(outbuf) - 1);
        out = outbuf;
    }
    uint8_t *data;
    size_t size = net_pack(n, &data, 1);
    FILE *f = fopen(out, "wb");
    if (!f || fwrite(data, 1, size, f) != size || fclose(f)) die("cannot write %s", out);
    long xz = xz_size(out);
    if (xz > 0)
        printf("\npacked weights: %zu bytes raw, %ld bytes xz-compressed = %.1f%% of the 64 KiB submission budget\n",
               size, xz, 100.0 * xz / 65536);
    else printf("\npacked weights: %zu bytes raw (xz not found for the compressed size)\n", size);
    printf("written to %s\n", out);
    if (!n->packed) {
        Net *p = net_from_packed(data, size, 1);
        enum { NPOS = 300 };
        static Board boards[NPOS];
        Rng r;
        rng_seed(&r, 0);
        int cnt = 0;
        while (cnt < NPOS) {
            Board b;
            board_startpos(&b);
            int plies = (int)rng_below(&r, 61);
            Move ms[MAX_MOVES];
            int k = 0;
            for (int i = 0; i < plies && (k = gen_legal(&b, ms)); i++) make_move(&b, ms[rng_below(&r, k)]);
            if (gen_legal(&b, ms)) boards[cnt++] = b;
        }
        static Move b1[NPOS], b2[NPOS];
        static float v1[NPOS], v2[NPOS];
        eval_positions(n, boards, NPOS, b1, v1);
        eval_positions(p, boards, NPOS, b2, v2);
        int same = 0;
        float dv = 0;
        for (int i = 0; i < NPOS; i++) {
            same += b1[i] == b2[i];
            if (fabsf(v1[i] - v2[i]) > dv) dv = fabsf(v1[i] - v2[i]);
        }
        printf("check: packed vs original network on %d positions -> same best move %.1f%%, "
               "max value difference %.4f\n", NPOS, 100.0 * same / NPOS, dv);
    }
    free(data);
    return 0;
}

/* ---- eval: value and priors of FEN positions (one line per position) ---------------- */
static int cmd_eval(int argc, char **argv) {
    char buf[XC_PATH_MAX];
    pool_init(1);
    Net *n = net_load_any(model_path(argc, argv, buf, sizeof buf), 1, 0, NULL, NULL, NULL);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") || !strcmp(argv[i], "--config")) { i++; continue; }
        Board b;
        if (board_from_fen(&b, argv[i])) die("invalid fen: %s", argv[i]);
        encode_planes(&b, n->in, 64);
        net_forward(n, 1, 0);
        Move ms[MAX_MOVES];
        int k = gen_legal(&b, ms);
        printf("value %.6f", n->value[0]);
        for (int j = 0; j < k; j++) {
            char u[8];
            move_to_uci(ms[j], u);
            printf(" %s:%.6f", u, net_logit(n, 0, move_index(ms[j], b.stm == BLACK)));
        }
        printf("\n");
    }
    return 0;
}

static int cmd_config(int argc, char **argv) {
    const char *key = opt(argc, argv, "--get", NULL);
    if (key) {
        if (!strcmp(key, "c_model")) {
            char buf[XC_PATH_MAX];
            cfg_c_model(buf, sizeof buf);
            printf("%s\n", buf);
        } else printf("%s\n", cfg_str(key, "null"));
        return 0;
    }
    cfg_print();
    char buf[XC_PATH_MAX];
    cfg_c_model(buf, sizeof buf);
    printf("# C engine weights (c_model): %s\n", buf);
    return 0;
}

static void usage(void) {
    puts("usage: xnorc <command> [--config file] [options]\n"
         "  prepare   [--split train|test|both]       CCRL PGN -> <prepared_dir>/train.bin, test.bin\n"
         "  train     [--resume] [--benchmark [N]]     supervised training -> <models_dir>/<run_name>/\n"
         "  uci       [--model file]                   UCI engine for the minifish GUI / match.py\n"
         "  play      [--mode h|s|p] [--color w|b] [--rollouts N] [--threads N] [--fen FEN] [--verbose]\n"
         "  export    [--model file] [--out file]      packed weights + compressed size\n"
         "  eval      [--model file] FEN...            value and policy logits of positions\n"
         "  selftest                                   rules, encoding and gradient checks\n"
         "  config    [--get key]                      show the resolved settings\n"
         "See xnorchess/c/README.md.");
}

int main(int argc, char **argv) {
    if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help") || !strcmp(argv[1], "help")) {
        usage();
        return argc < 2;
    }
    const char *cfg = NULL;
    int ac = 0;
    char **av = xcalloc(argc + 1, sizeof(char *));
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--config") && i + 1 < argc) { cfg = argv[++i]; continue; }
        if (!strncmp(argv[i], "--config=", 9)) { cfg = argv[i] + 9; continue; }
        av[ac++] = argv[i];
    }
    if (cfg) setenv("XNORCHESS_CONFIG", cfg, 1);
    cfg_load(cfg);
    board_init_tables();
    const char *c = av[0];
    if (!strcmp(c, "prepare")) return cmd_prepare(ac, av);
    if (!strcmp(c, "train")) return cmd_train(ac, av);
    if (!strcmp(c, "trainstep")) return cmd_trainstep(ac, av);
    if (!strcmp(c, "uci")) return cmd_uci(ac, av);
    if (!strcmp(c, "play")) return cmd_play(ac, av);
    if (!strcmp(c, "export")) return cmd_export(ac, av);
    if (!strcmp(c, "eval")) return cmd_eval(ac, av);
    if (!strcmp(c, "selftest")) return cmd_selftest(ac, av);
    if (!strcmp(c, "config")) return cmd_config(ac, av);
    usage();
    die("unknown command %s", c);
}
#endif
