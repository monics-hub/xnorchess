/*
 * UCI engine (same behaviour as uci.py): plays in the minifish GUI, in
 * harness/match.py against linrock's engine, and on Kaggle through linrock's
 * own main.py driver.
 *
 * Commands: uci, isready, ucinewgame, setoption (ignored), position, go [wtime
 * btime winc binc movestogo movetime nodes infinite], stop, ponderhit, quit.
 * `go nodes N` = N MCTS rollouts (network evaluations), not alpha-beta nodes.
 * After every move: `info string peak_rss_kb=<n>` (Kaggle limit 5 MiB = 5120 kB).
 */
#include "uci.h"
#include "common.h"
#include "encode.h"
#include "mcts.h"

#include <math.h>
#include <poll.h>
#include <unistd.h>

static char inbuf[1 << 16];
static int inlen, in_eof;

static void fill(int block) {
    if (in_eof || inlen >= (int)sizeof inbuf - 1) return;
    if (!block) {
        struct pollfd p = {0, POLLIN, 0};
        if (poll(&p, 1, 0) <= 0) return;
    }
    ssize_t n = read(0, inbuf + inlen, sizeof inbuf - 1 - inlen);
    if (n <= 0) in_eof = 1;
    else inlen += (int)n;
}

/* 1 = got a line, 0 = nothing yet (non-blocking), -1 = end of input */
static int get_line(char *out, int cap, int block) {
    for (;;) {
        char *nl = memchr(inbuf, '\n', inlen);
        if (nl || (in_eof && inlen)) {
            int len = nl ? (int)(nl - inbuf) : inlen;
            int copy = len < cap - 1 ? len : cap - 1;
            memcpy(out, inbuf, copy);
            out[copy] = 0;
            if (copy && out[copy - 1] == '\r') out[copy - 1] = 0;
            int used = nl ? len + 1 : len;
            memmove(inbuf, inbuf + used, inlen - used);
            inlen -= used;
            return 1;
        }
        if (in_eof) return -1;
        int before = inlen;
        fill(block);
        if (!block && inlen == before) return 0;
    }
}

static int first_word_is(const char *buf, int len, const char *w) {
    size_t n = strlen(w);
    while (len && (*buf == ' ' || *buf == '\t')) buf++, len--;
    return len >= (int)n && !strncmp(buf, w, n) && (len == (int)n || buf[n] == ' ' || buf[n] == '\r');
}

/* While searching: answer isready, obey stop/quit, leave other commands queued. */
static int poll_commands(int *quit) {
    int stop = 0;
    fill(0);
    for (;;) {
        char *nl = memchr(inbuf, '\n', inlen);
        if (!nl) break;
        int len = (int)(nl - inbuf);
        if (first_word_is(inbuf, len, "isready")) puts("readyok"), fflush(stdout);
        else if (first_word_is(inbuf, len, "stop")) stop = 1;
        else if (first_word_is(inbuf, len, "quit")) stop = 1, *quit = 1;
        else if (!first_word_is(inbuf, len, "ponderhit")) break;
        memmove(inbuf, nl + 1, inlen - len - 1);
        inlen -= len + 1;
    }
    return stop;
}

static int q_to_cp(float q) {
    if (q < 1e-4f) q = 1e-4f;
    if (q > 1 - 1e-4f) q = 1 - 1e-4f;
    return (int)lround(-400.0 * log10(1.0 / q - 1.0));
}

typedef struct {
    Board board;
    uint64_t hist[HIST_MAX];
    int nhist;
} Game;

static void set_position(Game *g, char *args) {
    char *save, *tok = strtok_r(args, " \t", &save);
    if (!tok) return;
    Board b;
    if (!strcmp(tok, "startpos")) {
        board_startpos(&b);
        tok = strtok_r(NULL, " \t", &save);
    } else if (!strcmp(tok, "fen")) {
        char fen[256] = "";
        while ((tok = strtok_r(NULL, " \t", &save)) && strcmp(tok, "moves")) {
            if (strlen(fen) + strlen(tok) + 2 < sizeof fen) {
                if (fen[0]) strcat(fen, " ");
                strcat(fen, tok);
            }
        }
        if (board_from_fen(&b, fen)) { printf("info string invalid fen %s\n", fen); fflush(stdout); return; }
    } else return;
    g->nhist = 0;
    if (tok && !strcmp(tok, "moves")) {
        while ((tok = strtok_r(NULL, " \t", &save))) {
            Move m = parse_uci_move(&b, tok);
            if (!m) { printf("info string illegal move %s\n", tok); fflush(stdout); break; }
            if (g->nhist == HIST_MAX - 1) {
                memmove(g->hist, g->hist + 1, (HIST_MAX - 2) * sizeof(uint64_t));
                g->nhist--;
            }
            g->hist[g->nhist++] = board_key(&b);
            make_move(&b, m);
        }
    }
    g->board = b;
}

static void go(Search *s, Game *g, const EngineOptions *o, char *args, int *quit) {
    long wtime = -1, btime = -1, winc = 0, binc = 0, movestogo = 30, movetime = -1, nodes = -1;
    int infinite = 0;
    char *save, *tok = strtok_r(args, " \t", &save);
    while (tok) {
        char *val = NULL;
#define NUM(name, var) else if (!strcmp(tok, name) && (val = strtok_r(NULL, " \t", &save))) var = (long)atof(val)
        if (0) {}
        NUM("wtime", wtime); NUM("btime", btime); NUM("winc", winc); NUM("binc", binc);
        NUM("movestogo", movestogo); NUM("movetime", movetime); NUM("nodes", nodes);
        else if (!strcmp(tok, "infinite")) infinite = 1;
#undef NUM
        tok = strtok_r(NULL, " \t", &save);
    }
    double start = now_sec(), seconds = -1;
    long max_batches = -1;
    if (nodes >= 0) max_batches = nodes / s->batch > 1 ? nodes / s->batch : 1;
    else if (movetime >= 0) seconds = movetime / 1000.0;
    else if (!infinite && (g->board.stm == WHITE ? wtime : btime) >= 0) {
        double left = (g->board.stm == WHITE ? wtime : btime) / 1000.0;
        double inc = (g->board.stm == WHITE ? winc : binc) / 1000.0;
        double overhead = o->overhead_ms / 1000.0, delay = o->delay_ms / 1000.0;
        double t = left / (movestogo > 1 ? movestogo : 1) + 0.75 * inc + delay;
        double cap = (left - overhead > 0 ? left - overhead : 0) * 0.5 + delay;
        if (t > cap) t = cap;
        seconds = t - overhead > 0.01 ? t - overhead : 0.01;
    } else if (!infinite) max_batches = o->rollouts;

    char u[8];
    Move moves[MAX_MOVES];
    int n = gen_legal(&g->board, moves);
    if (n == 0) { puts("bestmove 0000"); fflush(stdout); return; }
    if (n == 1) {
        move_to_uci(moves[0], u);
        printf("info string peak_rss_kb=%ld\nbestmove %s\n", peak_rss_kb(), u);
        fflush(stdout);
        return;
    }
    search_set_root(s, &g->board, g->hist, g->nhist);
    long batches = 0;
    for (;;) {
        if (poll_commands(quit)) break;
        search_batch(s);
        batches++;
        if (s->full) break;
        if (max_batches >= 0 && batches >= max_batches) break;
        if (seconds >= 0 && now_sec() - start >= seconds) break;
    }
    double elapsed = now_sec() - start;
    if (elapsed < 1e-6) elapsed = 1e-6;
    Move best = search_best(s);
    move_to_uci(best, u);
    long nn = (long)search_root_n(s);
    printf("info depth 1 nodes %ld nps %ld time %ld score cp %d pv %s\n", nn, (long)(nn / elapsed),
           (long)(elapsed * 1000), q_to_cp(search_root_q(s)), u);
    if (s->full) printf("info string search tree memory full after %ld nodes\n", (long)s->nn);
    printf("info string peak_rss_kb=%ld\nbestmove %s\n", peak_rss_kb(), u);
    fflush(stdout);
}

int uci_loop(Net *net, const EngineOptions *o) {
    static Search s;
    static Game g;
    search_init(&s, net, o->batch, o->tree_bytes);
    board_startpos(&g.board);
    g.nhist = 0;
    char line[1 << 14];
    int quit = 0;
    while (!quit && get_line(line, sizeof line, 1) > 0) {
        char *save, *cmd = strtok_r(line, " \t", &save);
        if (!cmd) continue;
        char *rest = save ? save : (char *)"";
        if (!strcmp(cmd, "uci")) {
            const Arch *a = &net->a;
            printf("id name xnorchess-c (%dx%d%s)\nid author xnorchess\nuciok\n", a->blocks, a->filters,
                   a->xnor ? " xnor" : "");
        } else if (!strcmp(cmd, "isready")) puts("readyok");
        else if (!strcmp(cmd, "position")) set_position(&g, rest);
        else if (!strcmp(cmd, "go")) go(&s, &g, o, rest, &quit);
        else if (!strcmp(cmd, "quit")) quit = 1;
        else if (!strcmp(cmd, "d")) {
            char fen[128];
            board_to_fen(&g.board, fen);
            board_print(&g.board);
            printf("fen %s\n", fen);
        }
        fflush(stdout);
    }
    return 0;
}
