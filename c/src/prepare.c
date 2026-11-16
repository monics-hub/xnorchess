/*
 * Step 1 of training, same job and output format as prepare_ccrl.py:
 *
 *     xnorc prepare [--config <file>] [--split train|test|both]
 *
 * Reads   <dataset_dir>/train/NNN.pgn and <dataset_dir>/test/NNN.pgn
 * Writes  <prepared_dir>/train.bin, <prepared_dir>/test.bin (+ .json summaries)
 *
 * The files are byte-for-byte the format of CCRLDataset.py, so data prepared by
 * either implementation trains either implementation (prepare only once).
 */
#include "board.h"
#include "common.h"
#include "config.h"
#include "encode.h"

#include <ctype.h>
#include <dirent.h>

typedef struct {
    char path[XC_PATH_MAX];
    long max_games;           /* -1 = all */
    int per_game, skip;
    uint64_t seed;
    Record *rec;
    long nrec, cap, games, skipped;
} FileJob;

static void push_record(FileJob *j, const Record *r) {
    if (j->nrec == j->cap) {
        j->cap = j->cap ? j->cap * 2 : 4096;
        j->rec = realloc(j->rec, j->cap * sizeof(Record));
        if (!j->rec) die("out of memory");
    }
    j->rec[j->nrec++] = *r;
}

typedef struct {
    Board *boards;
    Move *moves;
    int n, cap;
} GameBuf;

static void game_push(GameBuf *g, const Board *b, Move m) {
    if (g->n == g->cap) {
        g->cap = g->cap ? g->cap * 2 : 256;
        g->boards = realloc(g->boards, g->cap * sizeof(Board));
        g->moves = realloc(g->moves, g->cap * sizeof(Move));
        if (!g->boards || !g->moves) die("out of memory");
    }
    g->boards[g->n] = *b;
    g->moves[g->n++] = m;
}

static int result_value(const char *r) {
    if (!strcmp(r, "1-0")) return 1;
    if (!strcmp(r, "0-1")) return -1;
    if (!strcmp(r, "1/2-1/2")) return 0;
    return 99;
}

static void finish_game(FileJob *j, GameBuf *g, const char *result, int error, Rng *rng, int *idx_buf) {
    int winner = result_value(result);
    int ncand = g->n - j->skip;
    if (winner == 99 || error || ncand <= 0) { j->skipped++; return; }
    j->games++;
    /* choose positions_per_game distinct plies in [skip, n) (all of them when 0) */
    int take = (j->per_game && j->per_game < ncand) ? j->per_game : ncand;
    for (int i = 0; i < ncand; i++) idx_buf[i] = j->skip + i;
    if (take < ncand)
        for (int i = 0; i < take; i++) {
            int k = i + (int)rng_below(rng, ncand - i);
            int t = idx_buf[i]; idx_buf[i] = idx_buf[k]; idx_buf[k] = t;
        }
    /* store in game order, like prepare_ccrl.py */
    for (int i = 1; i < take; i++)
        for (int k = i; k > 0 && idx_buf[k] < idx_buf[k - 1]; k--) {
            int t = idx_buf[k]; idx_buf[k] = idx_buf[k - 1]; idx_buf[k - 1] = t;
        }
    for (int i = 0; i < take; i++) {
        int ply = idx_buf[i];
        Record r;
        pack_record(&g->boards[ply], g->moves[ply], winner, ply, &r);
        push_record(j, &r);
    }
}

static int is_result_token(const char *t) {
    return !strcmp(t, "1-0") || !strcmp(t, "0-1") || !strcmp(t, "1/2-1/2") || !strcmp(t, "*");
}

static void grow_idx(int **idx, int *cap, int need) {
    if (need <= *cap) return;
    *cap = need * 2;
    *idx = realloc(*idx, *cap * sizeof(int));
    if (!*idx) die("out of memory");
}

/* One PGN file -> records. Headers give Result (and FEN for set-up games); the
 * movetext is replayed with the SAN parser; comments {...} ; ..., variations (...)
 * and NAGs $n are skipped. A game with an illegal/ambiguous move is skipped,
 * like python-chess games with errors in prepare_ccrl.py. */
static void process_file(void *ctx, int task, int tid) {
    FileJob *j = &((FileJob *)ctx)[task];
    FILE *f = fopen(j->path, "rb");
    if (!f) die("cannot open %s", j->path);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = xmalloc(size + 2);
    if (size > 0 && fread(buf, 1, size, f) != (size_t)size) die("cannot read %s", j->path);
    buf[size] = buf[size + 1] = 0;
    fclose(f);

    Rng rng;
    rng_seed(&rng, j->seed);
    GameBuf g = {0};
    int idx_cap = 1024, *idx_buf = xmalloc(idx_cap * sizeof(int));
    char *p = buf, result[16] = "*", tok[64];
    Board board, fen_board;
    int in_game = 0, error = 0, have_fen = 0, fen_error = 0, line_start = 1;

#define END_GAME() do { grow_idx(&idx_buf, &idx_cap, g.n + 1); \
        finish_game(j, &g, result, error, &rng, idx_buf); \
        in_game = error = have_fen = fen_error = 0; g.n = 0; snprintf(result, sizeof result, "*"); } while (0)

    while (*p && (j->max_games < 0 || j->games < j->max_games)) {
        char c = *p;
        if (c == '\n') { line_start = 1; p++; continue; }
        if (c == ' ' || c == '\t' || c == '\r') { p++; continue; }
        if (c == '[' && line_start) {               /* header line */
            if (in_game) END_GAME();                /* previous game had no result token */
            char key[64] = "", val[256] = "", hdr[384];
            int hl = 0;                     /* copy the line: sscanf on the big buffer would strlen() it */
            while (p[hl] && p[hl] != '\n' && hl < (int)sizeof hdr - 1) { hdr[hl] = p[hl]; hl++; }
            hdr[hl] = 0;
            if (sscanf(hdr, "[%63s \"%255[^\"]\"", key, val) >= 1) {
                if (!strcmp(key, "Result")) snprintf(result, sizeof result, "%s", val);
                else if (!strcmp(key, "FEN")) {
                    have_fen = 1;
                    fen_error = board_from_fen(&fen_board, val) != 0;
                }
            }
            while (*p && *p != '\n') p++;
            continue;
        }
        line_start = 0;
        if (c == '{') { while (*p && *p != '}') p++; if (*p) p++; continue; }
        if (c == ';') { while (*p && *p != '\n') p++; continue; }
        if (c == '(') {
            int depth = 0;
            while (*p) {
                if (*p == '{') { while (*p && *p != '}') p++; }
                else if (*p == '(') depth++;
                else if (*p == ')' && --depth == 0) { p++; break; }
                if (*p) p++;
            }
            continue;
        }
        if (c == '$' || c == ')' || c == '}') { p++; while (isdigit((unsigned char)*p)) p++; continue; }
        int n = 0;
        while (*p && !isspace((unsigned char)*p) && !strchr("{}();", *p)) {
            if (n < 63) tok[n++] = *p;
            p++;
        }
        tok[n] = 0;
        if (!in_game) {                             /* first movetext token of a game */
            in_game = 1;
            g.n = 0;
            if (have_fen && !fen_error) board = fen_board;
            else board_startpos(&board);
            error = fen_error;
        }
        if (is_result_token(tok)) { END_GAME(); continue; }
        char *san = tok;
        while (isdigit((unsigned char)*san)) san++;
        if (*san == '.') while (*san == '.') san++;
        else san = tok;                              /* not a move number */
        if (!*san || error) continue;
        Move m = parse_san(&board, san);
        if (!m) { error = 1; continue; }
        game_push(&g, &board, m);
        make_move(&board, m);
    }
    if (in_game && (j->max_games < 0 || j->games < j->max_games)) END_GAME();
#undef END_GAME
    free(g.boards);
    free(g.moves);
    free(idx_buf);
    free(buf);
}

static long numeric_key(const char *name) {
    return isdigit((unsigned char)name[0]) ? atol(name) : (1L << 30);
}

static int cmp_files(const void *a, const void *b) {
    const char *x = *(const char *const *)a, *y = *(const char *const *)b;
    long kx = numeric_key(x), ky = numeric_key(y);
    if (kx != ky) return kx < ky ? -1 : 1;
    return strcmp(x, y);
}

static void prepare_split(const char *split, long max_games) {
    char src[XC_PATH_MAX];
    path_join(src, sizeof src, cfg_str("dataset_dir", "../cclr"), split);
    DIR *d = opendir(src);
    if (!d) die("dataset folder not found: %s\nSet dataset_dir in %s", src, CFG.file);
    char **names = NULL;
    int nf = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!str_ends_with(e->d_name, ".pgn")) continue;
        if (nf == cap) { cap = cap ? cap * 2 : 256; names = realloc(names, cap * sizeof(char *)); }
        names[nf++] = strdup(e->d_name);
    }
    closedir(d);
    if (!nf) die("no .pgn files in %s", src);
    qsort(names, nf, sizeof(char *), cmp_files);
    long per_file = max_games > 0 ? (max_games + nf - 1) / nf : -1;
    int per_game = (int)cfg_int("positions_per_game", 10), skip = (int)cfg_int("skip_opening_plies", 0);
    long seed = cfg_int("seed", 1);

    const char *outdir = cfg_str("prepared_dir", "data/ccrl");
    if (mkdirs(outdir)) die("cannot create %s", outdir);
    char out[XC_PATH_MAX], tmp[XC_PATH_MAX + 8], json[XC_PATH_MAX];
    snprintf(out, sizeof out, "%s/%s.bin", outdir, split);
    snprintf(tmp, sizeof tmp, "%s.part", out);
    snprintf(json, sizeof json, "%s/%s.json", outdir, split);
    FILE *fo = fopen(tmp, "wb");
    if (!fo) die("cannot write %s", tmp);

    int wave = pool_threads() * 2;
    FileJob *jobs = xcalloc(wave, sizeof(FileJob));
    long tot_pos = 0, tot_games = 0, tot_skipped = 0;
    double start = now_sec();
    for (int base = 0; base < nf; base += wave) {
        int cnt = nf - base < wave ? nf - base : wave;
        for (int i = 0; i < cnt; i++) {
            FileJob *j = &jobs[i];
            memset(j, 0, sizeof *j);
            path_join(j->path, sizeof j->path, src, names[base + i]);
            j->max_games = per_file;
            j->per_game = per_game;
            j->skip = skip;
            j->seed = (uint64_t)seed * 100003ULL + (uint64_t)(base + i);
        }
        pool_run(cnt, process_file, jobs);
        for (int i = 0; i < cnt; i++) {
            FileJob *j = &jobs[i];
            if (j->nrec && fwrite(j->rec, sizeof(Record), j->nrec, fo) != (size_t)j->nrec)
                die("write failed: %s (disk full?)", tmp);
            tot_pos += j->nrec;
            tot_games += j->games;
            tot_skipped += j->skipped;
            free(j->rec);
        }
        double el = now_sec() - start;
        int done = base + cnt;
        printf("[%s] file %d/%d  games %ld  positions %ld  %.1f min elapsed, ~%.1f min left\n", split, done,
               nf, tot_games, tot_pos, el / 60, el / done * (nf - done) / 60);
        fflush(stdout);
    }
    if (fclose(fo)) die("write failed: %s", tmp);
    if (rename(tmp, out)) die("cannot rename %s", tmp);
    double minutes = (now_sec() - start) / 60;
    FILE *fj = fopen(json, "w");
    if (fj) {
        fprintf(fj, "{\n  \"split\": \"%s\",\n  \"games\": %ld,\n  \"skipped_games\": %ld,\n"
                    "  \"positions\": %ld,\n  \"bytes\": %lld,\n  \"positions_per_game\": %d,\n"
                    "  \"skip_opening_plies\": %d,\n  \"max_games\": %ld,\n  \"source\": \"%s\",\n"
                    "  \"minutes\": %.1f,\n  \"prepared_by\": \"xnorc (C)\"\n}\n",
                split, tot_games, tot_skipped, tot_pos, file_size(out), per_game, skip, max_games, src,
                minutes);
        fclose(fj);
    }
    printf("[%s] wrote %s: %ld positions from %ld games (%.2f GB, %.1f min)\n", split, out, tot_pos,
           tot_games, file_size(out) / 1e9, minutes);
    for (int i = 0; i < nf; i++) free(names[i]);
    free(names);
    free(jobs);
}

int cmd_prepare(int argc, char **argv) {
    const char *split = "both";
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--split") && i + 1 < argc) split = argv[++i];
    if (strcmp(split, "train") && strcmp(split, "test") && strcmp(split, "both"))
        die("--split must be train, test or both");
    board_init_tables();
    pool_init((int)cfg_int("prepare_workers", 8));
    printf("config: %s\n", CFG.file);
    if (!strcmp(split, "test") || !strcmp(split, "both")) prepare_split("test", cfg_int("max_test_games", 20000));
    if (!strcmp(split, "train") || !strcmp(split, "both")) prepare_split("train", cfg_int("max_train_games", 0));
    return 0;
}
