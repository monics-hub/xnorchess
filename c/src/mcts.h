/*
 * Monte Carlo tree search of MCTS.py: PUCT selection (C = 1.5, unvisited moves
 * count as Q = 0), virtual losses, `batch` rollouts evaluated together by the
 * network (parallelRollouts), draws by rule scored 0.5, finished games scored
 * directly, the most visited move is played.
 *
 * The tree lives in a fixed memory pool (Kaggle allows 5 MiB for the whole bot);
 * when it is full the search stops early and plays its best move so far.
 */
#ifndef XC_MCTS_H
#define XC_MCTS_H

#include "board.h"
#include "net.h"

#define HIST_MAX 2048

typedef struct { float N, sumQ; int32_t edge0; int16_t nedges, pad; } Node;
typedef struct { Move move; uint16_t vloss; float P; int32_t child; } Edge;

typedef struct {
    Net *net;
    int batch;
    Node *nodes;
    Edge *edges;
    long nn, maxn, ne, maxe;
    int full;
    Board root;
    uint64_t hist[HIST_MAX];   /* keys of the game positions up to and including the root */
    int nhist;
    long same_paths;
} Search;

void search_init(Search *s, Net *net, int batch, size_t memory_bytes);
/* new search from `b`; hist = keys of earlier game positions (may be NULL). Returns legal moves. */
int search_set_root(Search *s, const Board *b, const uint64_t *hist, int nhist);
void search_batch(Search *s);         /* one parallelRollouts() call */
Move search_best(const Search *s);    /* most visited root move */
float search_root_q(const Search *s); /* win probability for the side to move */
float search_root_n(const Search *s);
void search_print_stats(const Search *s);

#endif
