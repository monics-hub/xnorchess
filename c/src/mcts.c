#include "mcts.h"
#include "common.h"
#include "encode.h"

#include <math.h>

#define MAX_DEPTH 512
#define MAX_BATCH 64

typedef struct {
    Board board;
    int node_path[MAX_DEPTH + 1], edge_path[MAX_DEPTH + 1];
    int depth;                 /* number of nodes in node_path */
    uint64_t keys[MAX_DEPTH];  /* keys of the positions after each move of the path */
    Move moves[MAX_MOVES];
    int nmoves;
    int kind;                  /* 0 network, 1 terminal leaf (draw/mate), 2 stopped at a terminal node */
    float leaf_q;              /* terminal: value for the side to move at the leaf */
    float priors[MAX_MOVES];
    float value;
} Rollout;

static Rollout R[MAX_BATCH];
static uint16_t stamp[POLICY_SIZE];
static uint16_t stamp_gen;

void search_init(Search *s, Net *net, int batch, size_t memory_bytes) {
    memset(s, 0, sizeof *s);
    s->net = net;
    s->batch = batch < 1 ? 1 : batch > MAX_BATCH ? MAX_BATCH : batch;
    if (s->batch > net->maxB) s->batch = net->maxB;
    /* ~35 edges per node on average: split the pool accordingly */
    size_t per_node = sizeof(Node) + 36 * sizeof(Edge);
    s->maxn = (long)(memory_bytes / per_node);
    if (s->maxn < 64) s->maxn = 64;
    s->maxe = (long)((memory_bytes - s->maxn * sizeof(Node)) / sizeof(Edge));
    if (s->maxe < MAX_MOVES * 4) s->maxe = MAX_MOVES * 4;
    s->nodes = xmalloc(s->maxn * sizeof(Node));
    s->edges = xmalloc(s->maxe * sizeof(Edge));
}

/* network call for k positions: value (tanh, side to move) and priors = softmax of
   the policy logits over the legal moves' indices (encoder.callNeuralNetworkBatched) */
static void evaluate(Search *s, Rollout **list, int k) {
    Net *net = s->net;
    int N = k * 64;
    for (int i = 0; i < k; i++) encode_planes(&list[i]->board, net->in + i * 64, N);
    net_forward(net, k, 0);
    for (int i = 0; i < k; i++) {
        Rollout *r = list[i];
        r->value = net->value[i];
        int mirror = r->board.stm == BLACK, idx[MAX_MOVES];
        float mx = -INFINITY;
        for (int j = 0; j < r->nmoves; j++) {
            idx[j] = move_index(r->moves[j], mirror);
            float l = net_logit(net, i, idx[j]);
            if (l > mx) mx = l;
        }
        if (++stamp_gen == 0) { memset(stamp, 0, sizeof stamp); stamp_gen = 1; }
        double sum = 0;
        for (int j = 0; j < r->nmoves; j++) {
            if (stamp[idx[j]] == stamp_gen) continue;     /* under-promotions share an index */
            stamp[idx[j]] = stamp_gen;
            sum += exp(net_logit(net, i, idx[j]) - mx);
        }
        for (int j = 0; j < r->nmoves; j++)
            r->priors[j] = (float)(exp(net_logit(net, i, idx[j]) - mx) / sum);
    }
}

static long new_node(Search *s, float q, const Move *moves, const float *priors, int nm) {
    if (s->nn >= s->maxn || s->ne + nm > s->maxe) { s->full = 1; return -1; }
    long id = s->nn++;
    Node *n = &s->nodes[id];
    n->N = 1.0f;
    n->sumQ = q;
    n->edge0 = (int32_t)s->ne;
    n->nedges = (int16_t)nm;
    for (int j = 0; j < nm; j++) {
        Edge *e = &s->edges[s->ne++];
        e->move = moves[j];
        e->P = priors[j];
        e->child = -1;
        e->vloss = 0;
    }
    return id;
}

int search_set_root(Search *s, const Board *b, const uint64_t *hist, int nhist) {
    s->nn = s->ne = 0;
    s->full = 0;
    s->same_paths = 0;
    s->root = *b;
    if (nhist > HIST_MAX - 1) { hist += nhist - (HIST_MAX - 1); nhist = HIST_MAX - 1; }
    if (nhist > 0 && hist) memcpy(s->hist, hist, nhist * sizeof(uint64_t));
    else nhist = 0;
    s->hist[nhist++] = board_key(b);
    s->nhist = nhist;
    Rollout *r = &R[0];
    r->board = *b;
    r->nmoves = gen_legal(b, r->moves);
    if (!r->nmoves) return 0;
    evaluate(s, &r, 1);
    new_node(s, r->value / 2.0f + 0.5f, r->moves, r->priors, r->nmoves);
    return r->nmoves;
}

static int uct_select(const Search *s, long node) {
    const Node *nd = &s->nodes[node];
    float sqrtN = sqrtf(nd->N), max_uct = -1000.0f;
    int best = -1;
    for (int i = 0; i < nd->nedges; i++) {
        const Edge *e = &s->edges[nd->edge0 + i];
        float Q = 0.0f, Nc = e->vloss;
        if (e->child >= 0) {
            const Node *c = &s->nodes[e->child];
            Q = 1.0f - (c->sumQ + e->vloss) / (c->N + e->vloss);
            Nc = c->N + e->vloss;
        }
        float uct = Q + e->P * 1.5f * sqrtN / (1.0f + Nc);
        if (max_uct < uct) { max_uct = uct; best = nd->edge0 + i; }
    }
    return best;
}

/* threefold repetition (python-chess is_repetition(3)) over game history + path */
static int repetition3(const Search *s, const Rollout *r) {
    int m = r->depth;                         /* moves played from the root */
    int total = s->nhist + m;                 /* positions in game history + path; last = leaf */
    uint64_t key = r->keys[m - 1];
    int count = 1;
    for (int dist = 2; dist <= r->board.halfmove && dist <= total - 1; dist += 2) {
        int i = total - 1 - dist;
        uint64_t k = i < s->nhist ? s->hist[i] : r->keys[i - s->nhist];
        if (k == key && ++count >= 3) return 1;
    }
    return 0;
}

static void select_path(Search *s, Rollout *r) {
    r->board = s->root;
    r->depth = 0;
    long node = 0;
    for (;;) {
        r->node_path[r->depth] = (int)node;
        int e = uct_select(s, node);
        r->edge_path[r->depth++] = e;
        if (e < 0) return;                        /* terminal node */
        Edge *edge = &s->edges[e];
        edge->vloss++;
        make_move(&r->board, edge->move);
        r->keys[r->depth - 1] = board_key(&r->board);
        if (edge->child < 0 || r->depth >= MAX_DEPTH) return;
        node = edge->child;
    }
}

void search_batch(Search *s) {
    Rollout *need[MAX_BATCH];
    int k = 0;
    for (int i = 0; i < s->batch; i++) {
        Rollout *r = &R[i];
        select_path(s, r);
        int e = r->edge_path[r->depth - 1];
        if (e < 0) { r->kind = 2; continue; }
        if (insufficient_material(&r->board) || r->board.halfmove >= 100 || repetition3(s, r)) {
            r->kind = 1;
            r->leaf_q = 0.5f;
            continue;
        }
        r->nmoves = gen_legal(&r->board, r->moves);
        if (!r->nmoves) {                         /* checkmate (0) or stalemate (0.5) */
            r->kind = 1;
            r->leaf_q = in_check(&r->board) ? 0.0f : 0.5f;
            continue;
        }
        r->kind = 0;
        need[k++] = r;
    }
    if (k) evaluate(s, need, k);

    for (int i = 0; i < s->batch; i++) {
        Rollout *r = &R[i];
        int e = r->edge_path[r->depth - 1];
        float new_q;
        if (r->kind == 2) {
            /* stopped at a node without moves (MCTS.terminalQ): 0 if checkmated, else 0.5 */
            Move tmp[MAX_MOVES];
            new_q = (in_check(&r->board) && !gen_legal(&r->board, tmp)) ? 0.0f : 0.5f;
        } else {
            float q = r->kind == 1 ? r->leaf_q : r->value / 2.0f + 0.5f;
            Edge *edge = &s->edges[e];
            if (edge->child < 0) {
                long id = r->kind == 1 ? new_node(s, q, NULL, NULL, 0)
                                       : new_node(s, q, r->moves, r->priors, r->nmoves);
                if (id >= 0) edge->child = (int32_t)id;
                else s->same_paths++;
            } else s->same_paths++;
            new_q = 1.0f - q;
        }
        int last = r->depth - 1;
        for (int j = last; j >= 0; j--) {
            Node *n = &s->nodes[r->node_path[j]];
            n->N += 1.0f;
            n->sumQ += ((last - j) % 2 == 0) ? new_q : 1.0f - new_q;
        }
        for (int j = 0; j < r->depth; j++)
            if (r->edge_path[j] >= 0) s->edges[r->edge_path[j]].vloss = 0;
    }
}

Move search_best(const Search *s) {
    const Node *root = &s->nodes[0];
    float maxN = -1;
    Move best = 0;
    for (int i = 0; i < root->nedges; i++) {
        const Edge *e = &s->edges[root->edge0 + i];
        float n = (e->child >= 0 ? s->nodes[e->child].N : 0.0f) + e->vloss;
        if (maxN < n) { maxN = n; best = e->move; }
    }
    return best;
}

float search_root_q(const Search *s) { return s->nodes[0].sumQ / s->nodes[0].N; }
float search_root_n(const Search *s) { return s->nodes[0].N; }

void search_print_stats(const Search *s) {
    const Node *root = &s->nodes[0];
    int order[MAX_MOVES], n = root->nedges;
    float Ns[MAX_MOVES];
    for (int i = 0; i < n; i++) {
        const Edge *e = &s->edges[root->edge0 + i];
        order[i] = i;
        Ns[i] = (e->child >= 0 ? s->nodes[e->child].N : 0.0f) + e->vloss;
    }
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && Ns[order[j]] > Ns[order[j - 1]]; j--) {
            int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t;
        }
    printf("|%-10s|%10s|%10s|%10s|%10s|\n", "   move", "P", "N", "Q", "UCT");
    float sqrtN = sqrtf(root->N);
    for (int k = 0; k < n; k++) {
        const Edge *e = &s->edges[root->edge0 + order[k]];
        float Q = 0, Nc = e->vloss;
        if (e->child >= 0) {
            const Node *c = &s->nodes[e->child];
            Q = 1.0f - (c->sumQ + e->vloss) / (c->N + e->vloss);
            Nc = c->N + e->vloss;
        }
        char u[8];
        move_to_uci(e->move, u);
        printf("|%-10s|%10.4f|%10.4f|%10.4f|%10.4f|\n", u, e->P, Nc, Q,
               Q + e->P * 1.5f * sqrtN / (1.0f + Nc));
    }
}
