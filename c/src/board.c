#include "board.h"
#include "common.h"

#include <ctype.h>

static int8_t KN[64][8], KNn[64], KG[64][8], KGn[64];
static int8_t RAY[64][8][7], RAYn[64][8];
/* directions 0..3 rook-like (N, S, E, W), 4..7 bishop-like (NE, NW, SE, SW) */
static const int DF[8] = {0, 0, 1, -1, 1, -1, 1, -1};
static const int DR[8] = {1, -1, 0, 0, 1, 1, -1, -1};
static uint64_t Z_PIECE[16][64], Z_SIDE, Z_CASTLE[16], Z_EP[8];
static uint8_t CASTLE_MASK[64];
static int tables_ready;

static const char PIECE_CHARS[] = " PNBRQK  pnbrqk";

void board_init_tables(void) {
    if (tables_ready) return;
    static const int NF[8] = {1, 2, 2, 1, -1, -2, -2, -1}, NR[8] = {2, 1, -1, -2, 2, 1, -1, -2};
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        KNn[s] = KGn[s] = 0;
        for (int i = 0; i < 8; i++) {
            int nf = f + NF[i], nr = r + NR[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) KN[s][KNn[s]++] = nr * 8 + nf;
            nf = f + DF[i], nr = r + DR[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) KG[s][KGn[s]++] = nr * 8 + nf;
        }
        for (int d = 0; d < 8; d++) {
            RAYn[s][d] = 0;
            for (int nf = f + DF[d], nr = r + DR[d]; nf >= 0 && nf < 8 && nr >= 0 && nr < 8;
                 nf += DF[d], nr += DR[d])
                RAY[s][d][RAYn[s][d]++] = nr * 8 + nf;
        }
        CASTLE_MASK[s] = 15;
    }
    CASTLE_MASK[4] &= ~(CASTLE_WK | CASTLE_WQ);
    CASTLE_MASK[7] &= ~CASTLE_WK;
    CASTLE_MASK[0] &= ~CASTLE_WQ;
    CASTLE_MASK[60] &= ~(CASTLE_BK | CASTLE_BQ);
    CASTLE_MASK[63] &= ~CASTLE_BK;
    CASTLE_MASK[56] &= ~CASTLE_BQ;
    Rng r;
    rng_seed(&r, 20251107);
    for (int p = 0; p < 16; p++)
        for (int s = 0; s < 64; s++) Z_PIECE[p][s] = rng_next(&r);
    Z_SIDE = rng_next(&r);
    for (int i = 0; i < 16; i++) Z_CASTLE[i] = rng_next(&r);
    for (int i = 0; i < 8; i++) Z_EP[i] = rng_next(&r);
    tables_ready = 1;
}

static void clean_castling(Board *b) {
    if (b->sq[4] != PIECE(KING, WHITE)) b->castle &= ~(CASTLE_WK | CASTLE_WQ);
    if (b->sq[7] != PIECE(ROOK, WHITE)) b->castle &= ~CASTLE_WK;
    if (b->sq[0] != PIECE(ROOK, WHITE)) b->castle &= ~CASTLE_WQ;
    if (b->sq[60] != PIECE(KING, BLACK)) b->castle &= ~(CASTLE_BK | CASTLE_BQ);
    if (b->sq[63] != PIECE(ROOK, BLACK)) b->castle &= ~CASTLE_BK;
    if (b->sq[56] != PIECE(ROOK, BLACK)) b->castle &= ~CASTLE_BQ;
}

void board_startpos(Board *b) {
    board_from_fen(b, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

int board_from_fen(Board *b, const char *fen) {
    board_init_tables();
    memset(b, 0, sizeof *b);
    b->ep = -1;
    b->fullmove = 1;
    const char *p = fen;
    while (*p == ' ') p++;
    int r = 7, f = 0, kings[2] = {0, 0};
    for (; *p && *p != ' '; p++) {
        if (*p == '/') { r--; f = 0; continue; }
        if (*p >= '1' && *p <= '8') { f += *p - '0'; continue; }
        const char *c = strchr(PIECE_CHARS, *p);
        if (!c || *p == ' ' || r < 0 || f > 7) return -1;
        int piece = (int)(c - PIECE_CHARS);
        b->sq[r * 8 + f] = (uint8_t)piece;
        if (PTYPE(piece) == KING) { b->ksq[PCOLOR(piece)] = r * 8 + f; kings[PCOLOR(piece)]++; }
        f++;
    }
    if (kings[0] != 1 || kings[1] != 1) return -1;
    while (*p == ' ') p++;
    if (*p == 'b') b->stm = BLACK;
    else if (*p == 'w') b->stm = WHITE;
    else return -1;
    p++;
    while (*p == ' ') p++;
    for (; *p && *p != ' '; p++) {
        if (*p == 'K') b->castle |= CASTLE_WK;
        else if (*p == 'Q') b->castle |= CASTLE_WQ;
        else if (*p == 'k') b->castle |= CASTLE_BK;
        else if (*p == 'q') b->castle |= CASTLE_BQ;
    }
    clean_castling(b);
    while (*p == ' ') p++;
    if (*p >= 'a' && *p <= 'h' && p[1] >= '1' && p[1] <= '8') {
        b->ep = (int8_t)((p[1] - '1') * 8 + (p[0] - 'a'));
        p += 2;
    } else if (*p == '-') p++;
    while (*p == ' ') p++;
    if (*p) b->halfmove = atoi(p);
    while (*p && *p != ' ') p++;
    while (*p == ' ') p++;
    if (*p) b->fullmove = atoi(p);
    if (b->fullmove < 1) b->fullmove = 1;
    if (is_attacked(b, b->ksq[!b->stm], b->stm)) return -1;   /* side not to move in check */
    return 0;
}

int is_attacked(const Board *b, int sq, int by) {
    int f = sq & 7, r = sq >> 3;
    int pr = by == WHITE ? r - 1 : r + 1;
    if (pr >= 0 && pr < 8) {
        uint8_t pawn = PIECE(PAWN, by);
        if (f > 0 && b->sq[pr * 8 + f - 1] == pawn) return 1;
        if (f < 7 && b->sq[pr * 8 + f + 1] == pawn) return 1;
    }
    for (int i = 0; i < KNn[sq]; i++)
        if (b->sq[KN[sq][i]] == PIECE(KNIGHT, by)) return 1;
    for (int i = 0; i < KGn[sq]; i++)
        if (b->sq[KG[sq][i]] == PIECE(KING, by)) return 1;
    for (int d = 0; d < 8; d++) {
        for (int i = 0; i < RAYn[sq][d]; i++) {
            uint8_t p = b->sq[RAY[sq][d][i]];
            if (!p) continue;
            if (PCOLOR(p) == by) {
                int t = PTYPE(p);
                if (t == QUEEN || (d < 4 && t == ROOK) || (d >= 4 && t == BISHOP)) return 1;
            }
            break;
        }
    }
    return 0;
}

int in_check(const Board *b) { return is_attacked(b, b->ksq[b->stm], !b->stm); }

static int add_pawn(Move *m, int n, int from, int to, int promotes) {
    if (promotes) {
        m[n++] = MOVE(from, to, QUEEN);
        m[n++] = MOVE(from, to, ROOK);
        m[n++] = MOVE(from, to, BISHOP);
        m[n++] = MOVE(from, to, KNIGHT);
    } else m[n++] = MOVE(from, to, 0);
    return n;
}

static int gen_pseudo(const Board *b, Move *m) {
    int n = 0, us = b->stm, them = !us;
    for (int s = 0; s < 64; s++) {
        uint8_t p = b->sq[s];
        if (!p || PCOLOR(p) != us) continue;
        int t = PTYPE(p), f = s & 7, r = s >> 3;
        if (t == PAWN) {
            int dir = us == WHITE ? 8 : -8, last = us == WHITE ? 6 : 1, start = us == WHITE ? 1 : 6;
            int to = s + dir;
            if (!b->sq[to]) {
                n = add_pawn(m, n, s, to, r == last);
                if (r == start && !b->sq[to + dir]) m[n++] = MOVE(s, to + dir, 0);
            }
            for (int df = -1; df <= 1; df += 2) {
                if (f + df < 0 || f + df > 7) continue;
                int c = to + df;
                if ((b->sq[c] && PCOLOR(b->sq[c]) == them) || c == b->ep) n = add_pawn(m, n, s, c, r == last);
            }
        } else if (t == KNIGHT || t == KING) {
            int8_t (*tab)[8] = t == KNIGHT ? KN : KG;
            int cnt = t == KNIGHT ? KNn[s] : KGn[s];
            for (int i = 0; i < cnt; i++) {
                int to = tab[s][i];
                if (!b->sq[to] || PCOLOR(b->sq[to]) == them) m[n++] = MOVE(s, to, 0);
            }
            if (t == KING) {
                int base = us == WHITE ? 0 : 56;
                int kbit = us == WHITE ? CASTLE_WK : CASTLE_BK, qbit = us == WHITE ? CASTLE_WQ : CASTLE_BQ;
                uint8_t rook = PIECE(ROOK, us);
                if (s == base + 4 && (b->castle & (kbit | qbit)) && !is_attacked(b, s, them)) {
                    if ((b->castle & kbit) && !b->sq[base + 5] && !b->sq[base + 6] &&
                        b->sq[base + 7] == rook && !is_attacked(b, base + 5, them))
                        m[n++] = MOVE(s, base + 6, 0);
                    if ((b->castle & qbit) && !b->sq[base + 1] && !b->sq[base + 2] && !b->sq[base + 3] &&
                        b->sq[base] == rook && !is_attacked(b, base + 3, them))
                        m[n++] = MOVE(s, base + 2, 0);
                }
            }
        } else {
            int d0 = t == ROOK ? 0 : t == BISHOP ? 4 : 0, d1 = t == BISHOP ? 8 : t == ROOK ? 4 : 8;
            for (int d = d0; d < d1; d++)
                for (int i = 0; i < RAYn[s][d]; i++) {
                    int to = RAY[s][d][i];
                    if (!b->sq[to]) { m[n++] = MOVE(s, to, 0); continue; }
                    if (PCOLOR(b->sq[to]) == them) m[n++] = MOVE(s, to, 0);
                    break;
                }
        }
    }
    return n;
}

void make_move(Board *b, Move m) {
    int from = FROM(m), to = TO(m), promo = PROMO(m), us = b->stm;
    uint8_t p = b->sq[from], cap = b->sq[to];
    b->halfmove++;
    if (PTYPE(p) == PAWN || cap) b->halfmove = 0;
    if (PTYPE(p) == PAWN && to == b->ep && !cap) b->sq[to + (us == WHITE ? -8 : 8)] = 0;
    b->sq[to] = promo ? (uint8_t)PIECE(promo, us) : p;
    b->sq[from] = 0;
    if (PTYPE(p) == KING) {
        b->ksq[us] = (uint8_t)to;
        if (to - from == 2) { b->sq[from + 1] = b->sq[from + 3]; b->sq[from + 3] = 0; }
        else if (from - to == 2) { b->sq[from - 1] = b->sq[from - 4]; b->sq[from - 4] = 0; }
    }
    b->ep = -1;
    if (PTYPE(p) == PAWN && (to - from == 16 || from - to == 16)) b->ep = (int8_t)((from + to) / 2);
    b->castle &= CASTLE_MASK[from] & CASTLE_MASK[to];
    if (us == BLACK) b->fullmove++;
    b->stm ^= 1;
}

int gen_legal(const Board *b, Move *moves) {
    Move pseudo[MAX_MOVES];
    int n = gen_pseudo(b, pseudo), out = 0, us = b->stm;
    for (int i = 0; i < n; i++) {
        Board c = *b;
        make_move(&c, pseudo[i]);
        if (!is_attacked(&c, c.ksq[us], !us)) moves[out++] = pseudo[i];
    }
    return out;
}

static int has_legal_ep(const Board *b) {
    if (b->ep < 0) return 0;
    int us = b->stm, ep = b->ep, f = ep & 7;
    int from_rank_sq = ep + (us == WHITE ? -8 : 8);
    for (int df = -1; df <= 1; df += 2) {
        if (f + df < 0 || f + df > 7) continue;
        int from = from_rank_sq + df;
        if (b->sq[from] != PIECE(PAWN, us)) continue;
        Board c = *b;
        make_move(&c, MOVE(from, ep, 0));
        if (!is_attacked(&c, c.ksq[us], !us)) return 1;
    }
    return 0;
}

uint64_t board_key(const Board *b) {
    uint64_t k = b->stm ? Z_SIDE : 0;
    for (int s = 0; s < 64; s++)
        if (b->sq[s]) k ^= Z_PIECE[b->sq[s]][s];
    k ^= Z_CASTLE[b->castle];
    if (has_legal_ep(b)) k ^= Z_EP[b->ep & 7];
    return k;
}

void board_to_fen(const Board *b, char *out) {
    char *o = out;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            uint8_t p = b->sq[r * 8 + f];
            if (!p) { empty++; continue; }
            if (empty) *o++ = (char)('0' + empty), empty = 0;
            *o++ = PIECE_CHARS[p];
        }
        if (empty) *o++ = (char)('0' + empty);
        if (r) *o++ = '/';
    }
    *o++ = ' ';
    *o++ = b->stm ? 'b' : 'w';
    *o++ = ' ';
    if (!b->castle) *o++ = '-';
    if (b->castle & CASTLE_WK) *o++ = 'K';
    if (b->castle & CASTLE_WQ) *o++ = 'Q';
    if (b->castle & CASTLE_BK) *o++ = 'k';
    if (b->castle & CASTLE_BQ) *o++ = 'q';
    *o++ = ' ';
    if (has_legal_ep(b)) { *o++ = (char)('a' + (b->ep & 7)); *o++ = (char)('1' + (b->ep >> 3)); }
    else *o++ = '-';
    sprintf(o, " %d %d", b->halfmove, b->fullmove);
}

void move_to_uci(Move m, char *out) {
    static const char PROMO_CHARS[] = "  nbrq";
    out[0] = (char)('a' + (FROM(m) & 7));
    out[1] = (char)('1' + (FROM(m) >> 3));
    out[2] = (char)('a' + (TO(m) & 7));
    out[3] = (char)('1' + (TO(m) >> 3));
    out[4] = PROMO(m) ? PROMO_CHARS[PROMO(m)] : 0;
    out[5] = 0;
}

Move parse_uci_move(const Board *b, const char *s) {
    Move moves[MAX_MOVES];
    int n = gen_legal(b, moves);
    char want[8], buf[8];
    snprintf(want, sizeof want, "%s", s);
    for (char *c = want; *c; c++) *c = (char)tolower((unsigned char)*c);
    for (int i = 0; i < n; i++) {
        move_to_uci(moves[i], buf);
        if (!strcmp(buf, want)) return moves[i];
    }
    return 0;
}

static int piece_from_letter(char c) {
    switch (c) {
    case 'N': return KNIGHT;
    case 'B': return BISHOP;
    case 'R': return ROOK;
    case 'Q': return QUEEN;
    case 'K': return KING;
    default: return 0;
    }
}

Move parse_san(const Board *b, const char *s) {
    char buf[16];
    size_t len = strlen(s);
    if (len == 0 || len >= sizeof buf) return 0;
    memcpy(buf, s, len + 1);
    while (len && strchr("+#!?", buf[len - 1])) buf[--len] = 0;
    Move moves[MAX_MOVES];
    int n = gen_legal(b, moves);
    if (!strcmp(buf, "O-O") || !strcmp(buf, "0-0") || !strcmp(buf, "O-O-O") || !strcmp(buf, "0-0-0")) {
        int k = b->ksq[b->stm], to = len == 3 ? k + 2 : k - 2;
        for (int i = 0; i < n; i++)
            if (FROM(moves[i]) == k && TO(moves[i]) == to && PTYPE(b->sq[k]) == KING) return moves[i];
        return 0;
    }
    int piece = PAWN;
    char *p = buf;
    if (piece_from_letter(*p) && *p != 0) { piece = piece_from_letter(*p); p++; }
    int promo = 0;
    char *eq = strchr(p, '=');
    if (eq) {
        promo = piece_from_letter(eq[1]);
        if (!promo || promo == KING) return 0;
        *eq = 0;
    } else if (piece == PAWN && strlen(p) >= 3 && piece_from_letter(p[strlen(p) - 1]) &&
               isdigit((unsigned char)p[strlen(p) - 2])) {
        promo = piece_from_letter(p[strlen(p) - 1]);
        if (promo == KING) return 0;
        p[strlen(p) - 1] = 0;
    }
    size_t pl = strlen(p);
    if (pl < 2) return 0;
    char tf = p[pl - 2], tr = p[pl - 1];
    if (tf < 'a' || tf > 'h' || tr < '1' || tr > '8') return 0;
    int to = (tr - '1') * 8 + (tf - 'a');
    int dfile = -1, drank = -1;
    for (size_t i = 0; i + 2 < pl; i++) {
        char c = p[i];
        if (c == 'x' || c == '-' || c == ':') continue;
        if (c >= 'a' && c <= 'h') dfile = c - 'a';
        else if (c >= '1' && c <= '8') drank = c - '1';
        else return 0;
    }
    Move found = 0;
    int count = 0;
    for (int i = 0; i < n; i++) {
        Move m = moves[i];
        int from = FROM(m);
        if (TO(m) != to || PTYPE(b->sq[from]) != piece || PROMO(m) != promo) continue;
        if (dfile >= 0 && (from & 7) != dfile) continue;
        if (drank >= 0 && (from >> 3) != drank) continue;
        found = m;
        count++;
    }
    return count == 1 ? found : 0;
}

void move_to_san(const Board *b, Move m, char *out) {
    static const char LETTERS[] = "  NBRQK";
    int from = FROM(m), to = TO(m), piece = PTYPE(b->sq[from]);
    char *o = out;
    if (piece == KING && (to - from == 2 || from - to == 2)) {
        o += sprintf(o, to > from ? "O-O" : "O-O-O");
    } else {
        int capture = b->sq[to] || (piece == PAWN && to == b->ep);
        if (piece != PAWN) {
            *o++ = LETTERS[piece];
            Move moves[MAX_MOVES];
            int n = gen_legal(b, moves), others = 0, same_file = 0, same_rank = 0;
            for (int i = 0; i < n; i++) {
                int f2 = FROM(moves[i]);
                if (f2 == from || TO(moves[i]) != to || PTYPE(b->sq[f2]) != piece) continue;
                others++;
                if ((f2 & 7) == (from & 7)) same_file++;
                if ((f2 >> 3) == (from >> 3)) same_rank++;
            }
            if (others) {
                if (!same_file) *o++ = (char)('a' + (from & 7));
                else if (!same_rank) *o++ = (char)('1' + (from >> 3));
                else { *o++ = (char)('a' + (from & 7)); *o++ = (char)('1' + (from >> 3)); }
            }
        } else if (capture) *o++ = (char)('a' + (from & 7));
        if (capture) *o++ = 'x';
        *o++ = (char)('a' + (to & 7));
        *o++ = (char)('1' + (to >> 3));
        if (PROMO(m)) { *o++ = '='; *o++ = LETTERS[PROMO(m)]; }
    }
    Board c = *b;
    make_move(&c, m);
    if (in_check(&c)) {
        Move moves[MAX_MOVES];
        *o++ = gen_legal(&c, moves) ? '+' : '#';
    }
    *o = 0;
}

static int side_insufficient(const Board *b, int color) {
    int own = 0, own_knights = 0, own_bishops = 0, opp_minor_rook = 0;
    int pawns = 0, knights = 0, dark_bishops = 0, light_bishops = 0;
    for (int s = 0; s < 64; s++) {
        uint8_t p = b->sq[s];
        if (!p) continue;
        int t = PTYPE(p), c = PCOLOR(p);
        if (t == PAWN) pawns++;
        if (t == KNIGHT) knights++;
        if (t == BISHOP) {
            if ((((s >> 3) + (s & 7)) & 1) == 0) dark_bishops++;
            else light_bishops++;
        }
        if (c == color) {
            own++;
            if (t == PAWN || t == ROOK || t == QUEEN) return 0;
            if (t == KNIGHT) own_knights++;
            if (t == BISHOP) own_bishops++;
        } else if (t != KING && t != QUEEN) opp_minor_rook++;
    }
    if (own_knights) return own <= 2 && !opp_minor_rook;
    if (own_bishops) return (!dark_bishops || !light_bishops) && !pawns && !knights;
    return 1;
}

int insufficient_material(const Board *b) {
    return side_insufficient(b, WHITE) && side_insufficient(b, BLACK);
}

void board_print(const Board *b) {
    for (int r = 7; r >= 0; r--) {
        for (int f = 0; f < 8; f++) {
            uint8_t p = b->sq[r * 8 + f];
            printf("%c%s", p ? PIECE_CHARS[p] : '.', f < 7 ? " " : "\n");
        }
    }
}
