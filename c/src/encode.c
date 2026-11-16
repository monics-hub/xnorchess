#include "encode.h"
#include "common.h"

/* encoder.encodePosition plane of a piece (type, colour) */
static const int PLANE_OF[7][2] = {
    {-1, -1}, {0, 1} /* pawn */, {6, 7} /* knight */, {4, 5} /* bishop */,
    {2, 3} /* rook */, {8, 9} /* queen */, {10, 11} /* king */};

int move_index(Move m, int mirror) {
    int from = FROM(m), to = TO(m);
    if (mirror) { from ^= 56; to ^= 56; }
    int fr = from >> 3, ff = from & 7, tr = to >> 3, tf = to & 7;
    int df = tf - ff, dr = tr - fr, plane;
    if (fr == tr && ff < tf) plane = 0 + df;
    else if (fr == tr && ff > tf) plane = 8 - df;
    else if (ff == tf && fr < tr) plane = 16 + dr;
    else if (ff == tf && fr > tr) plane = 24 - dr;
    else if (df == dr && df > 0) plane = 32 + dr;
    else if (df == dr && df < 0) plane = 40 - dr;
    else if (df == -dr && df > 0) plane = 48 + df;
    else if (df == -dr && df < 0) plane = 56 - df;
    else if (df == 1 && dr == 2) plane = 64;
    else if (df == 2 && dr == 1) plane = 65;
    else if (df == 2 && dr == -1) plane = 66;
    else if (df == 1 && dr == -2) plane = 67;
    else if (df == -1 && dr == 2) plane = 68;
    else if (df == -2 && dr == 1) plane = 69;
    else if (df == -2 && dr == -1) plane = 70;
    else plane = 71;                                  /* df == -1 && dr == -2 */
    return plane * 64 + fr * 8 + ff;
}

/* castling bits from the side to move's point of view: bit0 K-side "white",
   bit1 K-side "black", bit2 Q-side "white", bit3 Q-side "black" */
static int view_castle(const Board *b) {
    int wk = !!(b->castle & CASTLE_WK), wq = !!(b->castle & CASTLE_WQ);
    int bk = !!(b->castle & CASTLE_BK), bq = !!(b->castle & CASTLE_BQ);
    if (b->stm == BLACK) { int t = wk; wk = bk; bk = t; t = wq; wq = bq; bq = t; }
    return wk | bk << 1 | wq << 2 | bq << 3;
}

void encode_planes(const Board *b, float *out, int stride) {
    int mirror = b->stm == BLACK;
    for (int p = 0; p < NUM_PLANES; p++) memset(out + (size_t)p * stride, 0, 64 * sizeof(float));
    for (int s = 0; s < 64; s++) {
        uint8_t pc = b->sq[s];
        if (!pc) continue;
        int color = PCOLOR(pc) ^ mirror, sq = mirror ? s ^ 56 : s;
        out[(size_t)PLANE_OF[PTYPE(pc)][color] * stride + sq] = 1.0f;
    }
    int c = view_castle(b);
    for (int bit = 0; bit < 4; bit++)
        if (c >> bit & 1)
            for (int s = 0; s < 64; s++) out[(size_t)(12 + bit) * stride + s] = 1.0f;
}

void pack_record(const Board *b, Move played, int value_white, int ply, Record *r) {
    int mirror = b->stm == BLACK;
    uint8_t code[64];
    memset(r, 0, sizeof *r);
    for (int s = 0; s < 64; s++) {
        uint8_t pc = b->sq[s];
        if (!pc) continue;
        int sq = mirror ? s ^ 56 : s;
        r->occ |= 1ULL << sq;
        code[sq] = (uint8_t)PLANE_OF[PTYPE(pc)][PCOLOR(pc) ^ mirror];
    }
    int k = 0;
    for (int sq = 0; sq < 64; sq++)
        if (r->occ >> sq & 1) { r->pcs[k >> 1] |= (uint8_t)(code[sq] << (4 * (k & 1))); k++; }
    r->policy = (uint16_t)move_index(played, mirror);
    r->value = (int8_t)(mirror ? -value_white : value_white);
    r->castle = (uint8_t)view_castle(b);
    r->ply = (uint16_t)ply;
}

void record_planes(const Record *r, float *out, int stride) {
    for (int p = 0; p < NUM_PLANES; p++) memset(out + (size_t)p * stride, 0, 64 * sizeof(float));
    int k = 0;
    for (int sq = 0; sq < 64; sq++) {
        if (!(r->occ >> sq & 1)) continue;
        int code = (r->pcs[k >> 1] >> (4 * (k & 1))) & 15;
        if (code < 12) out[(size_t)code * stride + sq] = 1.0f;
        k++;
    }
    for (int bit = 0; bit < 4; bit++)
        if (r->castle >> bit & 1)
            for (int s = 0; s < 64; s++) out[(size_t)(12 + bit) * stride + s] = 1.0f;
}
