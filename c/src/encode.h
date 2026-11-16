/*
 * Network input/output encoding, identical to encoder.py and CCRLDataset.py:
 *   - 16 input planes of 8x8 (12 piece planes P,p,R,r,B,b,N,n,Q,q,K,k + 4 castling
 *     planes), always from the side to move's point of view (black to move ->
 *     board mirrored vertically with colours swapped, like chess.Board.mirror()).
 *   - 4608 move indices = plane * 64 + rank * 8 + file (encoder.moveToIdx).
 *   - 32-byte training records shared with the Python pipeline (data/ccrl/train.bin, test.bin).
 */
#ifndef XC_ENCODE_H
#define XC_ENCODE_H

#include "board.h"

#define NUM_PLANES 16
#define NUM_MOVE_PLANES 72
#define POLICY_SIZE (NUM_MOVE_PLANES * 64)

typedef struct __attribute__((packed)) {
    uint64_t occ;        /* occupied squares (already from the side to move's view) */
    uint8_t pcs[16];     /* 4-bit plane index per occupied square, ascending, low nibble first */
    uint16_t policy;     /* index of the move played */
    int8_t value;        /* +1 win / 0 draw / -1 loss for the side to move */
    uint8_t castle;      /* bit0..3 = planes 12..15 */
    uint16_t ply;        /* half-move number in its game */
    uint8_t pad[2];
} Record;

_Static_assert(sizeof(Record) == 32, "Record must be 32 bytes");

int move_index(Move m, int mirror);                       /* 0..4607 */
void encode_planes(const Board *b, float *out, int stride); /* plane p at out[p*stride + sq], 0/1 */
void pack_record(const Board *b, Move played, int value_white, int ply, Record *r);
void record_planes(const Record *r, float *out, int stride);

#endif
