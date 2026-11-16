/*
 * Chess rules: board, legal moves, FEN, UCI/SAN notation and the draw rules the
 * Kaggle arena applies (same definitions as python-chess, used by MCTS.py).
 */
#ifndef XC_BOARD_H
#define XC_BOARD_H

#include <stdint.h>

enum { WHITE = 0, BLACK = 1 };
enum { NO_PIECE = 0, PAWN = 1, KNIGHT, BISHOP, ROOK, QUEEN, KING };
#define PIECE(type, color) ((type) | ((color) << 3))
#define PTYPE(p) ((p) & 7)
#define PCOLOR(p) ((p) >> 3)

enum { CASTLE_WK = 1, CASTLE_WQ = 2, CASTLE_BK = 4, CASTLE_BQ = 8 };

/* move = from | to << 6 | promotion piece type << 12 (0 = none). Castling is the
 * king's two-square move (e1g1), as in UCI and python-chess. 0 = no move. */
typedef uint16_t Move;
#define MOVE(from, to, promo) ((Move)((from) | ((to) << 6) | ((promo) << 12)))
#define FROM(m) ((m) & 63)
#define TO(m) (((m) >> 6) & 63)
#define PROMO(m) ((m) >> 12)

#define MAX_MOVES 256

typedef struct {
    uint8_t sq[64];         /* a1 = 0, h1 = 7, a8 = 56 */
    uint8_t stm;            /* side to move */
    uint8_t castle;         /* CASTLE_* bits */
    int8_t ep;              /* en passant target square, -1 if none */
    uint8_t ksq[2];
    int halfmove, fullmove;
} Board;

void board_init_tables(void);
void board_startpos(Board *b);
int board_from_fen(Board *b, const char *fen);       /* 0 on success */
void board_to_fen(const Board *b, char *out);
int gen_legal(const Board *b, Move *moves);           /* returns the count */
void make_move(Board *b, Move m);                     /* m must be legal */
int is_attacked(const Board *b, int sq, int by);
int in_check(const Board *b);
void move_to_uci(Move m, char *out);                  /* "e2e4", "e7e8q" */
Move parse_uci_move(const Board *b, const char *s);   /* 0 if not legal */
Move parse_san(const Board *b, const char *s);        /* 0 if illegal/ambiguous */
void move_to_san(const Board *b, Move m, char *out);
int insufficient_material(const Board *b);            /* python-chess definition */
uint64_t board_key(const Board *b);                   /* position identity for repetitions */
void board_print(const Board *b);

#endif
