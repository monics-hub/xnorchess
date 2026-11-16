"""
Compact storage of CCRL training positions (written by prepare_ccrl.py).

The old loader expected one game per .pgn file (0.pgn, 1.pgn, ...), but the
CCRL archive has ~8,000 games per file, and replaying a PGN for every training
sample is slow. prepare_ccrl.py replays every game ONCE and stores the sampled
positions here as fixed 32-byte records:

    occ     uint64   occupied squares (bit i = square i, a1 = 0)
    pcs     16 x u8  4-bit plane index (0..11, encoder order P,p,R,r,B,b,N,n,Q,q,K,k)
                     of each occupied square, in ascending square order, low nibble first
    policy  uint16   index of the move played (plane*64 + rank*8 + file), 0..4607
    value   int8     game result for the side to move: +1 win, 0 draw, -1 loss
    castle  uint8    bit0..bit3 = planes 12..15 (K-side W, K-side B, Q-side W, Q-side B)
    ply     uint16   half-move number of the position in its game (diagnostics)
    pad     2 x u8

Positions are stored already flipped to the side to move's point of view, exactly
like encoder.encodeTrainingPoint, so decoding gives the same 16x8x8 planes as
encoder.encodePosition (checked by selftest()).
"""
import numpy as np
import torch

import chess

RECORD = np.dtype([
    ("occ", "<u8"),
    ("pcs", "16u1"),
    ("policy", "<u2"),
    ("value", "i1"),
    ("castle", "u1"),
    ("ply", "<u2"),
    ("pad", "2u1"),
])
assert RECORD.itemsize == 32

# encoder.encodePosition plane order
PLANE_OF = {
    (chess.PAWN, chess.WHITE): 0, (chess.PAWN, chess.BLACK): 1,
    (chess.ROOK, chess.WHITE): 2, (chess.ROOK, chess.BLACK): 3,
    (chess.BISHOP, chess.WHITE): 4, (chess.BISHOP, chess.BLACK): 5,
    (chess.KNIGHT, chess.WHITE): 6, (chess.KNIGHT, chess.BLACK): 7,
    (chess.QUEEN, chess.WHITE): 8, (chess.QUEEN, chess.BLACK): 9,
    (chess.KING, chess.WHITE): 10, (chess.KING, chess.BLACK): 11,
}


def pack(board, policy_index, value, ply):
    """Encode one position (already from the side to move's point of view, i.e.
    white to move after encoder-style mirroring) into a RECORD tuple."""
    occ = int(board.occupied)
    pcs = np.zeros(16, dtype=np.uint8)
    for k, sq in enumerate(chess.scan_forward(occ)):
        piece = board.piece_at(sq)
        code = PLANE_OF[(piece.piece_type, piece.color)]
        pcs[k >> 1] |= code << (4 * (k & 1))
    castle = (int(board.has_kingside_castling_rights(chess.WHITE))
              | int(board.has_kingside_castling_rights(chess.BLACK)) << 1
              | int(board.has_queenside_castling_rights(chess.WHITE)) << 2
              | int(board.has_queenside_castling_rights(chess.BLACK)) << 3)
    return (occ, pcs, policy_index, value, castle, ply, (0, 0))


def unpack(records):
    """Vectorised decoding of a batch of records into (B, 16, 8, 8) float32 planes."""
    B = len(records)
    planes = np.zeros((B, 16 * 64), dtype=np.float32)
    occ_bytes = records["occ"].copy().view(np.uint8).reshape(B, 8)
    bits = np.unpackbits(occ_bytes, axis=1, bitorder="little")      # column j = square j
    rows, squares = np.nonzero(bits)                                 # ascending square per row
    counts = bits.sum(axis=1).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    k = np.arange(len(rows), dtype=np.int64) - starts[rows]
    nib = records["pcs"][rows, k >> 1]
    code = np.where(k & 1, nib >> 4, nib & 0x0F).astype(np.int64)
    planes[rows, code * 64 + squares] = 1.0
    planes = planes.reshape(B, 16, 64)
    castle = records["castle"]
    for bit in range(4):
        planes[(castle >> bit) & 1 == 1, 12 + bit, :] = 1.0
    return planes.reshape(B, 16, 8, 8)


class PreparedPositions:
    """Random access to a prepared .bin file without loading it into RAM."""
    def __init__(self, path):
        self.path = path
        self.data = np.memmap(path, dtype=RECORD, mode="r")

    def __len__(self):
        return len(self.data)

    def batch(self, idx):
        """idx: array of record indices -> (positions, policy targets, value targets)."""
        rec = self.data[np.sort(idx)]
        position = torch.from_numpy(unpack(rec))
        policy = torch.from_numpy(rec["policy"].astype(np.int64))
        value = torch.from_numpy(rec["value"].astype(np.float32)).unsqueeze(1)
        return position, policy, value


def selftest(n_games=30, seed=0):
    """Random games: pack -> unpack must equal encoder.encodePosition exactly."""
    import random
    import encoder
    rnd = random.Random(seed)
    checked = 0
    for _ in range(n_games):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 200:
            move = rnd.choice(list(board.legal_moves))
            b, m = board, move
            if not board.turn:
                b, m = board.mirror(), encoder.mirrorMove(move)
            plane, rank, file = encoder.moveToIdx(m)
            rec = np.array([pack(b, plane * 64 + rank * 8 + file, 0, board.ply())], dtype=RECORD)
            got = unpack(rec)[0]
            want = encoder.encodePosition(b)
            if not np.array_equal(got, want):
                raise AssertionError(f"pack/unpack mismatch at {board.fen()}")
            checked += 1
            board.push(move)
    return checked


if __name__ == "__main__":
    print(f"selftest OK: {selftest()} positions decode exactly like encoder.encodePosition")
