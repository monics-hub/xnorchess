
from Chessnut import Game
import tree

def chess_bot(obs):
    game = Game(obs)
    board = str(game)
    moves = list(game.get_moves())
    root = tree.Root(board, moves)
    root.rollout(board.copy(), moves)
    edge = root.maxNSelect()
    bestmove = edge.getMove()
    return bestmove