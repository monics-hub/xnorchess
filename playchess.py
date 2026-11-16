import chess
import time
import yaml
import torch
import sys

with open('config.yml', 'r') as file:
    config = yaml.safe_load(file)
xnor_net = config["xnor_net"]
cuda = config["cuda"]
sys.path.append(config["project_dir"])
import MCTS as MCTS
import alpha_net


def tolist(move_generator):
    """
    Change an iterable object of moves to a list of moves.
    Args:
        move_generator (Mainline object) iterable list of moves
    Returns:
        moves (list of chess.Move) list version of the input moves
    """
    moves = []
    for move in move_generator:
        moves.append(move)
    return moves


def main(modelFile, mode, color, num_rollouts, num_threads, fen, verbose):
    #prepare neural network
    alphaZeroNet = alpha_net.AlphaZeroNet(1, 20)
    #toggle for cpu/gpu
    if cuda:
        weights = torch.load(modelFile)
    else:
        weights = torch.load(modelFile, map_location=torch.device('cpu'))
    alphaZeroNet.load_state_dict(weights)

    if cuda:
        alphaZeroNet = alphaZeroNet.cuda()

    for param in alphaZeroNet.parameters():
        param.requires_grad = False

    alphaZeroNet.eval()
   
    #create chess board object
    if fen:
        board = chess.Board(fen)
    else:
        board = chess.Board()

    #play chess moves
    while True:
        if board.is_game_over():
            #If the game is over, output the winner and wait for user input to continue
            print( 'Game over. Winner: {}'.format(board.result()))
            board.reset_board()
            c = input( 'Enter any key to continue ' )

        #Print the current state of the board
        if board.turn:
            print( 'White\'s turn' )
        else:
            print( 'Black\'s turn' )
        print( board )

        if mode == 'h' and board.turn == color:
            #If we are in human mode and it is the humans turn, play the move specified from stdin
            move_list = tolist(board.legal_moves)
            idx = -1

            while not (0 <= idx and idx < len(move_list)):
                string = input('Choose a move')
                for i, move in enumerate(move_list):
                    if str(move) == string:
                        idx = i
                        break
            board.push( move_list[idx])

        else:
            #In all other cases the AI selects the next move
            starttime = time.perf_counter()
            with torch.no_grad():
                root = MCTS.Root(board, alphaZeroNet)
                for i in range(num_rollouts):
                    root.parallelRollouts(board.copy(), alphaZeroNet, num_threads)

            endtime = time.perf_counter()
            elapsed = endtime - starttime
            Q = root.getQ()
            N = root.getN()
            nps = N / elapsed
            same_paths = root.same_paths
       
            if verbose:
                #In verbose mode, print some statistics
                print( root.getStatisticsString() )
                print( 'total rollouts {} Q {:0.3f} duplicate paths {} elapsed {:0.2f} nps {:0.2f}'.format( int( N ), Q, same_paths, elapsed, nps ) )
     
            edge = root.maxNSelect()
            bestmove = edge.getMove()
            print( 'best move {}'.format(str(bestmove)))
            board.push( bestmove )

        if mode == 'p':
            #In profile mode, exit after the first move
            break


def parseColor( colorString ):
    """
    Maps 'w' to True and 'b' to False.
    Args:
        colorString (string) a string representing white or black
    """

    if colorString == 'w' or colorString == 'W':
        return True
    elif colorString == 'b' or colorString == 'B':
        return False
    else:
        print('Unrecognized argument for color')
        exit()



if __name__=='__main__':
    with open('config.yml', 'r') as file:
        config = yaml.safe_load(file)

    model = config["model"]
    mode = config["mode"]
    color = parseColor(config["color"])
    rollouts = config["rollouts"]
    threads = config["threads"]
    fen = config["fen"]
    verbose = config["verbose"]

    main(model, mode, color, rollouts, threads, fen, verbose)