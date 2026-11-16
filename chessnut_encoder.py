import sys, math, yaml
from Chessnut import Game
import numpy as np
import torch

with open('config.yml', 'r') as file:
    config = yaml.safe_load(file)
cuda = config["cuda"]



def encodePosition(game: Game):
    """
    Encodes a chess position as a vector. The first 12 planes represent
    the different pieces. The next 4 represent castling rights.
    Args:
        game (Chessnut.Game(fen)) the position to be encoded.
    Returns:
        planes (numpy.array (16,8,8) float32) the array encoding this position
    """
    planes = np.zeros((16, 8, 8), dtype=np.float32)
    # Mapping pieces to layers in planes
    piece_map = {
        'P': 0, 'p': 1, 'R': 2, 'r': 3,
        'B': 4, 'b': 5, 'N': 6, 'n': 7,
        'Q': 8, 'q': 9, 'K': 10, 'k': 11
    }

    board = game.get_fen().split(' ')[0]
    ranks = board.split('/')
    for r, rank in enumerate(ranks):
        f = 0
        for char in rank:
            if char.isdigit():
                f += int(char)
            else:
                if char in piece_map:
                    planes[piece_map[char], 7 - r, f] = 1.0
                f += 1

    # Castling rights
    castling_rights = game.get_fen().split(' ')[2]
    if 'K' in castling_rights:
        planes[12, :, :] = 1.0
    if 'k' in castling_rights:
        planes[13, :, :] = 1.0
    if 'Q' in castling_rights:
        planes[14, :, :] = 1.0
    if 'q' in castling_rights:
        planes[15, :, :] = 1.0
    return planes



def moveToIdx(move):
    """
    Maps a legal move to an index in (72, 8, 8)
    Each of the 72 planes represents a different direction
    and distance: rook and bishop directions with distance (64 planes)
    and 8 horse directions.
    The location in the plane specifies the start square.
    
    Args:
        move (str) the move in UCI format.

    Returns:
        directionAndDistancePlane (int) the plane the move maps to
        from_rank (int) the move's starting rank
        from_file (int) the move's starting file
    """
    # TODO: change move[:2] to something that includes the possibility of promotion!
    from_square = square_to_int(move[:2])
    to_square = square_to_int(move[2:])
    from_rank = square_rank(from_square)
    from_file = square_file(from_square)
    to_rank =  square_rank(to_square)
    to_file = square_file(to_square)

    if from_rank == to_rank and from_file < to_file:
        directionPlane = 0
        distance = to_file - from_file
        directionAndDistancePlane = directionPlane + distance
    elif from_rank == to_rank and from_file > to_file:
        directionPlane = 8
        distance = from_file - to_file
        directionAndDistancePlane = directionPlane + distance
    elif from_file == to_file and from_rank < to_rank:
        directionPlane = 16
        distance = to_rank - from_rank
        directionAndDistancePlane = directionPlane + distance
    elif from_file == to_file and from_rank > to_rank:
        directionPlane = 24
        distance = from_rank - to_rank
        directionAndDistancePlane = directionPlane + distance
    elif to_file - from_file == to_rank - from_rank and to_file - from_file > 0:
        directionPlane = 32
        distance = to_rank - from_rank
        directionAndDistancePlane = directionPlane + distance
    elif to_file - from_file == to_rank - from_rank and to_file - from_file < 0:
        directionPlane = 40
        distance = from_rank - to_rank
        directionAndDistancePlane = directionPlane + distance
    elif to_file - from_file == -(to_rank - from_rank) and to_file - from_file > 0:
        directionPlane = 48
        distance = to_file - from_file
        directionAndDistancePlane = directionPlane + distance
    elif to_file - from_file == -(to_rank - from_rank) and to_file - from_file < 0:
        directionPlane = 56
        distance = from_file - to_file
        directionAndDistancePlane = directionPlane + distance
    elif to_file - from_file == 1 and to_rank - from_rank == 2:
        directionAndDistancePlane = 64
    elif to_file - from_file == 2 and to_rank - from_rank == 1:
        directionAndDistancePlane = 65
    elif to_file - from_file == 2 and to_rank - from_rank == -1:
        directionAndDistancePlane = 66
    elif to_file - from_file == 1 and to_rank - from_rank == -2:
        directionAndDistancePlane = 67
    elif to_file - from_file == -1 and to_rank - from_rank == 2:
        directionAndDistancePlane = 68
    elif to_file - from_file == -2 and to_rank - from_rank == 1:
        directionAndDistancePlane = 69
    elif to_file - from_file == -2 and to_rank - from_rank == -1:
        directionAndDistancePlane = 70
    elif to_file - from_file == -1 and to_rank - from_rank == -2:
        directionAndDistancePlane = 71
    return directionAndDistancePlane, from_rank, from_file

def square_to_int(coordinate: str) -> int:
    file = coordinate[0]
    rank = int(coordinate[1])
    value = (rank - 1) * 8 + (ord(file) - ord('a') + 1) -1
    return value

def square_rank(square: int) -> int:
    return math.floor(square / 8)

def square_file(square: int) -> int:
    return int(square % 8)



def getLegalMoveMask(moves: list):
    """
    Returns a mask encoding the legal moves.
    Args:
        game (Chessnut.Game) the chess position.
    Returns:
        mask (numpy.array (72, 8, 8) int32) the legal move mask
    """
    mask = np.zeros((72, 8, 8), dtype=np.int32)
    for move in moves:
        planeIdx, rankIdx, fileIdx = moveToIdx(move)
        mask[planeIdx, rankIdx, fileIdx] = 1
    return mask



def mirrorMove(move: str) -> str:
    """
    Mirrors a move vertically.
    INPUT: the move to be flipped in UCI format (e.g., 'e2e4')
    OUTPUT: the mirrored move in UCI format
    """
    # TODO: Change the to_square to include the possibility of promotion
    from_square = move[:2]
    to_square = move[2:]
    new_from_square = mirror_square(from_square)
    new_to_square = mirror_square(to_square)
    return new_from_square + new_to_square

def mirror_square(square: str) -> str:
    """
    INPUT: the square to be mirrored (e.g., 'e2')
    OUTPUT: the mirrored square (e.g., 'e7')
    """
    file = square[0]
    rank = str(9 - int(square[1]))  # Flip the rank vertically
    return file + rank



def encodeTrainingPoint(game: Game, move: str, winner : int):
    """
    Encodes a position, move, and winner as vectors.
    Args:
        game (Chessnut.Game) the chess position.
        move (str) the target move from this position
        winner (int) the winner of the game. -1 means black won,
            0 means draw, 1 means white won.
    Returns:
        positionPlanes (numpy.array shape=(16,8,8) dtype=float32) the encoded position
        moveIdx (int) index of the encoded target move
        winner (float) the winner of the game 
        mask (numpy.array (72, 8, 8) int32) the legal move mask
    """
    #Flip everything if black's turn
    if game.state[0] == 'b':
        fen = game.get_fen()
        game.set_fen(mirror_fen(fen))
        winner *= -1
        move = mirrorMove(move)
    positionPlanes = encodePosition(game)
    planeIdx, rankIdx, fileIdx = moveToIdx(move)
    moveIdx = planeIdx * 64 + rankIdx * 8 + fileIdx
    mask = getLegalMoveMask(game)
    return positionPlanes, moveIdx, float(winner), mask

def mirror_fen(fen: str) -> str:
    parts = fen.split()
    board_rows = parts[0].split('/')
    mirrored_rows = []
    piece_translation = str.maketrans('PNBRQKpnbrqk', 'pnbrqkPNBRQK')
    for row in board_rows[::-1]:
        mirrored_row = ''
        for char in row:
            if char.isdigit():
                mirrored_row += char
            else:
                mirrored_row += char.translate(piece_translation)
        mirrored_rows.append(mirrored_row)
    mirrored_board = '/'.join(mirrored_rows)
    turn = 'w' if parts[1] == 'b' else 'b'
    mirrored_fen = f"{mirrored_board} {turn} {' '.join(parts[2:])}"
    return mirrored_fen



def encodePositionForInference(game):
    """
    Encodes a position as a vector.
    Args:
        game (Chessnut.Game) the chess position.
    Returns:
        positionPlanes (numpy.array shape=(16,8,8) dtype=float32) the encoded position
        mask (numpy.array (72, 8, 8) int32) the legal move mask
    """
    #Flip everything if black's turn
    if game.state[0] == 'b':
        fen = game.get_fen()
        game.set_fen(mirror_fen(fen))
    positionPlanes = encodePosition(game)
    mask = getLegalMoveMask(game)
    return positionPlanes, mask



def decodePolicyOutput(game, policy):
    """
    Decode the policy output from the neural network.
    Args:
        game (Chessnut.Game) the board
        policy (numpy.array) the policy output
    """
    move_probabilities = np.zeros(200, dtype=np.float32)
    num_moves = 0

    for idx, move in enumerate(game.get_moves()):
        #Flip everything if black's turn
        if game.state[0] == 'b':
            fen = game.get_fen()
            game.set_fen(mirror_fen(fen))
        planeIdx, rankIdx, fileIdx = moveToIdx(move)
        moveIdx = planeIdx * 64 + rankIdx * 8 + fileIdx
        move_probabilities[idx] = policy[moveIdx]
        num_moves += 1
    return move_probabilities[:num_moves]



def callNeuralNetwork(game, neuralNetwork):
    """
    Call the neural network on the given position, get the outputs.
    Args:
        game (Chessnut.Game) the chess board
        neuralNetwork (torch.nn.Module) the neural network
    Returns:
        value (float) the value of this position
        move_probabilities (numpy.array (num_moves) float) the move probabilities
    """
    position, mask = encodePositionForInference(game)
    position = torch.from_numpy(position)[None, ...]
    mask = torch.from_numpy(mask)[None, ...]
    if cuda:
        position = position.cuda()
        mask = mask.cuda()
    value, policy = neuralNetwork(position, policyMask=mask)
    value = value.cpu().numpy()[0, 0]
    policy = policy.cpu().numpy()[0]
    move_probabilities = decodePolicyOutput(game, policy)
    return value, move_probabilities



def callNeuralNetworkBatched(boards, neuralNetwork):
    """
    Run neural network on each board given. Return outputs.
    Args:
        boards (list of Chessnut.Game) the input positions
        neuralNetwork (torch.nn.Module) the neural network
    Returns:
        value (numpy.array (num_inputs) float) the value output for each input position
        move_probabilities (numpy.array (num_inputs, 200) float) the move probabilities for each position
    """
    num_inputs = len(boards)
    inputs = torch.zeros((num_inputs, 16, 8, 8), dtype=torch.float32)
    masks = torch.zeros((num_inputs, 72, 8, 8), dtype=torch.float32)
    for i in range(num_inputs):
        position, mask = encodePositionForInference( boards[ i ] )
        inputs[i] = torch.from_numpy(position)
        masks[i] = torch.from_numpy(mask)

    if cuda:
        inputs = inputs.cuda()
        masks = masks.cuda()
    value, policy = neuralNetwork(inputs, policyMask=masks)
    move_probabilities = np.zeros((num_inputs, 200), dtype=np.float32)
    value = value.cpu().numpy().reshape((num_inputs))
    policy = policy.cpu().numpy()

    for i in range(num_inputs):
        move_probabilities_tmp = decodePolicyOutput(boards[i], policy[i])
        move_probabilities[i, : move_probabilities_tmp.shape[0]] = move_probabilities_tmp
    return value, move_probabilities



if __name__ == "__main__":
    np.set_printoptions(threshold=sys.maxsize)
    fen = "rnbqkbnr/pppp1ppp/4p3/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 1"
    fen2 = "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq d6 0 1"
    fen3 = "rnbqkbnr/ppp2ppp/4p3/3P4/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 1"
    move = "b8c6"
    game = Game(fen)
    legal_moves = game.get_moves()
    
    # Test encodePosition(game)
    #result = encodePosition(game)
    
    # Test moveToIdx(move)
    #result = moveToIdx(move)

    # Test getLegalMoveMask(moves)
    print(legal_moves)
    result = getLegalMoveMask(legal_moves)
    #print(result)

    # Test mirrorMove(move)
    #result = mirrorMove(move)

    #Test encodingTrainingPoint:
    #result = encodeTrainingPoint(game, move, -1)