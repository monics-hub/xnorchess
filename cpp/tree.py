import math
import subprocess


def call_neuronal_network(board, moves):
    n_moves = int(len(moves))
    input_args = [board, n_moves]
    for move in moves:
        input_args.append(move)
    cpp = subprocess.run(["chess.exe"], 
                        input='\n'.join(map(str, input_args)) + '\n',
                        encoding='utf-8',
                        capture_output=True,
                        check=True)
    value, move_probabilities = cpp.stdout.split()
    return value, move_probabilities



class Node:
    def __init__(self, board, new_Q, move_probabilities):
        self.N = 1.
        self.sum_Q = new_Q
        self.edges = []
        for idx, move in enumerate( board.legal_moves ):
            edge = Edge( move, move_probabilities[ idx ] )
            self.edges.append( edge )

    def getN(self):
        return self.N

    def getQ(self):
        return self.sum_Q / self.N
    
    def UCTSelect(self):
        max_uct = -1000.
        max_edge = None
        for edge in self.edges:
            Q = edge.getQ()
            N_c = edge.getN()
            P = edge.getP()
            C = 1.5
            uct = Q + P * C * math.sqrt(self.N) / (1 + N_c)
            if max_uct < uct:
                max_uct = uct
                max_edge = edge
        return max_edge
    
    def maxNSelect(self):
        max_N = -1
        max_edge = None
        for edge in self.edges:
            N = edge.getN()
            if max_N < N:
                max_N = N
                max_edge = edge
        return max_edge

    def isTerminal(self):
        return len( self.edges ) == 0



class Edge:
    def __init__( self, move, move_probability ):
        self.move = move
        self.P = move_probability
        self.child = None
        self.virtualLosses = 0.

    def has_child(self):
        return self.child != None

    def getN(self):
        if self.has_child():
            return self.child.N + self.virtualLosses
        else:
            return 0. + self.virtualLosses

    def getQ(self):
        if self.has_child():
            return 1. - ((self.child.sum_Q + self.virtualLosses) / (self.child.N + self.virtualLosses))
        else:
            return 0.

    def getP(self):
        return self.P

    def expand(self, board, new_Q, move_probabilities):
        if self.child == None:
            self.child = Node( board, new_Q, move_probabilities )
            return True
        else:
            return False

    def getChild(self):
        return self.child

    def getMove(self):
        return self.move

    def addVirtualLoss(self):
        self.virtualLosses += 1

    def clearVirtualLoss(self):
        self.virtualLosses = 0.
   


class Root(Node):
    def __init__(self, board, moves):
        value, move_probabilities = call_neuronal_network(board, moves)
        Q = value / 2. + 0.5
        super().__init__(board, Q, move_probabilities)
        self.same_paths = 0


    def selectTask(self, board, node_path, edge_path):
        cNode = self
        while True:
            node_path.append(cNode)
            cEdge = cNode.UCTSelect()
            edge_path.append(cEdge)
            if cEdge == None:
                assert cNode.isTerminal()
                break
            cEdge.addVirtualLoss()
            board.push( cEdge.getMove() )
            if not cEdge.has_child():
                break
            cNode = cEdge.getChild()


    def rollout(self, board, moves):
        node_path = []
        edge_path = []
        self.selectTask(board, node_path, edge_path)
        edge = edge_path[-1]

        if edge != None:
            value, move_probabilities = call_neuronal_network(board, moves)
            new_Q = value / 2. + 0.5
            edge.expand(board, new_Q, move_probabilities)
            new_Q = 1. - new_Q

        else:
            if board.result() == "1-0":
                winner = 1
            elif board.result()== "1/2-1/2":
                winner = 0
            elif board.result() == "0-1":
                winner = -1
            if not board.turn:
                winner *= -1
            new_Q = float(winner) / 2. + 0.5
        last_node_idx = len(node_path) - 1
            
        for i in range(last_node_idx, -1, -1):
            node = node_path[i]
            node.N += 1
            if ( last_node_idx - i ) % 2 == 0:
                node.sum_Q += new_Q
            else:
                node.sum_Q += 1. - new_Q
        if edge != None:
            edge.clearVirtualLoss()