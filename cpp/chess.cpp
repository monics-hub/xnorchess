// Recives the legal moves and the boards to encode from tree.py
// Should call alpha_net.cpp to get the Value and Policy.
#include <iostream>
#include <string>
#include <unordered_map>
#include <cstring> // For memset
using namespace std;


float*** encodePosition(const string& fen) {
    // Allocate memory for the planes array
    float*** planes = new float**[16];
    for (int i = 0; i < 16; ++i) {
        planes[i] = new float*[8];
        for (int j = 0; j < 8; ++j) {
            planes[i][j] = new float[8];
            memset(planes[i][j], 0, 8 * sizeof(float));
        }
    }

    unordered_map<char, int> piece_map = {
        {'P', 0}, {'p', 1}, {'R', 2}, {'r', 3},
        {'B', 4}, {'b', 5}, {'N', 6}, {'n', 7},
        {'Q', 8}, {'q', 9}, {'K', 10}, {'k', 11}
    };

    string board = fen.substr(0, fen.find(' '));
    string ranks[8];
    size_t start = 0, end = 0;
    int rank_idx = 0;

    while ((end = board.find('/', start)) != string::npos) {
        ranks[rank_idx++] = board.substr(start, end - start);
        start = end + 1;
    }
    ranks[rank_idx] = board.substr(start);

    for (int r = 0; r < 8; r++) {
        int f = 0;
        for (char character : ranks[r]) {
            if (isdigit(character)) {
                f += character - '0';
            } else {
                if (piece_map.find(character) != piece_map.end()) {
                    planes[piece_map[character]][7 - r][f] = 1.0f;
                }
                f++;
            }
        }
    }

    string castling_rights = fen.substr(fen.find(' ') + 1);
    castling_rights = castling_rights.substr(castling_rights.find(' ') + 1);
    castling_rights = castling_rights.substr(0, castling_rights.find(' '));

    if (castling_rights.find('K') != string::npos) {
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                planes[12][i][j] = 1.0f;
            }
        }
    }
    if (castling_rights.find('k') != string::npos) {
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                planes[13][i][j] = 1.0f;
            }
        }
    }
    if (castling_rights.find('Q') != string::npos) {
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                planes[14][i][j] = 1.0f;
            }
        }
    }
    if (castling_rights.find('q') != string::npos) {
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                planes[15][i][j] = 1.0f;
            }
        }
    }

    return planes;
}



int square_to_int(const string& coordinate) {
    char file = coordinate[0];
    int rank = coordinate[1] - '0';
    int value = (rank - 1) * 8 + (file - 'a');
    return value;
}

int square_rank(int square) {
    return square / 8;
}

int square_file(int square) {
    return square % 8;
}

tuple<int, int, int> moveToIdx(const string& move) {
    int from_square = square_to_int(move.substr(0, 2));
    int to_square = square_to_int(move.substr(2, 2));
    int from_rank = square_rank(from_square);
    int from_file = square_file(from_square);
    int to_rank = square_rank(to_square);
    int to_file = square_file(to_square);

    int directionAndDistancePlane;
    if (from_rank == to_rank && from_file < to_file) {
        int directionPlane = 0;
        int distance = to_file - from_file;
        directionAndDistancePlane = directionPlane + distance;
    } else if (from_rank == to_rank && from_file > to_file) {
        int directionPlane = 8;
        int distance = from_file - to_file;
        directionAndDistancePlane = directionPlane + distance;
    } else if (from_file == to_file && from_rank < to_rank) {
        int directionPlane = 16;
        int distance = to_rank - from_rank;
        directionAndDistancePlane = directionPlane + distance;
    } else if (from_file == to_file && from_rank > to_rank) {
        int directionPlane = 24;
        int distance = from_rank - to_rank;
        directionAndDistancePlane = directionPlane + distance;
    } else if (to_file - from_file == to_rank - from_rank && to_file - from_file > 0) {
        int directionPlane = 32;
        int distance = to_rank - from_rank;
        directionAndDistancePlane = directionPlane + distance;
    } else if (to_file - from_file == to_rank - from_rank && to_file - from_file < 0) {
        int directionPlane = 40;
        int distance = from_rank - to_rank;
        directionAndDistancePlane = directionPlane + distance;
    } else if (to_file - from_file == -(to_rank - from_rank) && to_file - from_file > 0) {
        int directionPlane = 48;
        int distance = to_file - from_file;
        directionAndDistancePlane = directionPlane + distance;
    } else if (to_file - from_file == -(to_rank - from_rank) && to_file - from_file < 0) {
        int directionPlane = 56;
        int distance = from_file - to_file;
        directionAndDistancePlane = directionPlane + distance;
    } else if (to_file - from_file == 1 && to_rank - from_rank == 2) {
        directionAndDistancePlane = 64;
    } else if (to_file - from_file == 2 && to_rank - from_rank == 1) {
        directionAndDistancePlane = 65;
    } else if (to_file - from_file == 2 && to_rank - from_rank == -1) {
        directionAndDistancePlane = 66;
    } else if (to_file - from_file == 1 && to_rank - from_rank == -2) {
        directionAndDistancePlane = 67;
    } else if (to_file - from_file == -1 && to_rank - from_rank == 2) {
        directionAndDistancePlane = 68;
    } else if (to_file - from_file == -2 && to_rank - from_rank == 1) {
        directionAndDistancePlane = 69;
    } else if (to_file - from_file == -2 && to_rank - from_rank == -1) {
        directionAndDistancePlane = 70;
    } else if (to_file - from_file == -1 && to_rank - from_rank == -2) {
        directionAndDistancePlane = 71;
    }
    return {directionAndDistancePlane, from_rank, from_file};
}



float*** getLegalMoveMask(string moves[], int size) {
    // Allocate memory for the mask array
    float*** mask = new float**[72];
    for (int i = 0; i < 72; ++i) {
        mask[i] = new float*[8];
        for (int j = 0; j < 8; ++j) {
            mask[i][j] = new float[8];
            memset(mask[i][j], 0, 8 * sizeof(float));
        }
    }
    // Process each move
    for (int i = 0; i < size; ++i) {
        string move = moves[i];
        auto [planeIdx, rankIdx, fileIdx] = moveToIdx(move);
        mask[planeIdx][rankIdx][fileIdx] = 1.0f;
    }
    return mask;
}



int main() {
    return 0;
}