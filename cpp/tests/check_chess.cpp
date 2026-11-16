#include <iostream>
#include <string>
#include <unordered_map>
#include <cstring> // For memset
using namespace std;


int main() {
    string fen = "rnbqkbnr/pppp1ppp/4p3/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 1";
    string move = "b8c6";
    string legal_moves[] = {"b8a6", "b8c6", "d8e7", "d8f6", "d8g5", "d8h4", "e8e7", 
    "f8e7", "f8d6", "f8c5", "f8b4", "f8a3", "g8e7", "g8f6", "g8h6", "a7a6", "a7a5", 
    "b7b6", "b7b5", "c7c6", "c7c5", "d7d6", "d7d5", "f7f6", "f7f5", "g7g6", "g7g5", 
    "h7h6", "h7h5", "e6e5"};
    int size = sizeof(legal_moves) / sizeof(legal_moves[0]);
    
    /*
    // Test encodePosition(fen)
    float*** planes = encodePosition(fen);
    for (int i = 0; i < 16; ++i) {
        cout << "Plane " << i << ":" << endl;
        for (int j = 0; j < 8; ++j) {
            for (int k = 0; k < 8; ++k) {
                cout << planes[i][j][k] << " ";
            }
            cout << endl;
        }
        cout << endl;
    }
    // Deallocate memory
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 8; ++j) {
            delete[] planes[i][j];
        }
        delete[] planes[i];
    }
    delete[] planes;
    

    // Test moveToIdX
    /*
    auto [directionAndDistancePlane, from_rank, from_file] = moveToIdx(move);
    cout << "Direction and Distance Plane: " << directionAndDistancePlane << endl;
    cout << "From Rank: " << from_rank << endl;
    cout << "From File: " << from_file << endl;


    // Test getLegalMoveMask()
    float*** mask = getLegalMoveMask(moves, size);
    // Print the mask 
    for (int i = 0; i < 72; ++i) {
        cout << "Plane " << i << ":" << endl;
        for (int j = 0; j < 8; ++j) {
            for (int k = 0; k < 8; ++k) {
                cout << mask[i][j][k] << " ";
            }
            cout << endl;
        }
        cout << endl;
    }
    // Deallocate memory
    for (int i = 0; i < 72; ++i) {
        for (int j = 0; j < 8; j++) {
            delete[] mask[i][j];
        }
        delete[] mask[i];
    }
    delete[] mask;
    */
    return 0;
}