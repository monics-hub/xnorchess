#include <iostream>
#include <fstream>
#include <string>

void readNumbersFromFile(const std::string& filename, int numbers[], int size) {
    std::ifstream inputFile(filename); // Open the file
    
    if (!inputFile) {
        std::cerr << "Error opening file!" << std::endl;
        return;
    }
    
    for (int i = 0; i < size; ++i) {
        inputFile >> numbers[i]; // Read numbers from the file into the array
    }
    
    inputFile.close(); // Close the file
}


int main() {
    std::string fen;
    std::getline(std::cin, fen);

    int n_moves;
    std::cin >> n_moves;
    std::cin.ignore();  // to ignore the newline character after the integer input

    std::string legal_moves[n_moves];
    for (int i = 0; i < n_moves; i++) {
        std::getline(std::cin, legal_moves[i]);
    }

    const int size = 1;
    int numbers[size];
    readNumbersFromFile("numbers.txt", numbers, size);
    int my_move = numbers[0];

    std::cout << legal_moves[my_move];
    return 0;
}