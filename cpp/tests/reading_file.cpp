#include <iostream>
#include <fstream>
#include <bitset>

void readCharactersFromFile(const std::string& filename, char* input, std::size_t size) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Unable to open file!" << std::endl;
        return;
    }

    for (std::size_t i = 0; i < size && file.get(input[i]); ++i) {
        // Read characters one by one
    }

    file.close();
}

int main() {
    const std::size_t size = 5;
    char input[size]; // Array to store 5 characters

    readCharactersFromFile("example.txt", input, size);

    std::bitset<8> bitsets[size]; // Fixed-size array of 5 bitsets
    for (std::size_t i = 0; i < size; ++i) {
        bitsets[i] = std::bitset<8>(input[i]);
    }

    // Print the bitsets
    for (std::size_t i = 0; i < size; ++i) {
        std::cout << bitsets[i] << std::endl;
    }

    return 0;
}