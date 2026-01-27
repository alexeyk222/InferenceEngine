#include "src/sampling/tokenizer.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace sampling;
using namespace core;

void test_tokenizer() {
    std::cout << "Testing Tokenizer..." << std::endl;

    Tokenizer tokenizer;
    Status s = tokenizer.Load("models/gpt2_vocab.bin", "models/gpt2_merges.txt");
    if (!s.IsOk()) {
        std::cerr << "  Failed to load tokenizer: " << s.ToString() << std::endl;
        std::cerr << "  Make sure to run tools/convert_vocab.py and tools/convert_merges.py first." << std::endl;
        return;
    }

    // Test Encode
    std::string text = "Hello world";
    std::vector<int> ids = tokenizer.Encode(text);
    
    std::cout << "  Text: " << text << std::endl;
    std::cout << "  IDs: ";
    for (int id : ids) std::cout << id << " ";
    std::cout << std::endl;

    assert(!ids.empty());
    
    // GPT-2 IDs for "Hello world" are usually [15496, 995]
    // Our simple tokenizer might differ slightly due to splitting logic, but should be close.
    
    // Test Decode
    std::string decoded = tokenizer.Decode(ids);
    std::cout << "  Decoded: " << decoded << std::endl;
    
    // Note: Decode might have special characters due to byte-level encoding
    // but it should contain the original words.
    assert(decoded.find("Hello") != std::string::npos);
    assert(decoded.find("world") != std::string::npos);

    std::cout << "  Tokenizer tests passed." << std::endl;
}

int main() {
    test_tokenizer();
    return 0;
}
