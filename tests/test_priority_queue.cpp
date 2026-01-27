#include "src/sampling/priority_queue.hpp"
#include <cassert>
#include <iostream>

using namespace sampling;

struct TokenScore {
    int id;
    float score;
    bool operator>(const TokenScore& other) const {
        return score > other.score;
    }
};

void test_topk_basic() {
    std::cout << "Testing TopKQueue basic..." << std::endl;

    TopKQueue<TokenScore> queue(3);
    queue.Push({1, 1.0f});
    queue.Push({2, 5.0f});
    queue.Push({3, 3.0f});
    queue.Push({4, 4.0f});

    auto result = queue.GetTopK();
    assert(result.GetLength() == 3);
    assert(result.Get(0).score == 5.0f);
    assert(result.Get(1).score == 4.0f);
    assert(result.Get(2).score == 3.0f);
}

void test_topk_partial_fill() {
    std::cout << "Testing TopKQueue partial fill..." << std::endl;

    TopKQueue<TokenScore> queue(5);
    queue.Push({1, 2.0f});
    queue.Push({2, 1.0f});

    auto result = queue.GetTopK();
    assert(result.GetLength() == 2);
    assert(result.Get(0).score == 2.0f);
    assert(result.Get(1).score == 1.0f);
}

void test_topk_duplicates() {
    std::cout << "Testing TopKQueue duplicates..." << std::endl;

    TopKQueue<TokenScore> queue(2);
    queue.Push({1, 2.0f});
    queue.Push({2, 2.0f});
    queue.Push({3, 1.0f});

    auto result = queue.GetTopK();
    assert(result.GetLength() == 2);
    assert(result.Get(0).score == 2.0f);
    assert(result.Get(1).score == 2.0f);
}

int main() {
    test_topk_basic();
    test_topk_partial_fill();
    test_topk_duplicates();
    return 0;
}
