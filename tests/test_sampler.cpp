#include "src/sampling/sampler.hpp"
#include <cassert>
#include <iostream>
#include <vector>
#include <map>

using namespace sampling;
using namespace tensor;

void test_sampler() {
    std::cout << "Testing Sampler..." << std::endl;

    Sampler sampler(42);
    
    // Logits: [10, 5, 8, 3]
    // Probs (approx): [high, low, med, low]
    // Indices: 0, 1, 2, 3
    Tensor logits({4}, {10.0f, 5.0f, 8.0f, 3.0f});
    
    // 1. Greedy
    int idx = sampler.SampleGreedy(logits.View());
    assert(idx == 0); // 10.0 is max
    std::cout << "  Greedy passed." << std::endl;
    
    // 2. Top-K (k=2)
    // Top 2 are 0 (10.0) and 2 (8.0).
    // Should sample 0 or 2.
    // With temp=1.0, 0 is much more likely.
    // Let's run multiple times.
    std::map<int, int> counts;
    for (int i = 0; i < 100; ++i) {
        int s = sampler.SampleTopK(logits.View(), 2);
        counts[s]++;
        assert(s == 0 || s == 2); // Should never be 1 or 3
    }
    assert(counts[0] > 0);
    assert(counts[2] > 0);
    std::cout << "  Top-K passed." << std::endl;
    
    // 3. Top-P (p=0.9)
    // Probabilities (softmax of 10, 5, 8, 3):
    // exp(10) ~ 22026
    // exp(8) ~ 2980
    // exp(5) ~ 148
    // exp(3) ~ 20
    // Sum ~ 25174
    // P(0) ~ 0.87
    // P(2) ~ 0.11
    // P(1) ~ 0.005
    // P(3) ~ 0.0008
    // Cumulative: 0: 0.87. 0+2: 0.98.
    // So Top-P 0.9 should include 0 and 2.
    // If p=0.8, only 0.
    
    counts.clear();
    for (int i = 0; i < 100; ++i) {
        int s = sampler.SampleTopP(logits.View(), 0.95f);
        counts[s]++;
    }
    // Should mostly be 0 and 2. 1 and 3 are very unlikely but possible if p is high enough.
    // With p=0.95, we include 0 and 2.
    assert(counts[0] > 0);
    
    std::cout << "  Top-P passed." << std::endl;
}

int main() {
    test_sampler();
    return 0;
}
