#pragma once

#include "src/tensor/tensor.hpp"
#include <vector>
#include <random>

namespace sampling {

class Sampler {
public:
    Sampler(unsigned int seed = 42);

    // Greedy: returns token with max probability
    int SampleGreedy(const tensor::TensorView& logits);

    // Top-K: returns token sampled from top k probabilities
    int SampleTopK(const tensor::TensorView& logits, int k, float temperature = 1.0f);

    // Top-P: returns token sampled from top p cumulative probability
    int SampleTopP(const tensor::TensorView& logits, float p, float temperature = 1.0f);

private:
    std::mt19937 rng_;
    
    // Helper to apply temperature and softmax
    std::vector<float> PrepareLogits(const tensor::TensorView& logits, float temperature);
};

} // namespace sampling
