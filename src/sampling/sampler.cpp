#include "src/sampling/sampler.hpp"
#include "src/sampling/priority_queue.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <iostream>

namespace sampling {

Sampler::Sampler(unsigned int seed) : rng_(seed) {}

int Sampler::SampleGreedy(const tensor::TensorView& logits) {
    const float* data = logits.Data();
    size_t size = 1;
    for (int dim : logits.Shape()) size *= dim;
    
    int max_idx = 0;
    float max_val = data[0];
    
    for (size_t i = 1; i < size; ++i) {
        if (data[i] > max_val) {
            max_val = data[i];
            max_idx = static_cast<int>(i);
        }
    }
    return max_idx;
}

struct TokenProb {
    int id;
    float val;
    
    bool operator>(const TokenProb& other) const {
        return val > other.val;
    }
    
    bool operator<(const TokenProb& other) const {
        return val < other.val;
    }
};

int Sampler::SampleTopK(const tensor::TensorView& logits, int k, float temperature) {

    const float* data = logits.Data();
    size_t size = 1;
    for (int dim : logits.Shape()) size *= dim;
    
    if (k > static_cast<int>(size)) k = static_cast<int>(size);
    
    TopKQueue<TokenProb> pq(k);
    for (size_t i = 0; i < size; ++i) {
        pq.Push({static_cast<int>(i), data[i]});
    }
    
    auto top_k = pq.GetTopK();
    size_t top_k_size = top_k.GetLength();
    if (top_k_size == 0) {
        return -1;
    }

    std::vector<float> probs(top_k_size);
    float max_val = -1e9f;
    for (size_t i = 0; i < top_k_size; ++i) {
        const auto& tp = top_k.Get(i);
        if (tp.val > max_val) max_val = tp.val;
    }
    
    float sum = 0.0f;
    for (size_t i = 0; i < top_k_size; ++i) {
        float val = std::exp((top_k.Get(i).val - max_val) / temperature);
        probs[i] = val;
        sum += val;
    }
    
    // Sample
    std::uniform_real_distribution<float> dist(0.0f, sum);
    float r = dist(rng_);
    
    float cum_sum = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cum_sum += probs[i];
        if (r <= cum_sum) {
            return top_k.Get(i).id;
        }
    }

    return top_k.Get(top_k_size - 1).id;
}

int Sampler::SampleTopP(const tensor::TensorView& logits, float p, float temperature) {
    // Top-P requires sorting all logits
    // Full sort is O(V log V).
    
    const float* data = logits.Data();
    size_t size = 1;
    for (int dim : logits.Shape()) size *= dim;
    
    std::vector<TokenProb> tokens(size);
    for (size_t i = 0; i < size; ++i) {
        tokens[i] = {static_cast<int>(i), data[i]};
    }
    
    // Sort descending
    std::sort(tokens.begin(), tokens.end(), std::greater<TokenProb>());
    
    // Apply softmax (globally) to get probabilities
    // We can do this on the fly or pre-calculate.
    // Better: apply softmax to sorted values.
    
    float max_val = tokens[0].val;
    float sum = 0.0f;
    std::vector<float> probs(size);
    
    for (size_t i = 0; i < size; ++i) {
        float val = std::exp((tokens[i].val - max_val) / temperature);
        probs[i] = val;
        sum += val;
    }
    
    // Normalize and find cutoff
    float cum_prob = 0.0f;
    size_t cutoff_idx = size - 1;
    
    for (size_t i = 0; i < size; ++i) {
        probs[i] /= sum;
        cum_prob += probs[i];
        if (cum_prob >= p) {
            cutoff_idx = i;
            break;
        }
    }
    
    // Sample from top [0..cutoff_idx]
    // We need to re-normalize the truncated distribution?
    // Usually yes.
    
    float truncated_sum = 0.0f;
    for (size_t i = 0; i <= cutoff_idx; ++i) {
        truncated_sum += probs[i];
    }
    
    std::uniform_real_distribution<float> dist(0.0f, truncated_sum);
    float r = dist(rng_);
    
    float local_sum = 0.0f;
    for (size_t i = 0; i <= cutoff_idx; ++i) {
        local_sum += probs[i];
        if (r <= local_sum) {
            return tokens[i].id;
        }
    }
    
    return tokens[cutoff_idx].id;
}

} // namespace sampling
