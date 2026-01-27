#include "src/runtime/kv_cache.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace runtime;
using namespace tensor;

namespace {

Tensor MakeToken(int num_heads, int head_dim, float value) {
    std::vector<float> data(num_heads * head_dim, value);
    return Tensor({num_heads, head_dim}, data);
}

void AssertSingleHeadValues(const TensorView& view, const std::vector<float>& expected) {
    assert(view.Shape().size() == 3);
    assert(view.Shape()[0] == 1);
    assert(view.Shape()[2] == 1);
    assert(view.Shape()[1] == static_cast<int>(expected.size()));

    for (int t = 0; t < static_cast<int>(expected.size()); ++t) {
        assert(view.At({0, t, 0}) == expected[t]);
    }
}

void CompareViews(const TensorView& left, const TensorView& right) {
    assert(left.Shape() == right.Shape());
    int heads = left.Shape()[0];
    int tokens = left.Shape()[1];
    int dims = left.Shape()[2];

    for (int h = 0; h < heads; ++h) {
        for (int t = 0; t < tokens; ++t) {
            for (int d = 0; d < dims; ++d) {
                assert(left.At({h, t, d}) == right.At({h, t, d}));
            }
        }
    }
}

void StepAndCheck(KVCache& cache, float value, const std::vector<float>& expected) {
    Tensor k = MakeToken(1, 1, value);
    Tensor v = MakeToken(1, 1, value + 100.0f);
    cache.Update(0, k.View(), v.View());
    AssertSingleHeadValues(cache.GetK(0), expected);
    cache.Advance();
}

} // namespace

void test_kvcache_append_only() {
    std::cout << "Testing KVCache append-only..." << std::endl;

    KVCache cache(1, 1, 1, 4, CacheMode::AppendOnly);

    StepAndCheck(cache, 1.0f, {1.0f});
    StepAndCheck(cache, 2.0f, {1.0f, 2.0f});
    StepAndCheck(cache, 3.0f, {1.0f, 2.0f, 3.0f});

    std::cout << "  Append-only passed." << std::endl;
}

void test_kvcache_ring_window() {
    std::cout << "Testing KVCache ring window..." << std::endl;

    KVCache cache(1, 1, 1, 4, CacheMode::RingBuffer, 3);

    StepAndCheck(cache, 1.0f, {1.0f});
    StepAndCheck(cache, 2.0f, {1.0f, 2.0f});
    StepAndCheck(cache, 3.0f, {1.0f, 2.0f, 3.0f});
    StepAndCheck(cache, 4.0f, {2.0f, 3.0f, 4.0f});
    StepAndCheck(cache, 5.0f, {3.0f, 4.0f, 5.0f});

    std::cout << "  Ring window passed." << std::endl;
}

void test_kvcache_ring_equivalence() {
    std::cout << "Testing ring/append-only equivalence..." << std::endl;

    KVCache append_cache(1, 1, 1, 8, CacheMode::AppendOnly, 3);
    KVCache ring_cache(1, 1, 1, 4, CacheMode::RingBuffer, 3);

    for (int i = 0; i < 6; ++i) {
        float value = static_cast<float>(i + 1);
        Tensor k = MakeToken(1, 1, value);
        Tensor v = MakeToken(1, 1, value + 100.0f);

        append_cache.Update(0, k.View(), v.View());
        ring_cache.Update(0, k.View(), v.View());

        CompareViews(append_cache.GetK(0), ring_cache.GetK(0));
        CompareViews(append_cache.GetV(0), ring_cache.GetV(0));

        append_cache.Advance();
        ring_cache.Advance();
    }

    std::cout << "  Equivalence passed." << std::endl;
}

int main() {
    test_kvcache_append_only();
    test_kvcache_ring_window();
    test_kvcache_ring_equivalence();
    return 0;
}
