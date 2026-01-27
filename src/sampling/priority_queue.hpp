#pragma once

#include "src/core/sequence.hpp"
#include <cstddef>
#include <utility>

namespace sampling {

// A fixed-size priority queue that keeps the K largest elements.
// To keep K largest, we use a Min-Heap of size K.
// The root of the min-heap is the smallest of the top-K.
// If a new element is larger than the root, we replace root and heapify.
template <typename T>
class TopKQueue {
public:
    explicit TopKQueue(size_t k) : k_(k), data_(k) {}

    void Push(const T& value) {
        if (k_ == 0) {
            return;
        }
        size_t size = data_.GetLength();
        if (size < k_) {
            data_.Append(value);
            SiftUp(size);
            return;
        }
        if (value > data_.Get(0)) {
            data_.Set(0, value);
            SiftDown(data_, 0, k_);
        }
    }

    // Returns sorted elements (descending)
    core::ArraySequence<T> GetTopK() const {
        core::ArraySequence<T> heap(data_);
        size_t heap_size = heap.GetLength();
        core::ArraySequence<T> result(heap_size);

        while (heap_size > 0) {
            T min_value = heap.Get(0);
            --heap_size;
            if (heap_size > 0) {
                heap.Set(0, heap.Get(heap_size));
                SiftDown(heap, 0, heap_size);
            }
            result.Append(min_value);
        }

        ReverseSequence(result);
        return result;
    }

private:
    size_t k_;
    core::ArraySequence<T> data_;

    static void SwapIndices(core::ArraySequence<T>& data, size_t left, size_t right) {
        T temp = data.Get(left);
        data.Set(left, data.Get(right));
        data.Set(right, temp);
    }

    static void SiftDown(core::ArraySequence<T>& data, size_t index, size_t size) {
        size_t current = index;
        while (true) {
            size_t left = current * 2 + 1;
            if (left >= size) {
                return;
            }
            size_t smallest = left;
            size_t right = left + 1;
            if (right < size && data.Get(left) > data.Get(right)) {
                smallest = right;
            }
            if (data.Get(current) > data.Get(smallest)) {
                SwapIndices(data, current, smallest);
                current = smallest;
            } else {
                return;
            }
        }
    }

    void SiftUp(size_t index) {
        size_t current = index;
        while (current > 0) {
            size_t parent = (current - 1) / 2;
            if (data_.Get(parent) > data_.Get(current)) {
                SwapIndices(data_, parent, current);
                current = parent;
            } else {
                return;
            }
        }
    }

    static void ReverseSequence(core::ArraySequence<T>& data) {
        size_t size = data.GetLength();
        for (size_t i = 0; i < size / 2; ++i) {
            size_t j = size - 1 - i;
            SwapIndices(data, i, j);
        }
    }
};

} // namespace sampling
