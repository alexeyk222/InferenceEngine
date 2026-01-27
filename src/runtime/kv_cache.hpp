#pragma once

#include "src/tensor/tensor.hpp"
#include <vector>
#include <memory>

namespace runtime {

enum class CacheMode {
    AppendOnly,
    RingBuffer
};

// Конструктор кеша:
// num_layers  - число transformer-слоёв (KV-cache хранится отдельно для каждого слоя)
// num_heads   - число голов внимания
// head_dim    - размер одной головы (обычно n_embd / n_head)
// max_ctx     - максимальная длина контекста модели
// mode        - режим (AppendOnly/RingBuffer)
// window_size - длина окна для RingBuffer; -1 часто означает "используй max_ctx" или "авто"

class KVCache {
public:
    KVCache(int num_layers, int num_heads, int head_dim, int max_ctx, CacheMode mode = CacheMode::AppendOnly, int window_size = -1);

    // Update(layer, k, v):
    // Добавить K/V для конкретного слоя.
    // k, v ожидаются формы [num_heads, 1, head_dim], т.е. один токен (one-step decode).
    // Внутри метод запишет их в кеш в позицию current_pos_ (или в позицию по модулю окна).
    void Update(int layer, const tensor::TensorView& k, const tensor::TensorView& v);

    // Получить K/V для attention на конкретном слое.
    // Возвращает TensorView формы [num_heads, current_ctx_len, head_dim].
    tensor::TensorView GetK(int layer) const;
    tensor::TensorView GetV(int layer) const;

    // Текущая позиция (сколько токенов уже прошло; куда писать следующий)
    int GetCurrentPos() const { return current_pos_; }
    void Advance() { current_pos_++; }
    void Reset() { current_pos_ = 0; }

private:
    int num_layers_;
    int num_heads_;
    int head_dim_;
    int max_ctx_;
    int window_size_;
    CacheMode mode_;
    int current_pos_;

    std::vector<tensor::Tensor> k_cache_;
    std::vector<tensor::Tensor> v_cache_;
    mutable std::vector<tensor::Tensor> k_window_cache_;
    mutable std::vector<tensor::Tensor> v_window_cache_;

    tensor::TensorView GetWindowView(int layer, const std::vector<tensor::Tensor>& cache,
                                     std::vector<tensor::Tensor>& window_cache) const;
};

} // namespace runtime
