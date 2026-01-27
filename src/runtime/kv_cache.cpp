#include "src/runtime/kv_cache.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace runtime {

// Режим работы KV-cache:
// 1) AppendOnly: растём от 0 до max_ctx, ничего не вытесняем
// 2) RingBuffer: скользящее окно фиксированной длины, старые значения перезаписываются

// Конструктор кеша:
// num_layers  - число transformer-слоёв (KV-cache хранится отдельно для каждого слоя)
// num_heads   - число голов внимания
// head_dim    - размер одной головы (обычно n_embd / n_head)
// max_ctx     - максимальная длина контекста модели
// mode        - режим (AppendOnly/RingBuffer)
// window_size - длина окна для RingBuffer; -1 часто означает "используй max_ctx" или "авто"
KVCache::KVCache(int num_layers, int num_heads, int head_dim, int max_ctx, CacheMode mode, int window_size)
    : num_layers_(num_layers), num_heads_(num_heads), head_dim_(head_dim),
      max_ctx_(max_ctx), window_size_(window_size), mode_(mode), current_pos_(0) {
        

    if (max_ctx_ <= 0) {
        throw std::invalid_argument("KV Cache max context must be positive");
    }
    if (window_size_ <= 0) {
        window_size_ = max_ctx_;
    }
    if (window_size_ > max_ctx_) {
        throw std::invalid_argument("KV Cache window exceeds max context");
    }
    
    for (int i = 0; i < num_layers; ++i) {
        k_cache_.emplace_back(std::vector<int>{num_heads, max_ctx, head_dim});
        v_cache_.emplace_back(std::vector<int>{num_heads, max_ctx, head_dim});
    }

    if (mode_ == CacheMode::RingBuffer) {
        for (int i = 0; i < num_layers; ++i) {
            k_window_cache_.emplace_back(std::vector<int>{num_heads, window_size_, head_dim});
            v_window_cache_.emplace_back(std::vector<int>{num_heads, window_size_, head_dim});
        }
    }
}

// Update(layer, k, v):
// Добавить K/V для конкретного слоя.
// k, v ожидаются формы [num_heads, 1, head_dim], т.е. один токен (one-step decode).
// Внутри метод запишет их в кеш в позицию current_pos_ (или в позицию по модулю окна).
void KVCache::Update(int layer, const tensor::TensorView& k, const tensor::TensorView& v) {
    if (layer < 0 || layer >= num_layers_) {
        throw std::out_of_range("Invalid layer index");
    }
    
    int write_pos = current_pos_;
    if (mode_ == CacheMode::RingBuffer) {
        write_pos = current_pos_ % max_ctx_;
    } else if (current_pos_ >= max_ctx_) {
        throw std::runtime_error("KV Cache overflow in AppendOnly mode");
    }
    
    
    tensor::Tensor& k_store = k_cache_[layer];
    tensor::Tensor& v_store = v_cache_[layer];
    
    float* k_dst = k_store.Data();
    float* v_dst = v_store.Data();
    const float* k_src = k.Data();
    const float* v_src = v.Data();
    
    // Stride for max_ctx dimension is head_dim.
    // Stride for num_heads dimension is max_ctx * head_dim.
    // We want to write to k_dst[h * (max_ctx * head_dim) + write_pos * head_dim + d]
    
    int stride_h = max_ctx_ * head_dim_;
    int stride_t = head_dim_;
    
    for (int h = 0; h < num_heads_; ++h) {
        // Source is [h, d] (contiguous for head h)
        // Dest is [h, write_pos, d]
        
        float* dst_ptr_k = k_dst + h * stride_h + write_pos * stride_t;
        float* dst_ptr_v = v_dst + h * stride_h + write_pos * stride_t;
        
        const float* src_ptr_k = k_src + h * head_dim_;
        const float* src_ptr_v = v_src + h * head_dim_;
        
        std::memcpy(dst_ptr_k, src_ptr_k, head_dim_ * sizeof(float));
        std::memcpy(dst_ptr_v, src_ptr_v, head_dim_ * sizeof(float));
    }
    
    // Only increment pos once per step (caller calls Update for all layers)
    // Wait, if we call Update for layer 0, then layer 1... we shouldn't increment current_pos_ inside Update unless we track it per layer?
    // Or we increment it externally?
    // Or we check if layer == num_layers - 1?
    // Safer: KVCache manages global position. But Update is per layer.
    // Let's assume Update is called sequentially for layers.
    // But `current_pos_` is global.
    // Issue: If I call Update(0, ...), Update(1, ...), they all use `current_pos_`.
    // When do I increment `current_pos_`?
    // Maybe `Step()` method?
    // Or `Update` doesn't increment, `Advance()` does.
    
    // I'll add `Advance()` method.
}

tensor::TensorView KVCache::GetK(int layer) const {
    return GetWindowView(layer, k_cache_, k_window_cache_);
}

tensor::TensorView KVCache::GetV(int layer) const {
    return GetWindowView(layer, v_cache_, v_window_cache_);
}

tensor::TensorView KVCache::GetWindowView(int layer, const std::vector<tensor::Tensor>& cache,
                                          std::vector<tensor::Tensor>& window_cache) const {
    if (layer < 0 || layer >= num_layers_) {
        throw std::out_of_range("Invalid layer index");
    }

    int total_tokens = current_pos_ + 1;
    int effective_context = std::min(total_tokens, window_size_);
    int start_index = total_tokens - effective_context;

    const tensor::Tensor& store = cache[layer];
    if (mode_ == CacheMode::AppendOnly || total_tokens <= max_ctx_) {
        return store.View().Slice(1, start_index, start_index + effective_context);
    }

    tensor::Tensor& window_store = window_cache[layer];
    float* window_data = window_store.Data();
    const float* store_data = store.Data();

    int stride_h = max_ctx_ * head_dim_;
    int stride_t = head_dim_;
    int window_stride_h = window_size_ * head_dim_;

    for (int h = 0; h < num_heads_; ++h) {
        for (int t = 0; t < effective_context; ++t) {
            int logical_index = start_index + t;
            int storage_index = logical_index % max_ctx_;
            const float* src_ptr = store_data + h * stride_h + storage_index * stride_t;
            float* dst_ptr = window_data + h * window_stride_h + t * stride_t;
            std::memcpy(dst_ptr, src_ptr, head_dim_ * sizeof(float));
        }
    }

    return window_store.View().Slice(1, 0, effective_context);
}

} // namespace runtime
