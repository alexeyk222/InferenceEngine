#include "src/runtime/transformer.hpp"
#include "src/tensor/ops.hpp"
#include "src/graph/graph.hpp"
#include <cmath>
#include <iostream>
#include <string>

using namespace core;

namespace runtime {

TransformerRuntime::TransformerRuntime(model::ModelFile& model, TransformerConfig config)
    : model_(model), config_(config) {}

core::Status TransformerRuntime::Init() {

    int window_size = config_.window > 0 ? config_.window : config_.max_ctx;

    if (window_size <= 0 || window_size > config_.max_ctx) {
        return core::Status(core::StatusCode::OutOfBounds, "Invalid KV cache window size");
    }

    // Проверка, что модель реально содержит веса слоя
    if (config_.n_layer > 0) {
        auto ln1_weight = GetParam("h.0.ln_1.weight");
        if (!ln1_weight.HasValue()) {
            return ln1_weight.GetStatus();
        }
    }

    CacheMode mode = window_size < config_.max_ctx ? CacheMode::RingBuffer : CacheMode::AppendOnly;
    kv_cache_ = std::make_unique<KVCache>(
        config_.n_layer, // сколько слоёв — столько "пар K/V" в кэше
        config_.n_head, // число голов внимания
        config_.n_embd / config_.n_head, // размерность каждой головы
        config_.max_ctx, // максимальная длина контекста
        mode, // режим кэша
        window_size // размер окна
    );
    return LoadWeights(); 
}

// Заглушка: ранняя проверка весов модели
core::Status TransformerRuntime::LoadWeights() {
    return core::Status::Ok();
}

// Достать вес по имени
core::Expected<tensor::TensorView> TransformerRuntime::GetParam(const std::string& name) {
    std::string target_name = name; // кандидат

    if (weights_.find(target_name) == weights_.end()) {
        // Сначала пытаемся найти метаданные тензора в ModelFile по имени
        auto meta_exp = model_.GetTensorInfo(target_name);
        
        if (!meta_exp.HasValue()) {
            // 1) убрать префикс "transformer."
            if (target_name.find("transformer.") == 0) {
                target_name = target_name.substr(12);
                meta_exp = model_.GetTensorInfo(target_name);
            }
            // 2) или наоборот добавить префикс
            if (!meta_exp.HasValue() && name.find("transformer.") != 0) {
                target_name = "transformer." + name;
                meta_exp = model_.GetTensorInfo(target_name);
            }
        }
        // Если всё равно не нашли — возвращаем ошибку
        if (!meta_exp.HasValue()) return meta_exp.GetStatus();
        
        // Метаданные: shape/dtype/offset/size
        const auto& meta = meta_exp.Value();

        // Создаём Tensor нужной формы.
        tensor::Tensor t(meta.shape);

        // Читаем сырые байты весов из потока (файла) прямо в буфер Tensor.
        // Read(void* buffer, size_t size, size_t offset)
        core::Status s = model_.GetStream().Read(t.Data(), meta.size, meta.offset);
        if (!s.IsOk()) return s;
        
        // Кладём в кеш weights_
        weights_.emplace(name, std::move(t));
    }
    return weights_.at(name).View();
}

// Forward(tokens): основной цикл инференса:
// token embedding -> позиционное кодирование -> блоки -> финальный LayerNorm -> lm_head 
core::Expected<tensor::Tensor> TransformerRuntime::Forward(const std::vector<int>& tokens) {

    // forward без токенов не имеет смысла
    if (tokens.empty()) {
        return core::Status(core::StatusCode::InternalError, "Tokens vector cannot be empty");
    }

    tensor::Tensor last_logits; // сюда будем писать logits последнего токена (формально [1, vocab_size] или [vocab_size])

    for (size_t i = 0; i < tokens.size(); ++i) {
        int token = tokens[i];
        
        // Текущая позиция в контексте — хранится в KV-cache
        int pos = kv_cache_->GetCurrentPos();
        auto wte_exp = GetParam("transformer.wte.weight"); // wte: [vocab_size, n_embd]
        if (!wte_exp.HasValue()) return wte_exp.GetStatus();
        auto wpe_exp = GetParam("transformer.wpe.weight"); // wpe: [max_ctx, n_embd]
        if (!wpe_exp.HasValue()) return wpe_exp.GetStatus();
        
        auto wte = wte_exp.Value();
        auto wpe = wpe_exp.Value();
        
        // Создаём hidden state x для одного токена: форма [1, n_embd]
        tensor::Tensor x({1, config_.n_embd});
        
        // Копируем строку token из wte в x, token * n_embd - смещение на token-ую строку
        std::memcpy(x.Data(), wte.Data() + token * config_.n_embd, config_.n_embd * sizeof(float));
        
        // Добавляем позиционное кодирование
        float* x_ptr = x.Data();
        const float* wpe_ptr = wpe.Data() + pos * config_.n_embd;

        for (int j = 0; j < config_.n_embd; ++j) {
            x_ptr[j] += wpe_ptr[j];
        }
        
        for (int layer = 0; layer < config_.n_layer; ++layer) {
            x = Block(x.View(), layer);
        }
        
        // Финальный LayerNorm (ln_f)

        auto ln_f_g_exp = GetParam("transformer.ln_f.weight");
        if (!ln_f_g_exp.HasValue()) return ln_f_g_exp.GetStatus();
        auto ln_f_b_exp = GetParam("transformer.ln_f.bias");
        if (!ln_f_b_exp.HasValue()) return ln_f_b_exp.GetStatus();
        
        x = tensor::ops::LayerNorm(x.View(), ln_f_g_exp.Value(), ln_f_b_exp.Value(), config_.eps);
        
        // lm_head: проекция в логиты

        auto lm_head_exp = GetParam("lm_head.weight");
        if (lm_head_exp.HasValue()) {
            last_logits = tensor::ops::MatMul(x.View(), lm_head_exp.Value().Transpose(0, 1));
        } else {
            last_logits = tensor::ops::MatMul(x.View(), wte.Transpose(0, 1));
        }
        
        kv_cache_->Advance();
    }
    
    return last_logits;
}

tensor::Tensor TransformerRuntime::Block(const tensor::TensorView& x, int layer) {
    // 1. Attention
    auto ln1_g = GetParam("h." + std::to_string(layer) + ".ln_1.weight");
    auto ln1_b = GetParam("h." + std::to_string(layer) + ".ln_1.bias");
    
    tensor::Tensor x_norm1 = tensor::ops::LayerNorm(x, ln1_g.Value(), ln1_b.Value(), config_.eps);
    tensor::Tensor attn_out = Attention(x_norm1.View(), layer);
    tensor::Tensor x_attn = tensor::ops::Add(x, attn_out.View());
    
    // 2. MLP
    auto ln2_g = GetParam("h." + std::to_string(layer) + ".ln_2.weight");
    auto ln2_b = GetParam("h." + std::to_string(layer) + ".ln_2.bias");
    
    tensor::Tensor x_norm2 = tensor::ops::LayerNorm(x_attn.View(), ln2_g.Value(), ln2_b.Value(), config_.eps);
    tensor::Tensor mlp_out = MLP(x_norm2.View(), layer);
    
    return tensor::ops::Add(x_attn.View(), mlp_out.View());
}

// x — hidden state текущего токена после LayerNorm
tensor::Tensor TransformerRuntime::Attention(const tensor::TensorView& x, int layer) {
    auto w_attn = GetParam("h." + std::to_string(layer) + ".attn.c_attn.weight"); // [C,3C]
    auto b_attn = GetParam("h." + std::to_string(layer) + ".attn.c_attn.bias"); // [1,3C]
    auto w_proj = GetParam("h." + std::to_string(layer) + ".attn.c_proj.weight"); // [C,C]
    auto b_proj = GetParam("h." + std::to_string(layer) + ".attn.c_proj.bias"); // [C]

    // 1. QKV проекция
    tensor::Tensor qkv = tensor::ops::MatMul(x, w_attn.Value());
    tensor::Tensor qkv_bias = tensor::ops::Add(qkv.View(), b_attn.Value()); // [3C]
    
    int head_dim = config_.n_embd / config_.n_head;
    float* data = qkv_bias.Data();
    
    tensor::Tensor q({config_.n_head, 1, head_dim}); // [H, 1, d] - 1 time moment
    tensor::Tensor k({config_.n_head, 1, head_dim}); // [H, 1, d]
    tensor::Tensor v({config_.n_head, 1, head_dim}); // [H, 1, d]
    
    for (int h = 0; h < config_.n_head; ++h) {
        std::memcpy(q.Data() + h * head_dim, data + h * head_dim, head_dim * sizeof(float));
        std::memcpy(k.Data() + h * head_dim, data + (config_.n_head + h) * head_dim, head_dim * sizeof(float));
        std::memcpy(v.Data() + h * head_dim, data + (2 * config_.n_head + h) * head_dim, head_dim * sizeof(float));
    }

    // KV-cache обновляем
    kv_cache_->Update(layer, k.View(), v.View());
    
    // K, V
    tensor::TensorView k_full = kv_cache_->GetK(layer);
    tensor::TensorView v_full = kv_cache_->GetV(layer);
    
    // 4. Scaled Dot-Product Attention
    tensor::Tensor y({1, config_.n_embd});
    float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(head_dim));
    
    for (int h = 0; h < config_.n_head; ++h) {
        int T = k_full.Shape()[1];
        tensor::Tensor scores({1, T});
        float* s_ptr = scores.Data();
        const float* q_ptr = q.Data() + h * head_dim;
        
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                sum += q_ptr[d] * k_full.At({h, t, d});
            }
            s_ptr[t] = sum * inv_sqrt_dk;
        }
        
        tensor::Tensor probs = tensor::ops::Softmax(scores.View());
        
        float* y_ptr = y.Data() + h * head_dim;
        std::memset(y_ptr, 0, head_dim * sizeof(float));
        for (int t = 0; t < T; ++t) {
            float p = probs.Data()[t];
            for (int d = 0; d < head_dim; ++d) {
                y_ptr[d] += p * v_full.At({h, t, d});
            }
        }
    }
    
    // 5. Projection
    tensor::Tensor out = tensor::ops::MatMul(y.View(), w_proj.Value());
    return tensor::ops::Add(out.View(), b_proj.Value());
}

tensor::Tensor TransformerRuntime::MLP(const tensor::TensorView& x, int layer) {
    // первый линейный слой
    auto w_fc = GetParam("h." + std::to_string(layer) + ".mlp.c_fc.weight");
    auto b_fc = GetParam("h." + std::to_string(layer) + ".mlp.c_fc.bias");
    // второй линейный слой
    auto w_proj = GetParam("h." + std::to_string(layer) + ".mlp.c_proj.weight");
    auto b_proj = GetParam("h." + std::to_string(layer) + ".mlp.c_proj.bias");

    // MLP: proj(Gelu(fc(x)))
    tensor::Tensor h = tensor::ops::MatMul(x, w_fc.Value());
    tensor::Tensor h_bias = tensor::ops::Add(h.View(), b_fc.Value());
    tensor::Tensor h_gelu = tensor::ops::Gelu(h_bias.View());
    
    tensor::Tensor out = tensor::ops::MatMul(h_gelu.View(), w_proj.Value());
    return tensor::ops::Add(out.View(), b_proj.Value());
}

} // namespace runtime
