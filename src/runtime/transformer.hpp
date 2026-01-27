#pragma once

#include "src/model/model_file.hpp"
// ModelFile — обёртка над .lmod файлом
#include "src/runtime/kv_cache.hpp"

#include "src/tensor/tensor.hpp"
#include <memory>
#include <vector>

#include <unordered_map>

namespace runtime {

// Структура-конфигурация: описывает архитектуру модели и параметры рантайма.
struct TransformerConfig {
    int n_layer; // Число transformer-блоков (сколько раз повторяется Block).
    int n_head; // Число attention-heads (голов внимания).
    int n_embd; // Размер embedding/скрытого состояния. Например 768 для GPT-2 small.
    int vocab_size; //  Размер словаря - длина logits-вектора.
    int max_ctx; // Максимальная длина контекста (макс. число токенов во входной последовательности).
    int window = 0;     
    // Размер "окна" (скользящего контекста). Если >0, можно ограничивать память кэша (ring buffer).
    float eps = 1e-5f; // Эпсилон для LayerNorm: используется для численной устойчивости.
};


// Класс, который реализует инференс transformer-модели:
// * поднимает инициализацию (кэш, загрузка весов),
// * выполняет forward по токенам,
// * возвращает logits последнего токена (для семплинга/генерации).
class TransformerRuntime {
public:
    TransformerRuntime(model::ModelFile& model, TransformerConfig config);
    
    // Init() — инициализация рантайма:
    // * выделение/создание KVCache
    // * загрузка весов из ModelFile в удобную структуру (weights_)
    // Возвращает Status (Ok или ошибка).
    core::Status Init();
    
    // Forward(tokens):
    // * выполняет прямой проход модели по одному или нескольким токенам
    // * возвращает logits только последнего токена (вектор длиной vocab_size)
    // Expected<T> означает: либо Tensor (успех), либо Status (ошибка).
    core::Expected<tensor::Tensor> Forward(const std::vector<int>& tokens);
    
    // геттер длины текущего контекста 
    int GetContextLength() const { return kv_cache_ ? kv_cache_->GetCurrentPos() : 0; }

private:
    model::ModelFile& model_;
    TransformerConfig config_;
    std::unique_ptr<KVCache> kv_cache_;
    std::unordered_map<std::string, tensor::Tensor> weights_; // // Карта весов: имя тензора -> сам тензор
    
    core::Expected<tensor::TensorView> GetParam(const std::string& name);
    core::Status LoadWeights();
    
    tensor::Tensor Attention(const tensor::TensorView& x, int layer);
    tensor::Tensor MLP(const tensor::TensorView& x, int layer);
    tensor::Tensor Block(const tensor::TensorView& x, int layer);
};

} // namespace runtime
