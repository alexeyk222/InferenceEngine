#pragma once

#include "src/tensor/tensor.hpp"
#include <vector>
#include <string>

namespace graph {

enum class OpType {
    Input,
    MatMul,
    Add,
    LayerNorm,
    Softmax,
    Gelu
};

struct OpNode {
    std::string name; // Имя узла для отладки и профилирования
    OpType type; // Тип операции
    
    std::vector<const tensor::Tensor*> input_tensors; // Входные тензоры операции.
    tensor::Tensor output; // Выходной тензор операции.
    
    // Список узлов, от которых зависит данный узел.
    // Иначе говоря: эти узлы должны быть выполнены ДО текущего.
    std::vector<OpNode*> dependencies; // Узлы, от которых зависит этот узел (входы)
    std::vector<OpNode*> dependents;   // Узлы, которые зависят от этого узла (выходы)
    
    // Оценка "стоимости" узла.
    // Может использоваться планировщиком как эвристика в будущем
    float cost_hint = 0.0f;
    

    OpNode(std::string n, OpType t, std::vector<const tensor::Tensor*> in, tensor::Tensor out)
        : name(std::move(n)), type(t), input_tensors(std::move(in)), output(std::move(out)) {}

    // Добавление зависимости в графе.
    //
    // Означает: "текущий узел зависит от node".
    // То есть node должен быть выполнен раньше текущего узла.
    //
    // При этом связь добавляется в обе стороны:
    //  node добавляется в список dependencies текущего узла
    //  текущий узел добавляется в список dependents узла node

    void AddDependency(OpNode* node) {
        dependencies.push_back(node);
        node->dependents.push_back(this);
    }
};

} // namespace graph
