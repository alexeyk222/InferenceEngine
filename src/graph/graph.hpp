#pragma once

#include "src/graph/node.hpp"
#include "src/core/profiler.hpp" // Для измерения времени выполнения между узлами
#include <vector>
#include <memory>
#include <list>

namespace graph {

// Класс Graph представляет вычислительный граф нейросети.
// Он хранит все узлы, зависимости между ними,
// строит корректный порядок выполнения и запускает вычисления.
class Graph {
public:
    // Добавить узел в граф.
    //
    // Параметры:
    //  name   — человекочитаемое имя узла
    //  type   — тип операции (MatMul, Add, LayerNorm, ...)
    //  inputs — входные тензоры операции
    //  output — выходной тензор операции
        OpNode* AddNode(std::string name, OpType type, 
                   std::vector<const tensor::Tensor*> inputs, 
                   tensor::Tensor output);

    // Добавить ребро зависимости между узлами.
     void AddEdge(OpNode* from, OpNode* to);

    // Топологическая сортировка графа (алгоритм Кана).
    std::vector<OpNode*> TopologicalSort();

    // Выполнение графа.
    //
    // execution_plan — результат топологической сортировки
    // profiler       — необязательный профилировщик
    //
    // Узлы выполняются последовательно в порядке execution_plan.
    void Execute(const std::vector<OpNode*>& execution_plan, core::Profiler* profiler = nullptr);

private:
    std::vector<std::unique_ptr<OpNode>> nodes_;
};

} // namespace graph
