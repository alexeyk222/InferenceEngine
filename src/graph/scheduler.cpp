#include "src/graph/graph.hpp"
#include "src/tensor/ops.hpp"
#include "src/core/profiler.hpp"
#include <queue>
#include <unordered_map>
#include <stdexcept>
#include <iostream>

namespace graph {

OpNode* Graph::AddNode(std::string name, OpType type, 
                      std::vector<const tensor::Tensor*> inputs, 
                      tensor::Tensor output) {
    auto node = std::make_unique<OpNode>(std::move(name), type, std::move(inputs), std::move(output));
    OpNode* ptr = node.get();
    nodes_.push_back(std::move(node));
    return ptr;
}

void Graph::AddEdge(OpNode* from, OpNode* to) {
    to->AddDependency(from);
}

std::vector<OpNode*> Graph::TopologicalSort() {
    std::vector<OpNode*> sorted;
    std::queue<OpNode*> q;
    std::unordered_map<OpNode*, int> in_degree;

    // Initialize in-degree
    for (const auto& node : nodes_) {
        in_degree[node.get()] = 0;
    }

    for (const auto& node : nodes_) {
        for (auto* dep : node->dependents) {
            in_degree[dep]++;
        }
    }

    // Find nodes with 0 in-degree (roots of dependency, i.e., inputs)
    // Wait, "dependencies" are inputs. "dependents" are outputs.
    // If A depends on B, B must run before A.
    // So edge is B -> A.
    // In-degree of A is number of dependencies.
    
    // Let's re-verify:
    // AddDependency(node): dependencies.push_back(node). node->dependents.push_back(this).
    // So if X calls AddDependency(Y), X depends on Y. Edge Y -> X.
    // X's in-degree should be count of dependencies.
    
    // Reset in-degree calculation
    in_degree.clear();
    for (const auto& node : nodes_) {
        in_degree[node.get()] = node->dependencies.size();
    }

    // Enqueue 0 in-degree nodes
    for (const auto& node : nodes_) {
        if (in_degree[node.get()] == 0) {
            q.push(node.get());
        }
    }

    while (!q.empty()) {
        OpNode* u = q.front();
        q.pop();
        sorted.push_back(u);

        for (auto* v : u->dependents) {
            in_degree[v]--;
            if (in_degree[v] == 0) {
                q.push(v);
            }
        }
    }

    if (sorted.size() != nodes_.size()) {
        throw std::runtime_error("Graph has a cycle");
    }

    return sorted;
}

namespace {

void ExecuteNode(OpNode* node) {
    switch (node->type) {
        case OpType::Input:
            break;
        case OpType::MatMul:
            if (node->input_tensors.size() == 2) {
                node->output = tensor::ops::MatMul(node->input_tensors[0]->View(), node->input_tensors[1]->View());
            }
            break;
        case OpType::Add:
            if (node->input_tensors.size() == 2) {
                node->output = tensor::ops::Add(node->input_tensors[0]->View(), node->input_tensors[1]->View());
            }
            break;
        case OpType::LayerNorm:
            if (node->input_tensors.size() == 3) {
                node->output = tensor::ops::LayerNorm(node->input_tensors[0]->View(), node->input_tensors[1]->View(), node->input_tensors[2]->View());
            }
            break;
        case OpType::Softmax:
            if (node->input_tensors.size() == 1) {
                node->output = tensor::ops::Softmax(node->input_tensors[0]->View());
            }
            break;
        case OpType::Gelu:
            if (node->input_tensors.size() == 1) {
                node->output = tensor::ops::Gelu(node->input_tensors[0]->View());
            }
            break;
    }
}

}

void Graph::Execute(const std::vector<OpNode*>& execution_plan, core::Profiler* profiler) {
    for (auto* node : execution_plan) {
        if (profiler) {
            core::Timer timer(node->name, *profiler);
            ExecuteNode(node);
        } else {
            ExecuteNode(node);
        }
    }
}

} // namespace graph
