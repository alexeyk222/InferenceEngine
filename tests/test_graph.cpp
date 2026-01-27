#include "src/graph/graph.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace graph;
using namespace tensor;

void test_graph() {
    std::cout << "Testing Compute Graph..." << std::endl;

    Graph g;
    
    // 1. Create Nodes
    // Input A: [2] = {1, 2}
    Tensor t_a({2}, {1.0f, 2.0f});
    OpNode* node_a = g.AddNode("A", OpType::Input, {}, t_a);
    
    // B = A + A
    // We need to pass TensorViews of inputs.
    // Since node_a->output is a Tensor, we can take a view.
    // Note: In a real scenario, we might not have computed A yet when building the graph.
    // But here we are building the graph structure.
    // The inputs to AddNode are TensorViews. These views must point to something valid.
    // If we haven't executed A yet, A's output tensor exists (allocated) but has garbage or init data.
    // That's fine for building the graph structure.
    
    OpNode* node_b = g.AddNode("B", OpType::Add, {&node_a->output, &node_a->output}, Tensor({2}));
    g.AddEdge(node_a, node_b);
    
    // C = A + A
    OpNode* node_c = g.AddNode("C", OpType::Add, {&node_a->output, &node_a->output}, Tensor({2}));
    g.AddEdge(node_a, node_c);
    
    // D = B + C
    OpNode* node_d = g.AddNode("D", OpType::Add, {&node_b->output, &node_c->output}, Tensor({2}));
    g.AddEdge(node_b, node_d);
    g.AddEdge(node_c, node_d);
    
    // 2. Topological Sort
    auto plan = g.TopologicalSort();
    
    assert(plan.size() == 4);
    assert(plan[0] == node_a);
    assert(plan[3] == node_d);
    // B and C can be in any order, but must be after A and before D.
    
    std::cout << "  Topological Sort passed." << std::endl;
    
    // 3. Execute
    g.Execute(plan);
    
    // Check result D
    // A = {1, 2}
    // B = {2, 4}
    // C = {2, 4}
    // D = {4, 8}
    
    float* d_data = node_d->output.Data();
    (void)d_data;
    assert(d_data[0] == 4.0f);
    assert(d_data[1] == 8.0f);
    
    std::cout << "  Execution passed." << std::endl;
}

int main() {
    test_graph();
    return 0;
}
