#include "src/tensor/ops.hpp"
#include "src/tensor/ops.hpp"
#include "src/tensor/tensor.hpp"
#include <cassert>
#include <iostream>
#include <stdexcept>

using namespace tensor;
using namespace tensor::ops;

void test_contiguity() {
    std::cout << "Testing TensorView contiguity..." << std::endl;

    Tensor t({2, 3});
    TensorView view = t.View();
    assert(view.IsContiguous());

    TensorView transposed = view.Transpose(0, 1);
    assert(!transposed.IsContiguous());

    TensorView sliced = view.Slice(1, 0, 2);
    assert(!sliced.IsContiguous());
}

void test_reshape_contract() {
    std::cout << "Testing TensorView reshape contract..." << std::endl;

    Tensor t({2, 3});
    TensorView view = t.View();
    TensorView reshaped = view.Reshape({3, 2});
    assert(reshaped.Shape()[0] == 3);
    assert(reshaped.Shape()[1] == 2);

    TensorView transposed = view.Transpose(0, 1);
    bool threw = false;
    try {
        transposed.Reshape({6});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    (void)threw;
}

void test_ops_contiguity() {
    std::cout << "Testing ops contiguity checks..." << std::endl;

    Tensor a({2, 2}, {1, 2, 3, 4});
    Tensor b({2, 2}, {5, 6, 7, 8});
    Tensor c = Add(a.View(), b.View());
    assert(c.Data()[0] == 6.0f);

    TensorView transposed = a.View().Transpose(0, 1);
    bool threw = false;
    try {
        Add(transposed, b.View());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    (void)threw;
}

void test_matmul_strided() {
    std::cout << "Testing MatMul with strided view..." << std::endl;

    Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor b({2, 2}, {1, 2, 3, 4});
    TensorView a_t = a.View().Transpose(0, 1);

    Tensor c = MatMul(a_t, b.View());
    assert(c.Shape()[0] == 3);
    assert(c.Shape()[1] == 2);
    assert(c.Data()[0] == 13.0f);
    assert(c.Data()[1] == 18.0f);
    assert(c.Data()[2] == 17.0f);
}

int main() {
    test_contiguity();
    test_reshape_contract();
    test_ops_contiguity();
    test_matmul_strided();
    return 0;
}
