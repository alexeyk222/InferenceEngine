#include "src/tensor/ops.hpp"
#include <cassert>
#include <iostream>
#include <vector>
#include <cmath>

using namespace tensor;
using namespace tensor::ops;

bool is_close(float a, float b, float eps = 1e-4f) {
    return std::abs(a - b) < eps;
}

void test_ops() {
    std::cout << "Testing Tensor Ops..." << std::endl;

    // 1. MatMul
    {
        Tensor a({2, 3}, {1, 2, 3, 4, 5, 6}); // [[1, 2, 3], [4, 5, 6]]
        Tensor b({3, 2}, {7, 8, 9, 1, 2, 3}); // [[7, 8], [9, 1], [2, 3]]
        
        // Result:
        // [1*7+2*9+3*2, 1*8+2*1+3*3] = [7+18+6, 8+2+9] = [31, 19]
        // [4*7+5*9+6*2, 4*8+5*1+6*3] = [28+45+12, 32+5+18] = [85, 55]
        
        Tensor c = MatMul(a.View(), b.View());
        
        assert(c.Shape()[0] == 2);
        assert(c.Shape()[1] == 2);
        assert(is_close(c.Data()[0], 31.0f));
        assert(is_close(c.Data()[1], 19.0f));
        assert(is_close(c.Data()[2], 85.0f));
        assert(is_close(c.Data()[3], 55.0f));
        
        std::cout << "  MatMul passed." << std::endl;
    }

    // 2. Add
    {
        Tensor a({2, 2}, {1, 2, 3, 4});
        Tensor b({2, 2}, {10, 20, 30, 40});
        Tensor c = Add(a.View(), b.View());
        
        assert(c.Data()[0] == 11.0f);
        assert(c.Data()[3] == 44.0f);
        
        std::cout << "  Add passed." << std::endl;
    }

    // 3. Add Broadcast
    {
        Tensor a({2, 2}, {1, 2, 3, 4});
        Tensor b({2}, {10, 20}); // Bias
        Tensor c = Add(a.View(), b.View());
        
        // [[1+10, 2+20], [3+10, 4+20]] = [[11, 22], [13, 24]]
        assert(c.Data()[0] == 11.0f);
        assert(c.Data()[1] == 22.0f);
        assert(c.Data()[2] == 13.0f);
        assert(c.Data()[3] == 24.0f);
        
        std::cout << "  Add Broadcast passed." << std::endl;
    }

    // 4. Softmax
    {
        Tensor a({2}, {1.0f, 2.0f});
        Tensor s = Softmax(a.View());
        
        float sum = s.Data()[0] + s.Data()[1];
        assert(is_close(sum, 1.0f));
        assert(s.Data()[1] > s.Data()[0]);
        
        std::cout << "  Softmax passed." << std::endl;
    }
    
    // 5. LayerNorm
    {
        Tensor a({2}, {1.0f, 3.0f}); // Mean=2, Var=1, Std=1
        Tensor gamma({2}, {1.0f, 1.0f});
        Tensor beta({2}, {0.0f, 0.0f});
        
        Tensor ln = LayerNorm(a.View(), gamma.View(), beta.View());
        
        // (1-2)/1 = -1
        // (3-2)/1 = 1
        assert(is_close(ln.Data()[0], -1.0f, 1e-3f));
        assert(is_close(ln.Data()[1], 1.0f, 1e-3f));
        
        std::cout << "  LayerNorm passed." << std::endl;
    }
}

int main() {
    test_ops();
    return 0;
}
