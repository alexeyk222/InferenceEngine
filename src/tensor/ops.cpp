#include "src/tensor/ops.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace tensor {
namespace ops {

namespace {

void RequireContiguous(const TensorView& view, const char* op_name) {
    if (!view.IsContiguous()) {
        throw std::invalid_argument(std::string(op_name) + " requires contiguous tensor view");
    }
}

} // namespace

Tensor MatMul(const TensorView& a, const TensorView& b) {
    if (a.Shape().size() != 2 || b.Shape().size() != 2) {
        throw std::invalid_argument("MatMul requires 2D tensors");
    }
    
    int M = a.Shape()[0];
    int K = a.Shape()[1];
    int K2 = b.Shape()[0];
    int N = b.Shape()[1];
    
    if (K != K2) {
        throw std::invalid_argument("MatMul dimension mismatch");
    }
    
    Tensor c({M, N});
    float* c_data = c.Data();
    
    // Naive implementation
    // TODO: Optimize (tiling, SIMD, OpenMP)
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                // A[i, k] * B[k, j]
                // Assuming contiguous row-major for now (TensorView might be strided!)
                // Use At() for correctness if strided, or direct access if contiguous.
                // For performance, we should handle strides properly.
                // Let's use At() for correctness first.
                sum += a.At({i, k}) * b.At({k, j});
            }
            c_data[i * N + j] = sum;
        }
    }
    
    return c;
}

Tensor Add(const TensorView& a, const TensorView& b) {
    RequireContiguous(a, "Add");
    RequireContiguous(b, "Add");

    // Simple broadcasting: if b has fewer dims, align to the right.
    // If b has 1 dim and matches last dim of a.
    
    const auto& shape_a = a.Shape();
    const auto& shape_b = b.Shape();
    
    // Case 1: Same shape
    if (shape_a == shape_b) {
        Tensor c(shape_a);
        float* c_data = c.Data();
        // Assuming contiguous for output
        // Input might be strided.
        
        // Iterate over all elements. 
        // To do this generically with strides is complex.
        // Let's assume contiguous for now or use a recursive iterator.
        // For 1D/2D/3D specific cases we can optimize.
        
        // Fallback: Linear index if contiguous, else recursive.
        // Since we need to implement this quickly, let's assume contiguous inputs for now
        // or implement a slow generic loop.
        
        size_t size = c.Size();
        // This is WRONG if inputs are strided non-contiguously.
        // But TensorView::At is slow.
        
        // Let's implement a recursive helper.
        // Or just support 1D, 2D, 3D.
        
        // For now, let's assume contiguous inputs for simple Add.
        // If not contiguous, throw or use slow path.
        
        for (size_t i = 0; i < size; ++i) {
            c_data[i] = a.Data()[i] + b.Data()[i]; 
        }
        return c;
    }
    
    // Case 2: Broadcast bias (B is 1D, matches last dim of A)
    if (shape_b.size() == 1 && shape_b[0] == shape_a.back()) {
        Tensor c(shape_a);
        float* c_data = c.Data();
        int last_dim = shape_a.back();
        size_t outer_size = c.Size() / last_dim;
        
        const float* b_ptr = b.Data(); // Assuming contiguous B
        
        for (size_t i = 0; i < outer_size; ++i) {
            for (int j = 0; j < last_dim; ++j) {
                c_data[i * last_dim + j] = a.Data()[i * last_dim + j] + b_ptr[j];
            }
        }
        return c;
    }
    
    throw std::invalid_argument("Add: shapes not supported for broadcast");
}

Tensor LayerNorm(const TensorView& input, const TensorView& gamma, const TensorView& beta, float eps) {
    RequireContiguous(input, "LayerNorm");
    RequireContiguous(gamma, "LayerNorm");
    RequireContiguous(beta, "LayerNorm");

    // Input: [..., D]
    // Gamma, Beta: [D]
    
    const auto& shape = input.Shape();
    int D = shape.back();
    
    if (gamma.Shape().size() != 1 || gamma.Shape()[0] != D) throw std::invalid_argument("Gamma shape mismatch");
    if (beta.Shape().size() != 1 || beta.Shape()[0] != D) throw std::invalid_argument("Beta shape mismatch");
    
    Tensor output(shape);
    float* out_ptr = output.Data();
    const float* in_ptr = input.Data(); // Assume contiguous
    const float* g_ptr = gamma.Data();
    const float* b_ptr = beta.Data();
    
    size_t outer_size = output.Size() / D;
    
    for (size_t i = 0; i < outer_size; ++i) {
        const float* row = in_ptr + i * D;
        float* out_row = out_ptr + i * D;
        
        // Mean
        float sum = 0.0f;
        for (int j = 0; j < D; ++j) sum += row[j];
        float mean = sum / D;
        
        // Variance
        float sum_sq = 0.0f;
        for (int j = 0; j < D; ++j) {
            float diff = row[j] - mean;
            sum_sq += diff * diff;
        }
        float var = sum_sq / D;
        float inv_std = 1.0f / std::sqrt(var + eps);
        
        // Normalize and scale/shift
        for (int j = 0; j < D; ++j) {
            out_row[j] = (row[j] - mean) * inv_std * g_ptr[j] + b_ptr[j];
        }
    }
    
    return output;
}

Tensor Softmax(const TensorView& input) {
    RequireContiguous(input, "Softmax");

    // Softmax over last dimension
    const auto& shape = input.Shape();
    int D = shape.back();
    
    Tensor output(shape);
    float* out_ptr = output.Data();
    const float* in_ptr = input.Data(); // Assume contiguous
    
    size_t outer_size = output.Size() / D;
    
    for (size_t i = 0; i < outer_size; ++i) {
        const float* row = in_ptr + i * D;
        float* out_row = out_ptr + i * D;
        
        // Max for stability
        float max_val = row[0];
        for (int j = 1; j < D; ++j) {
            if (row[j] > max_val) max_val = row[j];
        }
        
        // Exp and Sum
        float sum = 0.0f;
        for (int j = 0; j < D; ++j) {
            float val = std::exp(row[j] - max_val);
            out_row[j] = val;
            sum += val;
        }
        
        // Normalize
        float inv_sum = 1.0f / sum;
        for (int j = 0; j < D; ++j) {
            out_row[j] *= inv_sum;
        }
    }
    
    return output;
}

Tensor Gelu(const TensorView& input) {
    RequireContiguous(input, "Gelu");

    // Approximate GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    Tensor output(input.Shape());
    size_t size = output.Size();
    const float* in_ptr = input.Data();
    float* out_ptr = output.Data();
    
    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEF = 0.044715f;
    
    for (size_t i = 0; i < size; ++i) {
        float x = in_ptr[i];
        float x3 = x * x * x;
        float inner = SQRT_2_OVER_PI * (x + COEF * x3);
        float tanh_val = std::tanh(inner);
        out_ptr[i] = 0.5f * x * (1.0f + tanh_val);
    }
    
    return output;
}

} // namespace ops
} // namespace tensor
