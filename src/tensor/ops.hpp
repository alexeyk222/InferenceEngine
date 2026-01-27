#pragma once

#include "src/tensor/tensor.hpp"

namespace tensor {
namespace ops {

Tensor MatMul(const TensorView& a, const TensorView& b);
// Add, LayerNorm, Softmax и Gelu требуют contiguous представлений.
Tensor Add(const TensorView& a, const TensorView& b);
Tensor LayerNorm(const TensorView& input, const TensorView& gamma, const TensorView& beta, float eps = 1e-5f);
Tensor Softmax(const TensorView& input);
Tensor Gelu(const TensorView& input);

} // namespace ops
} // namespace tensor
