#pragma once

#include <vector>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <iostream>

namespace tensor {

// Forward declaration
class TensorView;

class Tensor {
public:
    Tensor() = default;
    Tensor(const std::vector<int>& shape, const std::vector<float>& data = {});
    // explicit Tensor(const std::vector<int>& shape); // Removed to avoid ambiguity

    // Rule of 5 (simplified)
    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) = default;
    Tensor& operator=(const Tensor&) = default;
    Tensor& operator=(Tensor&&) = default;
    ~Tensor() = default;

    const std::vector<int>& Shape() const { return shape_; }
    const std::vector<int>& Strides() const { return strides_; }
    
    float* Data() { return data_.data(); }
    const float* Data() const { return data_.data(); }
    
    size_t Size() const { return data_.size(); }

    // Create a view of the entire tensor
    TensorView View() const;

private:
    std::vector<float> data_;
    std::vector<int> shape_;
    std::vector<int> strides_;

    void CalculateStrides();
};

class TensorView {
public:
    TensorView(float* data, const std::vector<int>& shape, const std::vector<int>& strides);
    TensorView(float* data, const std::vector<int>& shape); // Contiguous strides

    float* Data() const { return data_; }
    const std::vector<int>& Shape() const { return shape_; }
    const std::vector<int>& Strides() const { return strides_; }
    bool IsContiguous() const;
    
    // Operations that return a new view
    TensorView Reshape(const std::vector<int>& new_shape) const;
    TensorView Transpose(int dim1, int dim2) const;
    TensorView Slice(int dim, int start, int end) const;

    // Element access (slow, for debugging)
    float& At(const std::vector<int>& indices) const;

private:
    float* data_;
    std::vector<int> shape_;
    std::vector<int> strides_;
};

} // namespace tensor
