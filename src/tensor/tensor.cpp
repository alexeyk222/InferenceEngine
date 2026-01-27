#include "src/tensor/tensor.hpp"

namespace tensor {

// --- Tensor ---

Tensor::Tensor(const std::vector<int>& shape, const std::vector<float>& data)
    : shape_(shape) {
    CalculateStrides();
    size_t total_size = 1;
    for (int dim : shape) total_size *= dim;
    
    if (!data.empty()) {
        if (data.size() != total_size) {
            throw std::invalid_argument("Data size does not match shape");
        }
        data_ = data;
    } else {
        data_.resize(total_size, 0.0f);
    }
}

// Tensor::Tensor(const std::vector<int>& shape) : Tensor(shape, {}) {}

void Tensor::CalculateStrides() {
    strides_.resize(shape_.size());
    int stride = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        strides_[i] = stride;
        stride *= shape_[i];
    }
}

TensorView Tensor::View() const {
    // const_cast because TensorView is a view over mutable data usually, 
    // but here we are creating it from a const Tensor? 
    // If Tensor is const, we should probably return a ConstTensorView or just be careful.
    // For simplicity, we'll cast away constness but users should respect it if the source was const.
    // Ideally we'd have TensorView and MutableTensorView.
    return TensorView(const_cast<float*>(data_.data()), shape_, strides_);
}

// --- TensorView ---

TensorView::TensorView(float* data, const std::vector<int>& shape, const std::vector<int>& strides)
    : data_(data), shape_(shape), strides_(strides) {}

TensorView::TensorView(float* data, const std::vector<int>& shape)
    : data_(data), shape_(shape) {
    strides_.resize(shape_.size());
    int stride = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        strides_[i] = stride;
        stride *= shape_[i];
    }
}

bool TensorView::IsContiguous() const {
    if (shape_.empty()) {
        return true;
    }

    int64_t expected = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        if (shape_[i] == 0) {
            return true;
        }
        if (strides_[i] != static_cast<int>(expected)) {
            return false;
        }
        expected *= shape_[i];
    }
    return true;
}

TensorView TensorView::Reshape(const std::vector<int>& new_shape) const {
    // Check if total size matches
    size_t current_size = 1;
    for (int dim : shape_) current_size *= dim;
    
    size_t new_size = 1;
    for (int dim : new_shape) new_size *= dim;
    
    if (current_size != new_size) {
        throw std::invalid_argument("Reshape size mismatch");
    }

    // Only contiguous tensors can be reshaped arbitrarily without copy
    if (!IsContiguous()) {
        throw std::invalid_argument("Reshape requires contiguous view");
    }

    return TensorView(data_, new_shape);
}

TensorView TensorView::Transpose(int dim1, int dim2) const {
    std::vector<int> new_shape = shape_;
    std::vector<int> new_strides = strides_;
    
    std::swap(new_shape[dim1], new_shape[dim2]);
    std::swap(new_strides[dim1], new_strides[dim2]);
    
    return TensorView(data_, new_shape, new_strides);
}

TensorView TensorView::Slice(int dim, int start, int end) const {
    if (dim < 0 || dim >= static_cast<int>(shape_.size())) {
        throw std::out_of_range("Invalid dimension");
    }
    if (start < 0 || end > shape_[dim] || start >= end) {
        throw std::out_of_range("Invalid slice range");
    }
    
    std::vector<int> new_shape = shape_;
    new_shape[dim] = end - start;
    
    // Offset data pointer
    float* new_data = data_ + start * strides_[dim];
    
    return TensorView(new_data, new_shape, strides_);
}

float& TensorView::At(const std::vector<int>& indices) const {
    if (indices.size() != shape_.size()) {
        throw std::invalid_argument("Indices dimension mismatch");
    }
    
    size_t offset = 0;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] < 0 || indices[i] >= shape_[i]) {
            throw std::out_of_range("Index out of bounds");
        }
        offset += indices[i] * strides_[i];
    }
    
    return data_[offset];
}

} // namespace tensor
