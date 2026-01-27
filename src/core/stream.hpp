#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <stdexcept>

#include "src/core/status.hpp"

namespace core {

// Simple Span implementation for C++17
template <typename T>
class Span {
public:
    Span() : ptr_(nullptr), size_(0) {}
    Span(T* ptr, size_t size) : ptr_(ptr), size_(size) {}
    
    T* data() const { return ptr_; }
    size_t size() const { return size_; }
    
    T& operator[](size_t idx) const { return ptr_[idx]; }
    
    T* begin() const { return ptr_; }
    T* end() const { return ptr_ + size_; }

private:
    T* ptr_;
    size_t size_;
};

class IByteStream {
public:
    virtual ~IByteStream() noexcept = default;

    // Reads data at specific offset into the provided buffer
    virtual Status Read(void* buffer, size_t size, size_t offset) = 0;

    // Returns the total size of the stream (file)
    virtual size_t Size() const = 0;
};

class FileStream : public IByteStream {
public:
    static Expected<std::unique_ptr<FileStream> > Open(const std::string& path);
    ~FileStream() noexcept override;

    Status Read(void* buffer, size_t size, size_t offset) override;
    size_t Size() const override;

private:
    explicit FileStream(const std::string& path, FILE* file, size_t size);
    std::string path_;
    FILE* file_;
    size_t size_;
};

} // namespace core
