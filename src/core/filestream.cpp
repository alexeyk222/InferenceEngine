#include "stream.hpp"
#include <cstdio>
#include <stdexcept>

namespace core {

FileStream::FileStream(const std::string& path, FILE* file, size_t size) 
    : path_(path), file_(file), size_(size) {}

Expected<std::unique_ptr<FileStream> > FileStream::Open(const std::string& path) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) {
        return Status(StatusCode::NotFound, "Failed to open file: " + path);
    }

    // Get file size
    std::fseek(file, 0, SEEK_END);
    long size = std::ftell(file);
    if (size < 0) {
        std::fclose(file);
        return Status(StatusCode::IOError, "Failed to get file size: " + path);
    }
    std::rewind(file);

    return Expected<std::unique_ptr<FileStream> >(std::unique_ptr<FileStream>(new FileStream(path, file, static_cast<size_t>(size))));
}

FileStream::~FileStream() noexcept {
    if (file_) {
        std::fclose(file_);
    }
}

Status FileStream::Read(void* buffer, size_t size, size_t offset) {
    if (offset + size > size_) {
        return Status(StatusCode::OutOfBounds, "Read attempt beyond file size");
    }

    if (std::fseek(file_, static_cast<long>(offset), SEEK_SET) != 0) {
        return Status(StatusCode::IOError, "Seek failed");
    }

    size_t read_count = std::fread(buffer, 1, size, file_);
    if (read_count != size) {
        return Status(StatusCode::IOError, "Read failed or incomplete");
    }
    return Status::Ok();
}

size_t FileStream::Size() const {
    return size_;
}

} // namespace core
