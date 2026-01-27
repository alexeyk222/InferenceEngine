#include "src/model/model_file.hpp"
#include "src/core/hashtable.hpp"
#include <cstring>
#include <stdexcept>
#include <vector>
#include <iostream>
#include <algorithm>

using namespace core;

namespace model {

namespace {

constexpr uint32_t kMaxTensorCount = 1u << 20;

bool IsRangeWithin(uint64_t file_size, uint64_t offset, uint64_t size) {
    if (offset > file_size) {
        return false;
    }
    return size <= file_size - offset;
}

} // namespace

ModelFile::ModelFile(std::unique_ptr<core::IByteStream> stream)
    : stream_(std::move(stream)) {
    index_ = std::make_unique<core::HashTable<std::string, TensorMeta>>();
}

core::Status ModelFile::Load() {
    core::Status s = ParseHeader();
    if (!s.IsOk()) return s;
    return ParseCatalog();
}

core::Expected<TensorMeta> ModelFile::GetTensorInfo(const std::string& name) const {
    if (!index_->ContainsKey(name)) {
        return core::Status(core::StatusCode::NotFound, "Tensor not found: " + name);
    }
    return index_->Get(name);
}

std::vector<std::string> ModelFile::GetTensorNames() const {
    std::unique_ptr<core::Sequence<std::string> > keys = index_->GetKeys();
    std::vector<std::string> names;
    names.reserve(keys->GetLength());
    for (size_t i = 0; i < keys->GetLength(); ++i) {
        names.push_back(keys->Get(i));
    }
    return names;
}

core::Status ModelFile::ParseHeader() {
    core::Status s = stream_->Read(&header_, sizeof(header_), 0);
    if (!s.IsOk()) return s;

    uint64_t file_size = static_cast<uint64_t>(stream_->Size());
    if (!IsRangeWithin(file_size, 0, sizeof(header_))) {
        return core::Status(core::StatusCode::OutOfBounds, "Header exceeds file size");
    }

    if (std::strncmp(header_.magic, "LMOD", 4) != 0) {
        return core::Status(core::StatusCode::InvalidFormat, "Invalid file format: magic mismatch");
    }
    
    if (header_.version != 1) {
        return core::Status(core::StatusCode::InvalidFormat, "Unsupported version: " + std::to_string(header_.version));
    }

    if (header_.num_tensors > kMaxTensorCount) {
        return core::Status(core::StatusCode::InvalidFormat, "Too many tensors: " + std::to_string(header_.num_tensors));
    }

    if (header_.catalog_offset > file_size) {
        return core::Status(core::StatusCode::OutOfBounds, "Catalog offset exceeds file size");
    }

    if (header_.data_offset > file_size) {
        return core::Status(core::StatusCode::OutOfBounds, "Data offset exceeds file size");
    }
    return core::Status::Ok();
}

core::Status ModelFile::ParseCatalog() {
    uint64_t file_size = static_cast<uint64_t>(stream_->Size());

    // Read string table size
    uint32_t string_table_size;
    if (!IsRangeWithin(file_size, header_.catalog_offset, sizeof(string_table_size))) {
        return core::Status(core::StatusCode::OutOfBounds, "Catalog header exceeds file size");
    }

    core::Status s = stream_->Read(&string_table_size, sizeof(string_table_size), header_.catalog_offset);
    if (!s.IsOk()) return s;

    uint64_t current_offset = header_.catalog_offset + sizeof(uint32_t);

    // Read string table
    if (!IsRangeWithin(file_size, current_offset, string_table_size)) {
        return core::Status(core::StatusCode::OutOfBounds, "String table exceeds file size");
    }

    std::vector<char> string_table(string_table_size);
    if (string_table_size > 0) {
        s = stream_->Read(string_table.data(), string_table_size, current_offset);
        if (!s.IsOk()) return s;
    }
    current_offset += string_table_size;

    uint64_t catalog_entries_size = static_cast<uint64_t>(header_.num_tensors) * sizeof(CatalogEntry);
    if (!IsRangeWithin(file_size, current_offset, catalog_entries_size)) {
        return core::Status(core::StatusCode::OutOfBounds, "Catalog entries exceed file size");
    }

    uint64_t shapes_blob_start = current_offset + catalog_entries_size;
    if (shapes_blob_start > file_size) {
        return core::Status(core::StatusCode::OutOfBounds, "Shapes blob start exceeds file size");
    }
    
    struct Interval {
        uint64_t start;
        uint64_t end;
        std::string name;
    };
    std::vector<Interval> intervals;

    for (uint32_t i = 0; i < header_.num_tensors; ++i) {
        CatalogEntry entry;
        s = stream_->Read(&entry, sizeof(entry), current_offset);
        if (!s.IsOk()) return s;
        current_offset += sizeof(entry);
        
        TensorMeta meta;
        meta.dtype = static_cast<DType>(entry.dtype);
        meta.offset = entry.data_off;
        meta.size = entry.data_size;
        
        if (entry.name_off < string_table_size) {
            const char* name_start = string_table.data() + entry.name_off;
            size_t name_len = string_table_size - entry.name_off;
            const void* name_end = std::memchr(name_start, '\0', name_len);
            if (!name_end) {
                return core::Status(core::StatusCode::InvalidFormat, "Unterminated name for tensor " + std::to_string(i));
            }
            meta.name.assign(name_start, static_cast<const char*>(name_end) - name_start);
        } else {
            return core::Status(core::StatusCode::InvalidFormat, "Invalid name offset for tensor " + std::to_string(i));
        }

        // Safety check: Bounds
        if (meta.offset + meta.size > file_size) {
            return core::Status(core::StatusCode::OutOfBounds, "Tensor " + meta.name + " exceeds file size");
        }

        // Safety check: Alignment warning
        if (meta.offset % 64 != 0) {
            std::cerr << "Warning: Tensor " << meta.name << " is not 64-byte aligned (offset: " << meta.offset << ")\n";
        }

        intervals.push_back({meta.offset, meta.offset + meta.size, meta.name});
        
        // Read shape
        meta.shape.resize(entry.ndim);
        if (entry.ndim > 0) {
            uint64_t shape_bytes = static_cast<uint64_t>(entry.ndim) * sizeof(uint32_t);
            uint64_t shape_abs_offset = shapes_blob_start + entry.shape_off;
            if (!IsRangeWithin(file_size, shape_abs_offset, shape_bytes)) {
                return core::Status(core::StatusCode::OutOfBounds, "Shape data exceeds file size for tensor " + meta.name);
            }

            std::vector<uint32_t> shape_u32(entry.ndim);
            s = stream_->Read(shape_u32.data(), shape_bytes, shape_abs_offset);
            if (!s.IsOk()) return s;
            
            for(int j=0; j<entry.ndim; ++j) {
                meta.shape[j] = static_cast<int>(shape_u32[j]);
            }
        }
        
        if (index_->ContainsKey(meta.name)) {
            return core::Status(core::StatusCode::AlreadyExists, "Duplicate tensor name: " + meta.name);
        }
        index_->Add(meta.name, meta);
    }

    // Overlap check
    std::sort(intervals.begin(), intervals.end(), [](const Interval& a, const Interval& b) {
        return a.start < b.start;
    });

    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].start < intervals[i-1].end) {
            return core::Status(core::StatusCode::InvalidFormat, "Overlapping tensors detected: " + intervals[i-1].name + " and " + intervals[i].name);
        }
    }
    return core::Status::Ok();
}

} // namespace model
