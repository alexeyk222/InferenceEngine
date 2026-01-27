#pragma once

#include "src/model/model_format.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace model {

struct LmodTensorSpec {
    std::string name;
    DType dtype;
    std::vector<uint32_t> shape;
    std::vector<uint8_t> data;
};

inline uint64_t AlignUp(uint64_t value, uint64_t alignment) {
    if (alignment == 0) {
        return value;
    }
    uint64_t remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }
    return value + (alignment - remainder);
}

inline void WriteLmodFile(const std::string& path,
                          const std::vector<LmodTensorSpec>& tensors,
                          uint64_t alignment = 64) {
    uint64_t align = alignment == 0 ? 1 : alignment;
    std::string string_table;
    std::vector<uint32_t> shapes_blob;
    std::vector<CatalogEntry> entries;
    entries.reserve(tensors.size());

    for (const auto& tensor : tensors) {
        CatalogEntry entry{};
        entry.name_off = static_cast<uint32_t>(string_table.size());
        entry.dtype = static_cast<uint16_t>(tensor.dtype);
        entry.ndim = static_cast<uint8_t>(tensor.shape.size());
        entry.reserved = 0;
        entry.shape_off = static_cast<uint32_t>(shapes_blob.size() * sizeof(uint32_t));
        entry.data_size = static_cast<uint64_t>(tensor.data.size());

        string_table.append(tensor.name);
        string_table.push_back('\0');

        for (uint32_t dim : tensor.shape) {
            shapes_blob.push_back(dim);
        }

        entries.push_back(entry);
    }

    uint64_t catalog_size = sizeof(uint32_t)
        + static_cast<uint64_t>(string_table.size())
        + static_cast<uint64_t>(entries.size()) * sizeof(CatalogEntry)
        + static_cast<uint64_t>(shapes_blob.size()) * sizeof(uint32_t);

    uint64_t data_offset = AlignUp(sizeof(FileHeader) + catalog_size, align);
    uint64_t current_data_offset = data_offset;

    for (auto& entry : entries) {
        current_data_offset = AlignUp(current_data_offset, align);
        entry.data_off = current_data_offset;
        current_data_offset += entry.data_size;
    }

    FileHeader header{};
    std::memcpy(header.magic, "LMOD", 4);
    header.version = 1;
    header.endianness = 0;
    header.num_tensors = static_cast<uint32_t>(entries.size());
    header.catalog_offset = sizeof(FileHeader);
    header.data_offset = data_offset;

    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));

    uint32_t string_table_size = static_cast<uint32_t>(string_table.size());
    out.write(reinterpret_cast<const char*>(&string_table_size), sizeof(string_table_size));
    if (string_table_size > 0) {
        out.write(string_table.data(), string_table.size());
    }

    for (const auto& entry : entries) {
        out.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
    }

    if (!shapes_blob.empty()) {
        out.write(reinterpret_cast<const char*>(shapes_blob.data()),
                  shapes_blob.size() * sizeof(uint32_t));
    }

    uint64_t current_pos = sizeof(FileHeader) + catalog_size;
    if (current_pos < data_offset) {
        std::vector<char> padding(data_offset - current_pos, 0);
        out.write(padding.data(), padding.size());
        current_pos = data_offset;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& entry = entries[i];
        if (current_pos < entry.data_off) {
            std::vector<char> padding(entry.data_off - current_pos, 0);
            out.write(padding.data(), padding.size());
            current_pos = entry.data_off;
        }

        if (!tensors[i].data.empty()) {
            out.write(reinterpret_cast<const char*>(tensors[i].data.data()),
                      tensors[i].data.size());
            current_pos += tensors[i].data.size();
        }
    }
}

} // namespace model
