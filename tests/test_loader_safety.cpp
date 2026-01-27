#include "src/model/model_file.hpp"
#include "src/core/stream.hpp"
#include <cassert>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>

using namespace model;
using namespace core;

struct ModelArtifacts {
    FileHeader header;
    std::string names;
    std::vector<CatalogEntry> entries;
    std::vector<uint32_t> shapes;
    size_t data_size;
};

FileHeader make_header(uint32_t num_tensors) {
    FileHeader header{};
    std::memcpy(header.magic, "LMOD", 4);
    header.version = 1;
    header.endianness = 0;
    header.num_tensors = num_tensors;
    header.catalog_offset = sizeof(FileHeader);
    header.data_offset = 1024;
    return header;
}

ModelArtifacts make_base_model() {
    ModelArtifacts model{};
    model.header = make_header(2);
    model.names = std::string("tensor1\0tensor2\0", 16);
    model.data_size = 16;

    CatalogEntry e1{};
    e1.name_off = 0;
    e1.dtype = static_cast<uint16_t>(DType::FP32);
    e1.ndim = 1;
    e1.shape_off = 0;
    e1.data_off = 1024;
    e1.data_size = 8;

    CatalogEntry e2{};
    e2.name_off = 8;
    e2.dtype = static_cast<uint16_t>(DType::FP32);
    e2.ndim = 1;
    e2.shape_off = 4;
    e2.data_off = 1032;
    e2.data_size = 8;

    model.entries = {e1, e2};
    model.shapes = {1, 1};
    return model;
}

void write_model(const std::string& filename, const ModelArtifacts& model) {
    std::ofstream out(filename, std::ios::binary);

    FileHeader header = model.header;
    header.num_tensors = static_cast<uint32_t>(model.entries.size());
    out.write(reinterpret_cast<char*>(&header), sizeof(header));

    uint32_t str_table_size = static_cast<uint32_t>(model.names.size());
    out.write(reinterpret_cast<char*>(&str_table_size), sizeof(str_table_size));
    if (!model.names.empty()) {
        out.write(model.names.data(), model.names.size());
    }

    for (const auto& entry : model.entries) {
        out.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
    }

    if (!model.shapes.empty()) {
        out.write(reinterpret_cast<const char*>(model.shapes.data()), model.shapes.size() * sizeof(uint32_t));
    }

    if (model.data_size > 0) {
        out.seekp(static_cast<std::streamoff>(header.data_offset));
        std::vector<char> data(model.data_size, 0);
        out.write(data.data(), data.size());
    }
    out.close();
}

void expect_load_failure(const std::string& filename, StatusCode code, const std::string& label) {
    (void)code;
    auto stream_exp = FileStream::Open(filename);
    assert(stream_exp.HasValue());
    ModelFile model(std::move(stream_exp.Value()));
    Status s = model.Load();
    assert(!s.IsOk());
    assert(s.Code() == code);
    std::cout << "  Caught expected " << label << ": " << s.ToString() << std::endl;
    std::remove(filename.c_str());
}

void test_safety() {
    std::cout << "Testing ModelFile Safety..." << std::endl;

    // 1. Invalid magic
    {
        ModelArtifacts model = make_base_model();
        std::memcpy(model.header.magic, "BAD!", 4);
        write_model("invalid_magic.lmod", model);
        expect_load_failure("invalid_magic.lmod", StatusCode::InvalidFormat, "invalid magic");
    }

    // 2. Invalid version
    {
        ModelArtifacts model = make_base_model();
        model.header.version = 99;
        write_model("invalid_version.lmod", model);
        expect_load_failure("invalid_version.lmod", StatusCode::InvalidFormat, "invalid version");
    }

    // 3. Out of bounds catalog offset
    {
        ModelArtifacts model = make_base_model();
        model.header.catalog_offset = 5000;
        model.header.data_offset = sizeof(FileHeader);
        model.data_size = 0;
        write_model("oob_catalog_offset.lmod", model);
        expect_load_failure("oob_catalog_offset.lmod", StatusCode::OutOfBounds, "catalog offset");
    }

    // 4. Out of bounds data offset
    {
        ModelArtifacts model = make_base_model();
        model.header.data_offset = 5000;
        model.data_size = 0;
        write_model("oob_data_offset.lmod", model);
        expect_load_failure("oob_data_offset.lmod", StatusCode::OutOfBounds, "data offset");
    }

    // 5. Invalid name offset
    {
        ModelArtifacts model = make_base_model();
        model.entries[0].name_off = static_cast<uint32_t>(model.names.size() + 4);
        write_model("oob_name_offset.lmod", model);
        expect_load_failure("oob_name_offset.lmod", StatusCode::InvalidFormat, "name offset");
    }

    // 6. Out of bounds shape offset
    {
        ModelArtifacts model = make_base_model();
        model.entries[0].ndim = 2;
        model.entries[0].shape_off = 4096;
        model.shapes.clear();
        write_model("oob_shape_offset.lmod", model);
        expect_load_failure("oob_shape_offset.lmod", StatusCode::OutOfBounds, "shape offset");
    }

    // 7. Out of bounds tensor data
    {
        ModelArtifacts model = make_base_model();
        model.entries[0].data_off = 2000;
        model.entries[0].data_size = 100;
        model.data_size = 200;
        write_model("out_of_bounds.lmod", model);
        expect_load_failure("out_of_bounds.lmod", StatusCode::OutOfBounds, "tensor data bounds");
    }

    // 8. Overlapping tensors
    {
        ModelArtifacts model = make_base_model();
        model.entries[0].data_off = 1024;
        model.entries[0].data_size = 100;
        model.entries[1].data_off = 1050;
        model.entries[1].data_size = 100;
        model.data_size = 200;
        write_model("overlap.lmod", model);
        expect_load_failure("overlap.lmod", StatusCode::InvalidFormat, "overlap");
    }
}

int main() {
    test_safety();
    return 0;
}
