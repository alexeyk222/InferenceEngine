#include "src/model/model_file.hpp"
#include "src/core/stream.hpp"
#include <cassert>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>

using namespace model;
using namespace core;

void test_loader() {
    std::cout << "Testing ModelFile Loader..." << std::endl;

    const std::string filename = "test_model.lmod";
    
    // Create a dummy LMOD file
    {
        std::ofstream out(filename, std::ios::binary);
        
        // 1. Header
        FileHeader header;
        std::memcpy(header.magic, "LMOD", 4);
        header.version = 1;
        header.endianness = 0;
        header.num_tensors = 1;
        header.catalog_offset = sizeof(FileHeader);
        header.data_offset = 1024; // Arbitrary
        
        out.write(reinterpret_cast<char*>(&header), sizeof(header));
        
        // 2. String Table
        const std::string name = "tensor1";
        uint32_t str_table_size = static_cast<uint32_t>(name.length() + 1);
        out.write(reinterpret_cast<char*>(&str_table_size), sizeof(str_table_size));
        out.write(name.c_str(), str_table_size);
        
        // 3. Catalog Entry
        CatalogEntry entry;
        entry.name_off = 0;
        entry.dtype = static_cast<uint16_t>(DType::FP32);
        entry.ndim = 1;
        entry.reserved = 0;
        entry.shape_off = 0; // Offset 0 in shapes blob
        entry.data_off = header.data_offset;
        entry.data_size = 10 * sizeof(float);
        
        out.write(reinterpret_cast<char*>(&entry), sizeof(entry));
        
        // 4. Shapes Blob
        uint32_t shape_val = 10;
        out.write(reinterpret_cast<char*>(&shape_val), sizeof(shape_val));
        
        // 5. Data (at data_offset)
        out.seekp(header.data_offset);
        std::vector<float> data(10, 1.0f);
        out.write(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));
    }

    auto stream_exp = FileStream::Open(filename);
    assert(stream_exp.HasValue());
    auto stream = std::move(stream_exp.Value());
    ModelFile model(std::move(stream));
    Status s = model.Load();
    assert(s.IsOk());
    
    auto meta_exp = model.GetTensorInfo("tensor1");
    assert(meta_exp.HasValue());
    const auto& meta = meta_exp.Value();
    (void)meta;
    
    assert(meta.name == "tensor1");
    assert(meta.dtype == DType::FP32);
    assert(meta.shape.size() == 1);
    assert(meta.shape[0] == 10);
    assert(meta.size == 10 * sizeof(float));
    
    std::cout << "  Loader test passed." << std::endl;
    
    std::remove(filename.c_str());
}

int main() {
    test_loader();
    return 0;
}
