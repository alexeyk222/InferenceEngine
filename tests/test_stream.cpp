#include "src/core/stream.hpp"
#include <cassert>
#include <iostream>
#include <vector>
#include <cstring>
#include <fstream>
#include <string>
#include <cstdio>

void test_filestream() {
    std::cout << "Testing FileStream..." << std::endl;

    // Create a dummy file
    const std::string filename = "test_data.bin";
    const std::vector<uint8_t> data = {0x01, 0x02, 0x03, 0x04, 0x05};
    {
        std::ofstream out(filename, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()), data.size());
    }

    auto fs_exp = core::FileStream::Open(filename);
    assert(fs_exp.HasValue());
    auto& fs = *fs_exp.Value();
    assert(fs.Size() == 5);

    std::vector<uint8_t> buffer(3);
    core::Status s = fs.Read(buffer.data(), 3, 1); // Read 0x02, 0x03, 0x04
    assert(s.IsOk());

    assert(buffer[0] == 0x02);
    assert(buffer[1] == 0x03);
    assert(buffer[2] == 0x04);

    std::cout << "  Read test passed." << std::endl;

    s = fs.Read(buffer.data(), 1, 10); // Out of bounds
    assert(!s.IsOk());
    assert(s.Code() == core::StatusCode::OutOfBounds);
    std::cout << "  Out of bounds test passed." << std::endl;

    // Cleanup
    std::remove(filename.c_str());
}

int main() {
    test_filestream();
    return 0;
}
