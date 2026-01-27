#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

void test_graph_bench_cli() {
    const std::string csv_path = "bench_graph_test.csv";
    std::remove(csv_path.c_str());

    const std::string cmd = "./gpt2_inference bench graph --csv " + csv_path;
    int result = std::system(cmd.c_str());
    (void)result;
    assert(result == 0);

    std::ifstream in(csv_path);
    assert(in.is_open());

    std::string header;
    assert(static_cast<bool>(std::getline(in, header)));
    assert(header == "Name,Duration_ms");

    std::string row;
    assert(static_cast<bool>(std::getline(in, row)));
    assert(!row.empty());

    std::cout << "Graph bench CLI smoke test passed." << std::endl;
}

int main() {
    test_graph_bench_cli();
    return 0;
}
