#include "src/model/sorted_index.hpp"
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

using namespace model;

void test_sorted_index() {
    std::cout << "Testing SortedIndex..." << std::endl;

    SortedIndex<std::string, int> index;

    // Test Add and Get
    index.Add("c", 3);
    index.Add("a", 1);
    index.Add("b", 2);
    
    assert(index.GetCount() == 3);
    assert(index.Get("a") == 1);
    assert(index.Get("b") == 2);
    assert(index.Get("c") == 3);

    // Test ContainsKey
    assert(index.ContainsKey("a"));
    assert(!index.ContainsKey("d"));

    // Test Remove
    index.Remove("b");
    assert(!index.ContainsKey("b"));
    assert(index.GetCount() == 2);

    // Test GetKeys (should be sorted)
    std::unique_ptr<core::Sequence<std::string> > keys = index.GetKeys();
    assert(keys->GetLength() == 2);
    assert(keys->Get(0) == "a");
    assert(keys->Get(1) == "c");

    // Test AddUnsorted + Sort
    SortedIndex<int, std::string> bulk_index;
    bulk_index.AddUnsorted(3, "c");
    bulk_index.AddUnsorted(1, "a");
    bulk_index.AddUnsorted(2, "b");
    bulk_index.Sort();
    assert(bulk_index.Get(1) == "a");
    assert(bulk_index.Get(2) == "b");
    assert(bulk_index.Get(3) == "c");

    // Test Remove missing key throws
    bool missing_remove_thrown = false;
    try {
        bulk_index.Remove(4);
    } catch (const std::runtime_error&) {
        missing_remove_thrown = true;
    }
    if (!missing_remove_thrown) {
        std::cerr << "Expected remove to throw" << std::endl;
        std::exit(1);
    }

    std::cout << "  SortedIndex tests passed." << std::endl;
}

int main() {
    test_sorted_index();
    return 0;
}
