#include "src/core/hashtable.hpp"
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

bool sequence_contains(const core::Sequence<std::string>& sequence, const std::string& value) {
    for (size_t i = 0; i < sequence.GetLength(); ++i) {
        if (sequence.Get(i) == value) {
            return true;
        }
    }
    return false;
}

bool sequence_contains(const core::Sequence<int>& sequence, int value) {
    for (size_t i = 0; i < sequence.GetLength(); ++i) {
        if (sequence.Get(i) == value) {
            return true;
        }
    }
    return false;
}

void test_hashtable() {
    std::cout << "Testing HashTable..." << std::endl;

    core::HashTable<std::string, int> table(8);
    size_t initial_capacity = table.GetCapacity();

    // Test Add and Get
    table.Add("one", 1);
    table.Add("two", 2);

    assert(table.Get("one") == 1);
    assert(table.Get("two") == 2);
    assert(table.GetCount() == 2);

    // Test ContainsKey
    assert(table.ContainsKey("one"));
    assert(!table.ContainsKey("three"));

    // Test GetKeys/GetValues
    std::unique_ptr<core::Sequence<std::string> > keys = table.GetKeys();
    std::unique_ptr<core::Sequence<int> > values = table.GetValues();
    assert(keys->GetLength() == 2);
    assert(values->GetLength() == 2);
    assert(sequence_contains(*keys, "one"));
    assert(sequence_contains(*keys, "two"));
    assert(sequence_contains(*values, 1));
    assert(sequence_contains(*values, 2));

    // Test Remove
    table.Remove("one");
    assert(!table.ContainsKey("one"));
    assert(table.GetCount() == 1);

    // Test Resize (force many insertions)
    for (int i = 0; i < 100; ++i) {
        table.Add("key" + std::to_string(i), i);
    }
    assert(table.GetCount() == 101);
    assert(table.Get("key50") == 50);
    size_t expanded_capacity = table.GetCapacity();
    if (!(expanded_capacity > initial_capacity)) {
        std::cerr << "Expected capacity to expand" << std::endl;
        std::exit(1);
    }

    // Test shrink after removals
    for (int i = 0; i < 96; ++i) {
        table.Remove("key" + std::to_string(i));
    }
    assert(table.GetCount() == 5);
    size_t final_capacity = table.GetCapacity();
    if (final_capacity > expanded_capacity || final_capacity < initial_capacity) {
        std::cerr << "Unexpected capacity after shrink" << std::endl;
        std::exit(1);
    }

    std::cout << "  HashTable tests passed." << std::endl;
}

int main() {
    test_hashtable();
    return 0;
}
