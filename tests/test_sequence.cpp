#include "src/core/sequence.hpp"
#include "src/core/sequence.hpp"
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

using namespace core;

void test_array_sequence() {
    std::cout << "Testing ArraySequence..." << std::endl;

    ArraySequence<int> seq;
    seq.Append(2);
    seq.Prepend(1);
    seq.InsertAt(2, 3);

    assert(seq.GetLength() == 3);
    assert(seq.Get(0) == 1);
    assert(seq.Get(2) == 3);

    seq.Set(1, 5);
    assert(seq.Get(1) == 5);

    std::unique_ptr<Sequence<int> > sub = seq.GetSubsequence(1, 3);
    assert(sub->GetLength() == 2);
    assert(sub->Get(0) == 5);
    assert(sub->Get(1) == 3);

    ArraySequence<int> other;
    other.Append(9);
    std::unique_ptr<Sequence<int> > concat = seq.Concat(other);
    assert(concat->GetLength() == 4);
    assert(concat->Get(3) == 9);

    std::unique_ptr<IIterator<int> > it = seq.GetIterator();
    int sum = 0;
    while (it->HasNext()) {
        sum += it->Next();
    }
    if (sum != 9) {
        std::cerr << "Iterator sum mismatch" << std::endl;
        std::exit(1);
    }

    std::cout << "  ArraySequence tests passed." << std::endl;
}

void test_list_sequence() {
    std::cout << "Testing ListSequence..." << std::endl;

    ListSequence<std::string> seq;
    seq.Append("beta");
    seq.Prepend("alpha");
    seq.InsertAt(2, "delta");
    seq.InsertAt(2, "gamma");

    assert(seq.GetLength() == 4);
    assert(seq.Get(0) == "alpha");
    assert(seq.Get(2) == "gamma");

    seq.Set(1, "bravo");
    assert(seq.Get(1) == "bravo");

    std::unique_ptr<Sequence<std::string> > sub = seq.GetSubsequence(1, 3);
    assert(sub->GetLength() == 2);
    assert(sub->Get(0) == "bravo");
    assert(sub->Get(1) == "gamma");

    ListSequence<std::string> other;
    other.Append("echo");
    std::unique_ptr<Sequence<std::string> > concat = seq.Concat(other);
    assert(concat->GetLength() == 5);
    assert(concat->Get(4) == "echo");

    std::unique_ptr<IIterator<std::string> > it = seq.GetIterator();
    std::string combined;
    while (it->HasNext()) {
        combined += it->Next();
    }
    if (combined != "alphabravogammadelta") {
        std::cerr << "Iterator combine mismatch" << std::endl;
        std::exit(1);
    }

    std::cout << "  ListSequence tests passed." << std::endl;
}

int main() {
    test_array_sequence();
    test_list_sequence();
    return 0;
}
