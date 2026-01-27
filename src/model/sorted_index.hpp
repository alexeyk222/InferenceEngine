#pragma once

#include "src/core/idictionary.hpp"
#include "src/core/sequence.hpp"
#include <string>
#include <stdexcept>

namespace model {

template <typename TKey, typename TValue>
class SortedIndex : public core::IDictionary<TKey, TValue> {
private:
    struct KeyValuePair {
        TKey first;
        TValue second;
    };

    core::ArraySequence<KeyValuePair> data_;
    size_t capacity_;

    size_t FindLowerBound(const TKey& key) const {
        size_t left = 0;
        size_t right = data_.GetLength();
        while (left < right) {
            size_t mid = left + (right - left) / 2;
            if (data_.Get(mid).first < key) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        return left;
    }

    void EnsureCapacity(size_t required) {
        if (capacity_ == 0) {
            capacity_ = 1;
        }
        while (capacity_ < required) {
            capacity_ *= 2;
        }
    }

    void InsertionSort() {
        size_t length = data_.GetLength();
        for (size_t i = 1; i < length; ++i) {
            KeyValuePair current = data_.Get(i);
            size_t j = i;
            while (j > 0 && data_.Get(j - 1).first > current.first) {
                data_.Set(j, data_.Get(j - 1));
                --j;
            }
            data_.Set(j, current);
        }
    }

public:
    SortedIndex() : data_(), capacity_(4) {}

    const TValue& Get(const TKey& key) const override {
        size_t index = FindLowerBound(key);
        if (index < data_.GetLength() && data_.Get(index).first == key) {
            return data_.Get(index).second;
        }
        
        throw std::runtime_error("Key not found");
    }

    bool ContainsKey(const TKey& key) const override {
        size_t index = FindLowerBound(key);
        return index < data_.GetLength() && data_.Get(index).first == key;
    }

    void Add(const TKey& key, const TValue& value) override {
        size_t index = FindLowerBound(key);
        if (index < data_.GetLength() && data_.Get(index).first == key) {
            throw std::runtime_error("Key already exists");
        }

        EnsureCapacity(data_.GetLength() + 1);
        data_.InsertAt(index, {key, value});
    }

    void Remove(const TKey& key) override {
        size_t index = FindLowerBound(key);
        if (index >= data_.GetLength() || data_.Get(index).first != key) {
            throw std::runtime_error("Key not found");
        }

        core::ArraySequence<KeyValuePair> new_data(capacity_);
        size_t length = data_.GetLength();
        for (size_t i = 0; i < length; ++i) {
            if (i == index) {
                continue;
            }
            new_data.Append(data_.Get(i));
        }
        data_ = new_data;
    }

    size_t GetCount() const override {
        return data_.GetLength();
    }

    size_t GetCapacity() const override {
        return capacity_;
    }

    std::unique_ptr<core::Sequence<TKey> > GetKeys() const override {
        size_t length = data_.GetLength();
        std::unique_ptr<core::Sequence<TKey> > keys(new core::ArraySequence<TKey>(length));
        for (size_t i = 0; i < length; ++i) {
            keys->Append(data_.Get(i).first);
        }
        return keys;
    }

    std::unique_ptr<core::Sequence<TValue> > GetValues() const override {
        size_t length = data_.GetLength();
        std::unique_ptr<core::Sequence<TValue> > values(new core::ArraySequence<TValue>(length));
        for (size_t i = 0; i < length; ++i) {
            values->Append(data_.Get(i).second);
        }
        return values;
    }
    
    // For benchmarking: allow bulk loading without sorting every time
    void AddUnsorted(const TKey& key, const TValue& value) {
        EnsureCapacity(data_.GetLength() + 1);
        data_.Append({key, value});
    }
    
    void Sort() {
        InsertionSort();
    }
};

} // namespace model
