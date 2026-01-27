#pragma once

#include "idictionary.hpp"
#include "sequence.hpp"
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <utility>

namespace core {

template <typename TKey, typename TValue>
class HashTable : public IDictionary<TKey, TValue> {
private:
    struct KeyValuePair {
        TKey first;
        TValue second;

        KeyValuePair(const TKey& k, const TValue& v) : first(k), second(v) {}
    };

    using Bucket = ListSequence<KeyValuePair>;

    ArraySequence<Bucket> buckets_;
    size_t count_;
    size_t capacity_;
    size_t min_capacity_;

    size_t GetBucketIndex(const TKey& key) const {
        return std::hash<TKey>()(key) % capacity_;
    }

    ArraySequence<Bucket> CreateBuckets(size_t capacity) const {
        ArraySequence<Bucket> buckets(capacity);
        for (size_t i = 0; i < capacity; ++i) {
            buckets.Append(Bucket());
        }
        return buckets;
    }

    void AddToBucket(ArraySequence<Bucket>& buckets, size_t index, const KeyValuePair& pair) const {
        Bucket bucket = buckets.Get(index);
        bucket.Append(pair);
        buckets.Set(index, bucket);
    }

    void Resize(size_t new_capacity) {
        ArraySequence<Bucket> new_buckets = CreateBuckets(new_capacity);

        for (size_t i = 0; i < capacity_; ++i) {
            const Bucket& bucket = buckets_.Get(i);
            for (size_t j = 0; j < bucket.GetLength(); ++j) {
                const KeyValuePair& pair = bucket.Get(j);
                size_t index = std::hash<TKey>()(pair.first) % new_capacity;
                AddToBucket(new_buckets, index, pair);
            }
        }

        buckets_ = std::move(new_buckets);
        capacity_ = new_capacity;
    }

    bool ShouldExpand(size_t next_count) const {
        return next_count * 4 >= capacity_ * 3;
    }

    bool ShouldShrink() const {
        return count_ * 4 <= capacity_;
    }

    void ShrinkIfNeeded() {
        if (!ShouldShrink()) {
            return;
        }
        size_t target_capacity = capacity_ / 2;
        if (target_capacity < min_capacity_) {
            return;
        }
        Resize(target_capacity);
    }

public:
    explicit HashTable(size_t initial_capacity = 16)
        : count_(0),
          capacity_(initial_capacity > 0 ? initial_capacity : 1),
          min_capacity_(initial_capacity > 0 ? initial_capacity : 1) {
        buckets_ = CreateBuckets(capacity_);
    }

    const TValue& Get(const TKey& key) const override {
        size_t index = GetBucketIndex(key);
        const Bucket& bucket = buckets_.Get(index);

        for (size_t i = 0; i < bucket.GetLength(); ++i) {
            const KeyValuePair& pair = bucket.Get(i);
            if (pair.first == key) {
                return pair.second;
            }
        }

        throw std::runtime_error("Key not found");
    }

    bool ContainsKey(const TKey& key) const override {
        size_t index = GetBucketIndex(key);
        const Bucket& bucket = buckets_.Get(index);

        for (size_t i = 0; i < bucket.GetLength(); ++i) {
            if (bucket.Get(i).first == key) {
                return true;
            }
        }
        return false;
    }

    void Add(const TKey& key, const TValue& value) override {
        if (ContainsKey(key)) {
            throw std::runtime_error("Key already exists");
        }

        if (ShouldExpand(count_ + 1)) {
            Resize(capacity_ * 2);
        }

        size_t index = GetBucketIndex(key);
        AddToBucket(buckets_, index, KeyValuePair(key, value));
        ++count_;
    }

    void Remove(const TKey& key) override {
        size_t index = GetBucketIndex(key);
        const Bucket& bucket = buckets_.Get(index);

        Bucket updated;
        bool found = false;
        for (size_t i = 0; i < bucket.GetLength(); ++i) {
            const KeyValuePair& pair = bucket.Get(i);
            if (pair.first == key) {
                found = true;
                continue;
            }
            updated.Append(pair);
        }

        if (!found) {
            throw std::runtime_error("Key not found");
        }

        buckets_.Set(index, updated);
        --count_;
        ShrinkIfNeeded();
    }

    size_t GetCount() const override {
        return count_;
    }

    size_t GetCapacity() const override {
        return capacity_;
    }

    std::unique_ptr<Sequence<TKey> > GetKeys() const override {
        std::unique_ptr<ArraySequence<TKey> > keys(new ArraySequence<TKey>(count_));
        for (size_t i = 0; i < capacity_; ++i) {
            const Bucket& bucket = buckets_.Get(i);
            for (size_t j = 0; j < bucket.GetLength(); ++j) {
                keys->Append(bucket.Get(j).first);
            }
        }
        return keys;
    }

    std::unique_ptr<Sequence<TValue> > GetValues() const override {
        std::unique_ptr<ArraySequence<TValue> > values(new ArraySequence<TValue>(count_));
        for (size_t i = 0; i < capacity_; ++i) {
            const Bucket& bucket = buckets_.Get(i);
            for (size_t j = 0; j < bucket.GetLength(); ++j) {
                values->Append(bucket.Get(j).second);
            }
        }
        return values;
    }
};

} // namespace core
