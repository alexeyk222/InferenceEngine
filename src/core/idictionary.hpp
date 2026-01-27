#pragma once

#include <cstddef>
#include "sequence.hpp"
#include <memory>

namespace core {

template <typename TKey, typename TValue>
class IDictionary {
public:
    virtual ~IDictionary() = default;

    virtual const TValue& Get(const TKey& key) const = 0;
    virtual bool ContainsKey(const TKey& key) const = 0;
    virtual void Add(const TKey& key, const TValue& value) = 0;
    virtual void Remove(const TKey& key) = 0;
    
    virtual size_t GetCount() const = 0;
    virtual size_t GetCapacity() const = 0;
    virtual std::unique_ptr<Sequence<TKey> > GetKeys() const = 0;
    virtual std::unique_ptr<Sequence<TValue> > GetValues() const = 0;
};

} // namespace core
