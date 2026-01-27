#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

namespace core {

template <typename T>
class IIterator {
public:
    virtual ~IIterator() = default;
    virtual bool HasNext() const = 0;
    virtual const T& Next() = 0;
};

template <typename T>
class Sequence {
public:
    virtual ~Sequence() = default;

    virtual size_t GetLength() const = 0;
    virtual const T& Get(size_t index) const = 0;
    virtual void Set(size_t index, const T& value) = 0;
    virtual void Append(const T& value) = 0;
    virtual void Prepend(const T& value) = 0;
    virtual void InsertAt(size_t index, const T& value) = 0;
    virtual std::unique_ptr<Sequence<T> > GetSubsequence(size_t start, size_t end) const = 0;
    virtual std::unique_ptr<Sequence<T> > Concat(const Sequence<T>& other) const = 0;
    virtual std::unique_ptr<IIterator<T> > GetIterator() const = 0;
};

template <typename T>
class ArraySequence : public Sequence<T> {
public:
    ArraySequence() : size_(0), capacity_(4), data_(new T[capacity_]) {}
    explicit ArraySequence(size_t capacity)
        : size_(0), capacity_(capacity > 0 ? capacity : 1), data_(new T[capacity_]) {}

    ArraySequence(const ArraySequence& other)
        : size_(other.size_), capacity_(other.capacity_), data_(new T[capacity_]) {
        for (size_t i = 0; i < size_; ++i) {
            data_[i] = other.data_[i];
        }
    }

    ArraySequence& operator=(ArraySequence other) {
        Swap(other);
        return *this;
    }

    ~ArraySequence() override {
        delete[] data_;
    }

    size_t GetLength() const override {
        return size_;
    }

    const T& Get(size_t index) const override {
        if (index >= size_) {
            throw std::out_of_range("Index out of range");
        }
        return data_[index];
    }

    void Set(size_t index, const T& value) override {
        if (index >= size_) {
            throw std::out_of_range("Index out of range");
        }
        data_[index] = value;
    }

    void Append(const T& value) override {
        EnsureCapacity(size_ + 1);
        data_[size_] = value;
        ++size_;
    }

    void Prepend(const T& value) override {
        InsertAt(0, value);
    }

    void InsertAt(size_t index, const T& value) override {
        if (index > size_) {
            throw std::out_of_range("Index out of range");
        }
        EnsureCapacity(size_ + 1);
        for (size_t i = size_; i > index; --i) {
            data_[i] = data_[i - 1];
        }
        data_[index] = value;
        ++size_;
    }

    std::unique_ptr<Sequence<T> > GetSubsequence(size_t start, size_t end) const override {
        if (start > end || end > size_) {
            throw std::out_of_range("Index out of range");
        }
        std::unique_ptr<ArraySequence<T> > result(new ArraySequence<T>(end - start));
        for (size_t i = start; i < end; ++i) {
            result->Append(data_[i]);
        }
        return result;
    }

    std::unique_ptr<Sequence<T> > Concat(const Sequence<T>& other) const override {
        std::unique_ptr<ArraySequence<T> > result(new ArraySequence<T>(size_ + other.GetLength()));
        for (size_t i = 0; i < size_; ++i) {
            result->Append(data_[i]);
        }
        for (size_t i = 0; i < other.GetLength(); ++i) {
            result->Append(other.Get(i));
        }
        return result;
    }

    std::unique_ptr<IIterator<T> > GetIterator() const override {
        return std::unique_ptr<IIterator<T> >(new ArrayIterator(this));
    }

private:
    class ArrayIterator : public IIterator<T> {
    public:
        explicit ArrayIterator(const ArraySequence<T>* sequence)
            : sequence_(sequence), index_(0) {}

        bool HasNext() const override {
            return index_ < sequence_->size_;
        }

        const T& Next() override {
            if (!HasNext()) {
                throw std::out_of_range("Iterator out of range");
            }
            return sequence_->data_[index_++];
        }

    private:
        const ArraySequence<T>* sequence_;
        size_t index_;
    };

    void EnsureCapacity(size_t required) {
        if (required <= capacity_) {
            return;
        }
        size_t new_capacity = capacity_ > 0 ? capacity_ * 2 : 1;
        while (new_capacity < required) {
            new_capacity *= 2;
        }
        T* new_data = new T[new_capacity];
        for (size_t i = 0; i < size_; ++i) {
            new_data[i] = data_[i];
        }
        delete[] data_;
        data_ = new_data;
        capacity_ = new_capacity;
    }

    void Swap(ArraySequence& other) {
        std::swap(size_, other.size_);
        std::swap(capacity_, other.capacity_);
        std::swap(data_, other.data_);
    }

    size_t size_;
    size_t capacity_;
    T* data_;
};

template <typename T>
class ListSequence : public Sequence<T> {
public:
    ListSequence() : head_(nullptr), tail_(nullptr), size_(0) {}

    ListSequence(const ListSequence& other) : head_(nullptr), tail_(nullptr), size_(0) {
        Node* current = other.head_;
        while (current) {
            Append(current->value);
            current = current->next;
        }
    }

    ListSequence& operator=(ListSequence other) {
        Swap(other);
        return *this;
    }

    ~ListSequence() override {
        Clear();
    }

    size_t GetLength() const override {
        return size_;
    }

    const T& Get(size_t index) const override {
        return GetNode(index)->value;
    }

    void Set(size_t index, const T& value) override {
        GetNode(index)->value = value;
    }

    void Append(const T& value) override {
        Node* node = new Node(value);
        if (!tail_) {
            head_ = node;
            tail_ = node;
        } else {
            tail_->next = node;
            tail_ = node;
        }
        ++size_;
    }

    void Prepend(const T& value) override {
        Node* node = new Node(value);
        node->next = head_;
        head_ = node;
        if (!tail_) {
            tail_ = node;
        }
        ++size_;
    }

    void InsertAt(size_t index, const T& value) override {
        if (index > size_) {
            throw std::out_of_range("Index out of range");
        }
        if (index == 0) {
            Prepend(value);
            return;
        }
        if (index == size_) {
            Append(value);
            return;
        }
        Node* prev = GetNode(index - 1);
        Node* node = new Node(value);
        node->next = prev->next;
        prev->next = node;
        ++size_;
    }

    std::unique_ptr<Sequence<T> > GetSubsequence(size_t start, size_t end) const override {
        if (start > end || end > size_) {
            throw std::out_of_range("Index out of range");
        }
        std::unique_ptr<ListSequence<T> > result(new ListSequence<T>());
        if (start == end) {
            return result;
        }
        Node* current = GetNode(start);
        for (size_t i = start; i < end; ++i) {
            result->Append(current->value);
            current = current->next;
        }
        return result;
    }

    std::unique_ptr<Sequence<T> > Concat(const Sequence<T>& other) const override {
        std::unique_ptr<ListSequence<T> > result(new ListSequence<T>());
        Node* current = head_;
        while (current) {
            result->Append(current->value);
            current = current->next;
        }
        for (size_t i = 0; i < other.GetLength(); ++i) {
            result->Append(other.Get(i));
        }
        return result;
    }

    std::unique_ptr<IIterator<T> > GetIterator() const override {
        return std::unique_ptr<IIterator<T> >(new ListIterator(head_));
    }

private:
    struct Node {
        explicit Node(const T& value) : value(value), next(nullptr) {}
        T value;
        Node* next;
    };

    class ListIterator : public IIterator<T> {
    public:
        explicit ListIterator(Node* current) : current_(current) {}

        bool HasNext() const override {
            return current_ != nullptr;
        }

        const T& Next() override {
            if (!HasNext()) {
                throw std::out_of_range("Iterator out of range");
            }
            Node* node = current_;
            current_ = current_->next;
            return node->value;
        }

    private:
        Node* current_;
    };

    Node* GetNode(size_t index) const {
        if (index >= size_) {
            throw std::out_of_range("Index out of range");
        }
        Node* current = head_;
        for (size_t i = 0; i < index; ++i) {
            current = current->next;
        }
        return current;
    }

    void Clear() {
        Node* current = head_;
        while (current) {
            Node* next = current->next;
            delete current;
            current = next;
        }
        head_ = nullptr;
        tail_ = nullptr;
        size_ = 0;
    }

    void Swap(ListSequence& other) {
        std::swap(head_, other.head_);
        std::swap(tail_, other.tail_);
        std::swap(size_, other.size_);
    }

    Node* head_;
    Node* tail_;
    size_t size_;
};

} // namespace core
