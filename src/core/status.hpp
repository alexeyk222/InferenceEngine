#pragma once

#include <string>
#include <iostream>
#include <optional>
#include <type_traits>

namespace core {

enum class StatusCode {
    Ok = 0,
    NotFound,
    AlreadyExists,
    InvalidFormat,
    OutOfBounds,
    IOError,
    InternalError
};

class Status {
private:
    StatusCode code_;
    std::string message_;

public:
    Status(StatusCode code = StatusCode::Ok, const std::string& message = "")
        : code_(code), message_(message) {}

    static Status Ok() { return Status(StatusCode::Ok); }
    
    bool IsOk() const { return code_ == StatusCode::Ok; }
    StatusCode Code() const { return code_; }
    const std::string& Message() const { return message_; }

    std::string ToString() const {
        if (IsOk()) return "OK";
        std::string s;
        switch(code_) {
            case StatusCode::NotFound: s = "NotFound"; break;
            case StatusCode::AlreadyExists: s = "AlreadyExists"; break;
            case StatusCode::InvalidFormat: s = "InvalidFormat"; break;
            case StatusCode::OutOfBounds: s = "OutOfBounds"; break;
            case StatusCode::IOError: s = "IOError"; break;
            case StatusCode::InternalError: s = "InternalError"; break;
            default: s = "Unknown"; break;
        }
        return s + ": " + message_;
    }
};

template <typename T>
class Expected {
private:
    Status status_;
    std::optional<T> value_;

public:
    Expected(T&& value) : status_(Status::Ok()), value_(std::move(value)) {}
    
    // Only enable const T& if T is copyable
    template <typename U = T, typename = typename std::enable_if<std::is_copy_constructible<U>::value>::type>
    Expected(const T& value) : status_(Status::Ok()), value_(value) {}
    
    Expected(Status status) : status_(status), value_(std::nullopt) {}

    bool HasValue() const { return value_.has_value(); }
    
    const T& Value() const & { 
        if (!value_) throw std::runtime_error("Expected has no value: " + status_.ToString());
        return *value_; 
    }
    
    T& Value() & { 
        if (!value_) throw std::runtime_error("Expected has no value: " + status_.ToString());
        return *value_; 
    }

    T&& Value() && {
        if (!value_) throw std::runtime_error("Expected has no value: " + status_.ToString());
        return std::move(*value_);
    }
    
    const Status& GetStatus() const { return status_; }
};

} // namespace core
