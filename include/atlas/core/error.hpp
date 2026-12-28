#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace atlas::core {

enum class ErrorCode {
    invalid_argument,
    domain_error,
    out_of_range,
    singular_matrix,
    not_converged,
    parse_error,
    io_error,
    database_error,
    configuration_error,
    not_implemented,
    numerical_error,
    internal_error
};

std::string_view error_code_name(ErrorCode code) noexcept;

class AtlasError : public std::runtime_error {
public:
    AtlasError(ErrorCode code, std::string message, std::string context = {})
        : std::runtime_error(build_what(code, message, context)),
          code_(code),
          message_(std::move(message)),
          context_(std::move(context)) {}

    ErrorCode code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }
    const std::string& context() const noexcept { return context_; }

private:
    static std::string build_what(ErrorCode code, const std::string& message,
                                  const std::string& context);

    ErrorCode code_;
    std::string message_;
    std::string context_;
};

struct ErrorInfo {
    ErrorCode code{ErrorCode::internal_error};
    std::string message;
};

template <typename T>
class Result {
public:
    using value_type = T;

    Result(T value) : value_(std::move(value)) {}

    static Result ok(T value) { return Result(std::move(value)); }

    static Result failure(ErrorCode code, std::string message) {
        return Result(ErrorInfo{code, std::move(message)});
    }

    bool has_value() const noexcept { return value_.has_value(); }
    explicit operator bool() const noexcept { return has_value(); }

    T& value() & {
        if (!value_) {
            throw AtlasError(error_.code, error_.message, "Result::value");
        }
        return *value_;
    }

    const T& value() const& {
        if (!value_) {
            throw AtlasError(error_.code, error_.message, "Result::value");
        }
        return *value_;
    }

    T&& value() && {
        if (!value_) {
            throw AtlasError(error_.code, error_.message, "Result::value");
        }
        return std::move(*value_);
    }

    T value_or(T fallback) const {
        return value_ ? *value_ : std::move(fallback);
    }

    const ErrorInfo& error() const {
        if (value_) {
            throw AtlasError(ErrorCode::internal_error,
                             "Result does not contain an error", "Result::error");
        }
        return error_;
    }

    ErrorCode error_code() const noexcept { return error_.code; }
    const std::string& error_message() const noexcept { return error_.message; }

private:
    Result(ErrorInfo error) : error_(std::move(error)) {}

    std::optional<T> value_;
    ErrorInfo error_{};
};

}  // namespace atlas::core
