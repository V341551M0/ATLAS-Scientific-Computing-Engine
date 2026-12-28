#pragma once

#include <cmath>
#include <limits>
#include <type_traits>

#include "atlas/core/error.hpp"

namespace atlas::math {

template <typename T>
struct Tolerance {
    static_assert(std::is_floating_point_v<T>);

    T absolute{static_cast<T>(1e-9)};
    T relative{static_cast<T>(1e-9)};

    constexpr bool operator==(const Tolerance&) const = default;
};

template <typename T>
constexpr Tolerance<T> default_tolerance() noexcept {
    return {static_cast<T>(100) * std::numeric_limits<T>::epsilon(),
            static_cast<T>(100) * std::numeric_limits<T>::epsilon()};
}

template <typename T>
bool is_nan(T value) noexcept {
    return std::isnan(value);
}

template <typename T>
bool is_infinite(T value) noexcept {
    return std::isinf(value);
}

template <typename T>
bool is_finite(T value) noexcept {
    return std::isfinite(value);
}

template <typename T>
bool nearly_equal(T a, T b, Tolerance<T> tolerance = default_tolerance<T>()) noexcept {
    if (tolerance.absolute < static_cast<T>(0) || tolerance.relative < static_cast<T>(0)) {
        return false;
    }
    if (std::isnan(a) || std::isnan(b)) {
        return false;
    }
    if (std::isinf(a) || std::isinf(b)) {
        return a == b;
    }
    if (a == b) {
        return true;
    }
    const T difference = std::abs(a - b);
    const T scale = std::max(std::abs(a), std::abs(b));
    return difference <= std::max(tolerance.absolute, tolerance.relative * scale);
}

template <typename T>
bool nearly_zero(T value, Tolerance<T> tolerance = default_tolerance<T>()) noexcept {
    if (std::isnan(value) || std::isinf(value)) {
        return false;
    }
    return std::abs(value) <= tolerance.absolute;
}

template <typename T>
bool definitely_greater(T a, T b, Tolerance<T> tolerance = default_tolerance<T>()) noexcept {
    return !nearly_equal(a, b, tolerance) && a > b;
}

template <typename T>
bool definitely_less(T a, T b, Tolerance<T> tolerance = default_tolerance<T>()) noexcept {
    return !nearly_equal(a, b, tolerance) && a < b;
}

template <typename T>
T clamp_value(T value, T low, T high) {
    if (low > high) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "clamp lower bound exceeds upper bound", "clamp_value");
    }
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

template <typename T>
T lerp(T a, T b, T t) noexcept {
    return a + t * (b - a);
}

template <typename T>
T safe_divide(T numerator, T denominator, const char* context = "safe_divide") {
    static_assert(std::is_floating_point_v<T>);
    if (denominator == static_cast<T>(0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "division by zero", context);
    }
    const T result = numerator / denominator;
    if (std::isfinite(numerator) && std::isfinite(denominator) && !std::isfinite(result)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "floating-point overflow in division", context);
    }
    return result;
}

}  // namespace atlas::math
