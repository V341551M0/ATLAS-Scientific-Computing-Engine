#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "atlas/core/error.hpp"
#include "atlas/math/constants.hpp"
#include "atlas/math/numeric.hpp"

namespace atlas::math {

template <typename T>
T power(T base, T exponent) {
    static_assert(std::is_floating_point_v<T>);
    if (base == static_cast<T>(0) && exponent < static_cast<T>(0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "zero cannot be raised to a negative power", "power");
    }
    if (base < static_cast<T>(0) && std::floor(exponent) != exponent) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "negative base requires an integer exponent", "power");
    }
    const T result = std::pow(base, exponent);
    if (std::isfinite(base) && std::isfinite(exponent) && !std::isfinite(result)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "power operation overflowed", "power");
    }
    return result;
}

template <typename T>
T square_root(T value) {
    static_assert(std::is_floating_point_v<T>);
    if (value < static_cast<T>(0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "square root of a negative value", "square_root");
    }
    return std::sqrt(value);
}

template <typename T>
T cube_root(T value) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::cbrt(value);
}

template <typename T>
T nth_root(T value, int degree) {
    static_assert(std::is_floating_point_v<T>);
    if (degree == 0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "zeroth root is undefined", "nth_root");
    }
    if (value < static_cast<T>(0) && degree % 2 == 0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "even root of a negative value", "nth_root");
    }
    if (value == static_cast<T>(0)) {
        return static_cast<T>(0);
    }
    const T magnitude = std::pow(std::abs(value), static_cast<T>(1) / static_cast<T>(degree));
    return value < static_cast<T>(0) ? -magnitude : magnitude;
}

template <typename T>
T exponential(T value) {
    static_assert(std::is_floating_point_v<T>);
    const T result = std::exp(value);
    if (std::isfinite(value) && !std::isfinite(result)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "exponential overflow", "exponential");
    }
    return result;
}

template <typename T>
T logarithm(T value, T base = static_cast<T>(std::numbers::e_v<T>)) {
    static_assert(std::is_floating_point_v<T>);
    if (value <= static_cast<T>(0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "logarithm requires a positive argument", "logarithm");
    }
    if (base <= static_cast<T>(0) || base == static_cast<T>(1)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "logarithm base must be positive and not one", "logarithm");
    }
    if (base == static_cast<T>(std::numbers::e_v<T>)) {
        return std::log(value);
    }
    return std::log(value) / std::log(base);
}

template <typename T>
T logarithm10(T value) {
    static_assert(std::is_floating_point_v<T>);
    if (value <= static_cast<T>(0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "logarithm requires a positive argument", "logarithm10");
    }
    return std::log10(value);
}

template <typename T>
T logarithm2(T value) {
    static_assert(std::is_floating_point_v<T>);
    if (value <= static_cast<T>(0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "logarithm requires a positive argument", "logarithm2");
    }
    return std::log2(value);
}

template <typename T>
T sine(T radians) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::sin(radians);
}

template <typename T>
T cosine(T radians) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::cos(radians);
}

template <typename T>
T tangent(T radians) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::tan(radians);
}

template <typename T>
T cotangent(T radians) {
    static_assert(std::is_floating_point_v<T>);
    return safe_divide(cosine(radians), sine(radians), "cotangent");
}

template <typename T>
T secant(T radians) {
    static_assert(std::is_floating_point_v<T>);
    return safe_divide(static_cast<T>(1), cosine(radians), "secant");
}

template <typename T>
T cosecant(T radians) {
    static_assert(std::is_floating_point_v<T>);
    return safe_divide(static_cast<T>(1), sine(radians), "cosecant");
}

template <typename T>
T arcsine(T value) {
    static_assert(std::is_floating_point_v<T>);
    if (value < static_cast<T>(-1) || value > static_cast<T>(1)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "arcsine argument must lie in [-1, 1]", "arcsine");
    }
    return std::asin(value);
}

template <typename T>
T arccosine(T value) {
    static_assert(std::is_floating_point_v<T>);
    if (value < static_cast<T>(-1) || value > static_cast<T>(1)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "arccosine argument must lie in [-1, 1]", "arccosine");
    }
    return std::acos(value);
}

template <typename T>
T arctangent(T value) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::atan(value);
}

template <typename T>
T arctangent2(T y, T x) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::atan2(y, x);
}

template <typename T>
T hyperbolic_sine(T value) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::sinh(value);
}

template <typename T>
T hyperbolic_cosine(T value) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::cosh(value);
}

template <typename T>
T hyperbolic_tangent(T value) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::tanh(value);
}

template <typename T>
T inverse_hyperbolic_sine(T value) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return std::asinh(value);
}

template <typename T>
T inverse_hyperbolic_cosine(T value) {
    static_assert(std::is_floating_point_v<T>);
    if (value < static_cast<T>(1)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "inverse hyperbolic cosine requires value >= 1",
                               "inverse_hyperbolic_cosine");
    }
    return std::acosh(value);
}

template <typename T>
T inverse_hyperbolic_tangent(T value) {
    static_assert(std::is_floating_point_v<T>);
    if (value <= static_cast<T>(-1) || value >= static_cast<T>(1)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "inverse hyperbolic tangent requires |value| < 1",
                               "inverse_hyperbolic_tangent");
    }
    return std::atanh(value);
}

template <typename T>
constexpr T degrees_to_radians(T degrees) noexcept {
    return degrees * static_cast<T>(std::numbers::pi_v<T>) / static_cast<T>(180);
}

template <typename T>
constexpr T radians_to_degrees(T radians) noexcept {
    return radians * static_cast<T>(180) / static_cast<T>(std::numbers::pi_v<T>);
}

template <typename T>
T sinc(T value) noexcept {
    static_assert(std::is_floating_point_v<T>);
    return nearly_zero(value, Tolerance<T>{std::numeric_limits<T>::epsilon(), 0})
               ? static_cast<T>(1)
               : std::sin(value) / value;
}

template <typename T>
int signum(T value) noexcept {
    static_assert(std::is_arithmetic_v<T>);
    return (value > static_cast<T>(0)) - (value < static_cast<T>(0));
}

std::uint64_t factorial(unsigned int n);
std::uint64_t permutations(unsigned int n, unsigned int k);
std::uint64_t combinations(unsigned int n, unsigned int k);
long double falling_factorial(unsigned int n, unsigned int k);

}  // namespace atlas::math
