#include "atlas/math/interval.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::math {

namespace {

void require_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be finite", "Interval");
    }
}

double next_power(double value, unsigned int exponent, const char* context) {
    const double result = std::pow(value, static_cast<double>(exponent));
    if (std::isfinite(value) && !std::isfinite(result)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "interval power overflow", context);
    }
    return result;
}

}  // namespace

Interval::Interval(double lower, double upper) {
    require_finite(lower, "lower bound");
    require_finite(upper, "upper bound");
    if (lower > upper) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "interval lower bound exceeds upper bound", "Interval");
    }
    lower_ = lower;
    upper_ = upper;
}

Interval Interval::point(double value) { return {value, value}; }

Interval Interval::centered(double center, double radius) {
    require_finite(center, "center");
    require_finite(radius, "radius");
    if (radius < 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "interval radius must be non-negative", "Interval::centered");
    }
    return {center - radius, center + radius};
}

bool Interval::contains(double value) const noexcept {
    return value >= lower_ && value <= upper_;
}

bool Interval::contains(const Interval& other) const noexcept {
    return lower_ <= other.lower_ && other.upper_ <= upper_;
}

bool Interval::overlaps(const Interval& other) const noexcept {
    return lower_ <= other.upper_ && other.lower_ <= upper_;
}

Interval Interval::operator+(const Interval& rhs) const {
    return {lower_ + rhs.lower_, upper_ + rhs.upper_};
}

Interval Interval::operator-(const Interval& rhs) const {
    return {lower_ - rhs.upper_, upper_ - rhs.lower_};
}

Interval Interval::operator*(const Interval& rhs) const {
    const std::array<double, 4> products{lower_ * rhs.lower_, lower_ * rhs.upper_,
                                         upper_ * rhs.lower_, upper_ * rhs.upper_};
    const auto [minimum, maximum] = std::minmax_element(products.begin(), products.end());
    return {*minimum, *maximum};
}

Interval Interval::operator/(const Interval& rhs) const {
    if (rhs.contains(0.0)) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "interval division by an interval containing zero",
                               "Interval::operator/");
    }
    return *this * Interval{1.0 / rhs.upper_, 1.0 / rhs.lower_};
}

Interval Interval::operator-() const noexcept { return {-upper_, -lower_}; }

Interval Interval::operator+(double value) const { return *this + Interval::point(value); }

Interval Interval::operator-(double value) const { return *this - Interval::point(value); }

Interval Interval::operator*(double value) const { return *this * Interval::point(value); }

Interval Interval::operator/(double value) const {
    if (value == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error, "division by zero",
                               "Interval::operator/");
    }
    return *this * Interval::point(1.0 / value);
}

Interval intersection(const Interval& lhs, const Interval& rhs) {
    const double lower = std::max(lhs.lower(), rhs.lower());
    const double upper = std::min(lhs.upper(), rhs.upper());
    if (lower > upper) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "intervals do not intersect", "intersection");
    }
    return {lower, upper};
}

Interval hull(const Interval& lhs, const Interval& rhs) {
    return {std::min(lhs.lower(), rhs.lower()), std::max(lhs.upper(), rhs.upper())};
}

Interval power(const Interval& base, unsigned int exponent) {
    if (exponent == 0) {
        return Interval::point(1.0);
    }
    if (exponent == 1) {
        return base;
    }
    if (exponent % 2U == 1U) {
        return {next_power(base.lower(), exponent, "power"),
                next_power(base.upper(), exponent, "power")};
    }
    const double lower_power = next_power(base.lower(), exponent, "power");
    const double upper_power = next_power(base.upper(), exponent, "power");
    if (base.contains(0.0)) {
        return {0.0, std::max(lower_power, upper_power)};
    }
    return {std::min(lower_power, upper_power), std::max(lower_power, upper_power)};
}

}  // namespace atlas::math
