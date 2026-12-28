#pragma once

#include <optional>

#include "atlas/math/numeric.hpp"

namespace atlas::math {

class Interval {
public:
    Interval(double lower, double upper);

    static Interval point(double value);
    static Interval centered(double center, double radius);

    double lower() const noexcept { return lower_; }
    double upper() const noexcept { return upper_; }
    double width() const noexcept { return upper_ - lower_; }
    double midpoint() const noexcept { return (lower_ + upper_) * 0.5; }
    double radius() const noexcept { return width() * 0.5; }

    bool contains(double value) const noexcept;
    bool contains(const Interval& other) const noexcept;
    bool overlaps(const Interval& other) const noexcept;
    bool is_point() const noexcept { return lower_ == upper_; }

    Interval operator+(const Interval& rhs) const;
    Interval operator-(const Interval& rhs) const;
    Interval operator*(const Interval& rhs) const;
    Interval operator/(const Interval& rhs) const;
    Interval operator-() const noexcept;
    Interval operator+(double value) const;
    Interval operator-(double value) const;
    Interval operator*(double value) const;
    Interval operator/(double value) const;

    bool operator==(const Interval&) const = default;

private:
    double lower_;
    double upper_;
};

Interval intersection(const Interval& lhs, const Interval& rhs);
Interval hull(const Interval& lhs, const Interval& rhs);
Interval power(const Interval& base, unsigned int exponent);

}  // namespace atlas::math
