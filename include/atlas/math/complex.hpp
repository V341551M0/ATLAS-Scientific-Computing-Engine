#pragma once

#include <iosfwd>

#include "atlas/math/numeric.hpp"

namespace atlas::math {

class Complex {
public:
    constexpr Complex() noexcept = default;
    constexpr Complex(double real, double imag = 0.0) noexcept : real_(real), imag_(imag) {}

    constexpr double real() const noexcept { return real_; }
    constexpr double imag() const noexcept { return imag_; }

    constexpr Complex& operator+=(const Complex& rhs) noexcept {
        real_ += rhs.real_;
        imag_ += rhs.imag_;
        return *this;
    }

    constexpr Complex& operator-=(const Complex& rhs) noexcept {
        real_ -= rhs.real_;
        imag_ -= rhs.imag_;
        return *this;
    }

    constexpr Complex& operator*=(const Complex& rhs) noexcept {
        const double real = real_ * rhs.real_ - imag_ * rhs.imag_;
        const double imag = real_ * rhs.imag_ + imag_ * rhs.real_;
        real_ = real;
        imag_ = imag;
        return *this;
    }

    Complex& operator/=(const Complex& rhs);

    constexpr Complex& operator*=(double scalar) noexcept {
        real_ *= scalar;
        imag_ *= scalar;
        return *this;
    }

    constexpr Complex operator-() const noexcept { return {-real_, -imag_}; }

    constexpr bool operator==(const Complex&) const = default;

private:
    double real_{0.0};
    double imag_{0.0};
};

constexpr Complex operator+(Complex lhs, const Complex& rhs) noexcept { return lhs += rhs; }
constexpr Complex operator-(Complex lhs, const Complex& rhs) noexcept { return lhs -= rhs; }
constexpr Complex operator*(Complex lhs, const Complex& rhs) noexcept { return lhs *= rhs; }
Complex operator/(Complex lhs, const Complex& rhs);
constexpr Complex operator*(Complex lhs, double scalar) noexcept { return lhs *= scalar; }
constexpr Complex operator*(double scalar, Complex rhs) noexcept { return rhs *= scalar; }
constexpr Complex operator/(Complex lhs, double scalar) noexcept {
    return {lhs.real() / scalar, lhs.imag() / scalar};
}

double absolute(const Complex& value) noexcept;
double argument(const Complex& value) noexcept;
double squared_magnitude(const Complex& value) noexcept;
Complex conjugate(const Complex& value) noexcept;
Complex polar(double magnitude, double radians);
Complex exponential(const Complex& value);
Complex logarithm(const Complex& value);
Complex square_root(const Complex& value);
Complex power(const Complex& base, const Complex& exponent);
Complex power(const Complex& base, int exponent);
Complex sine(const Complex& value);
Complex cosine(const Complex& value);

bool nearly_equal(const Complex& lhs, const Complex& rhs,
                  Tolerance<double> tolerance = default_tolerance<double>()) noexcept;

std::ostream& operator<<(std::ostream& output, const Complex& value);

}  // namespace atlas::math
