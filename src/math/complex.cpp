#include "atlas/math/complex.hpp"

#include <cmath>
#include <limits>
#include <ostream>

#include "atlas/core/error.hpp"
#include "atlas/math/elementary.hpp"

namespace atlas::math {

Complex& Complex::operator/=(const Complex& rhs) {
    const double denominator = squared_magnitude(rhs);
    if (denominator == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "complex division by zero", "Complex::operator/=");
    }
    const double real = (real_ * rhs.real_ + imag_ * rhs.imag_) / denominator;
    const double imag = (imag_ * rhs.real_ - real_ * rhs.imag_) / denominator;
    real_ = real;
    imag_ = imag;
    return *this;
}

Complex operator/(Complex lhs, const Complex& rhs) { return lhs /= rhs; }

double absolute(const Complex& value) noexcept { return std::hypot(value.real(), value.imag()); }

double argument(const Complex& value) noexcept {
    return std::atan2(value.imag(), value.real());
}

double squared_magnitude(const Complex& value) noexcept {
    return value.real() * value.real() + value.imag() * value.imag();
}

Complex conjugate(const Complex& value) noexcept { return {value.real(), -value.imag()}; }

Complex polar(double magnitude, double radians) {
    if (magnitude < 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "polar magnitude must be non-negative", "polar");
    }
    return {magnitude * std::cos(radians), magnitude * std::sin(radians)};
}

Complex exponential(const Complex& value) {
    const double magnitude = exponential(value.real());
    return {magnitude * std::cos(value.imag()), magnitude * std::sin(value.imag())};
}

Complex logarithm(const Complex& value) {
    const double magnitude = absolute(value);
    if (magnitude == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "complex logarithm of zero is undefined", "logarithm");
    }
    return {std::log(magnitude), argument(value)};
}

Complex square_root(const Complex& value) {
    const double magnitude = absolute(value);
    if (magnitude == 0.0) {
        return {0.0, 0.0};
    }
    const double real = std::sqrt((magnitude + value.real()) / 2.0);
    const double imag_magnitude = std::sqrt((magnitude - value.real()) / 2.0);
    const double imag = value.imag() < 0.0 ? -imag_magnitude : imag_magnitude;
    return {real, imag};
}

Complex power(const Complex& base, const Complex& exponent) {
    if (base == Complex{}) {
        if (exponent.real() > 0.0 && exponent.imag() == 0.0) {
            return {0.0, 0.0};
        }
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "invalid complex power of zero", "power");
    }
    return exponential(exponent * logarithm(base));
}

Complex power(const Complex& base, int exponent) {
    if (exponent == 0) {
        return {1.0, 0.0};
    }
    if (base == Complex{}) {
        if (exponent > 0) {
            return {0.0, 0.0};
        }
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "zero raised to a negative power", "power");
    }
    unsigned int magnitude = exponent < 0 ? static_cast<unsigned int>(-exponent)
                                          : static_cast<unsigned int>(exponent);
    Complex result{1.0, 0.0};
    Complex factor = base;
    while (magnitude > 0) {
        if ((magnitude & 1U) != 0U) {
            result *= factor;
        }
        magnitude >>= 1U;
        if (magnitude > 0) {
            factor *= factor;
        }
    }
    if (exponent < 0) {
        result = Complex{1.0, 0.0} / result;
    }
    return result;
}

Complex sine(const Complex& value) {
    return {std::sin(value.real()) * std::cosh(value.imag()),
            std::cos(value.real()) * std::sinh(value.imag())};
}

Complex cosine(const Complex& value) {
    return {std::cos(value.real()) * std::cosh(value.imag()),
            -std::sin(value.real()) * std::sinh(value.imag())};
}

bool nearly_equal(const Complex& lhs, const Complex& rhs, Tolerance<double> tolerance) noexcept {
    return nearly_equal(lhs.real(), rhs.real(), tolerance) &&
           nearly_equal(lhs.imag(), rhs.imag(), tolerance);
}

std::ostream& operator<<(std::ostream& output, const Complex& value) {
    output << value.real();
    if (value.imag() >= 0.0) {
        output << '+';
    }
    output << value.imag() << 'i';
    return output;
}

}  // namespace atlas::math
