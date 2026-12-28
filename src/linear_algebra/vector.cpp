#include "atlas/linear_algebra/vector.hpp"

#include <algorithm>
#include <cmath>
#include <ostream>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::linear_algebra {

namespace {

void require_same_size(const Vector& lhs, const Vector& rhs, const char* context) {
    if (lhs.size() != rhs.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "vector dimensions do not match", context);
    }
}

}  // namespace

Vector::Vector(std::size_t size, double value) : data_(size, value) {}

Vector::Vector(std::initializer_list<double> values) : data_(values) {}

Vector::Vector(std::vector<double> values) : data_(std::move(values)) {}

Vector Vector::zeros(std::size_t size) { return Vector(size, 0.0); }

Vector Vector::basis(std::size_t size, std::size_t index) {
    if (index >= size) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "basis index out of range", "Vector::basis");
    }
    Vector result(size, 0.0);
    result[index] = 1.0;
    return result;
}

double& Vector::at(std::size_t index) {
    if (index >= size()) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "vector index out of range", "Vector::at");
    }
    return data_[index];
}

const double& Vector::at(std::size_t index) const {
    if (index >= size()) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "vector index out of range", "Vector::at");
    }
    return data_[index];
}

Vector& Vector::operator+=(const Vector& rhs) {
    require_same_size(*this, rhs, "Vector::operator+=");
    for (std::size_t i = 0; i < size(); ++i) {
        data_[i] += rhs.data_[i];
    }
    return *this;
}

Vector& Vector::operator-=(const Vector& rhs) {
    require_same_size(*this, rhs, "Vector::operator-=");
    for (std::size_t i = 0; i < size(); ++i) {
        data_[i] -= rhs.data_[i];
    }
    return *this;
}

Vector& Vector::operator*=(double scalar) {
    for (double& value : data_) {
        value *= scalar;
    }
    return *this;
}

Vector& Vector::operator/=(double scalar) {
    if (scalar == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "vector division by zero", "Vector::operator/=");
    }
    for (double& value : data_) {
        value /= scalar;
    }
    return *this;
}

double Vector::l1_norm() const noexcept {
    double sum = 0.0;
    for (double value : data_) {
        sum += std::abs(value);
    }
    return sum;
}

double Vector::l2_norm() const noexcept { return std::sqrt(squared_norm()); }

double Vector::inf_norm() const noexcept {
    double maximum = 0.0;
    for (double value : data_) {
        maximum = std::max(maximum, std::abs(value));
    }
    return maximum;
}

double Vector::squared_norm() const noexcept { return dot(*this, *this); }

Vector& Vector::normalize() {
    const double norm = l2_norm();
    if (norm == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "cannot normalize the zero vector", "Vector::normalize");
    }
    for (double& value : data_) {
        value /= norm;
    }
    return *this;
}

Vector Vector::normalized() const {
    Vector result = *this;
    result.normalize();
    return result;
}

Vector operator+(Vector lhs, const Vector& rhs) { return lhs += rhs; }
Vector operator-(Vector lhs, const Vector& rhs) { return lhs -= rhs; }

Vector operator-(const Vector& value) {
    Vector result = value;
    result *= -1.0;
    return result;
}

Vector operator*(Vector value, double scalar) { return value *= scalar; }
Vector operator*(double scalar, Vector value) { return value *= scalar; }
Vector operator/(Vector value, double scalar) { return value /= scalar; }

double dot(const Vector& lhs, const Vector& rhs) {
    require_same_size(lhs, rhs, "dot");
    double sum = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        sum += lhs[i] * rhs[i];
    }
    return sum;
}

Vector cross(const Vector& lhs, const Vector& rhs) {
    if (lhs.size() != 3 || rhs.size() != 3) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "cross product requires two 3D vectors", "cross");
    }
    return {lhs[1] * rhs[2] - lhs[2] * rhs[1],
            lhs[2] * rhs[0] - lhs[0] * rhs[2],
            lhs[0] * rhs[1] - lhs[1] * rhs[0]};
}

double distance(const Vector& lhs, const Vector& rhs) { return (lhs - rhs).l2_norm(); }

double angle(const Vector& lhs, const Vector& rhs) {
    require_same_size(lhs, rhs, "angle");
    const double denominator = lhs.l2_norm() * rhs.l2_norm();
    if (denominator == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "angle is undefined for zero vectors", "angle");
    }
    const double cosine = std::clamp(dot(lhs, rhs) / denominator, -1.0, 1.0);
    return std::acos(cosine);
}

Vector projection(const Vector& vector, const Vector& onto) {
    const double denominator = dot(onto, onto);
    if (denominator == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "cannot project onto the zero vector", "projection");
    }
    return onto * (dot(vector, onto) / denominator);
}

bool is_zero(const Vector& value, math::Tolerance<double> tolerance) {
    return value.inf_norm() <= tolerance.absolute;
}

bool orthogonal(const Vector& lhs, const Vector& rhs, math::Tolerance<double> tolerance) {
    const double scale = lhs.l2_norm() * rhs.l2_norm();
    if (scale == 0.0) {
        return true;
    }
    return std::abs(dot(lhs, rhs)) <= std::max(tolerance.absolute, tolerance.relative * scale);
}

bool nearly_equal(const Vector& lhs, const Vector& rhs, math::Tolerance<double> tolerance) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (!math::nearly_equal(lhs[i], rhs[i], tolerance)) {
            return false;
        }
    }
    return true;
}

bool linearly_independent(const std::vector<Vector>& vectors,
                          math::Tolerance<double> tolerance) {
    if (vectors.empty()) {
        return true;
    }
    const std::size_t dimension = vectors.front().size();
    std::vector<Vector> basis;
    for (const Vector& original : vectors) {
        if (original.size() != dimension) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "all vectors must have the same dimension",
                                   "linearly_independent");
        }
        Vector residual = original;
        for (const Vector& direction : basis) {
            residual -= direction * dot(residual, direction);
        }
        const double residual_norm = residual.l2_norm();
        const double original_norm = original.l2_norm();
        if (residual_norm <= std::max(tolerance.absolute,
                                      tolerance.relative * original_norm)) {
            return false;
        }
        basis.push_back(residual / residual_norm);
    }
    return true;
}

std::ostream& operator<<(std::ostream& output, const Vector& vector) {
    output << '[';
    for (std::size_t i = 0; i < vector.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << vector[i];
    }
    output << ']';
    return output;
}

}  // namespace atlas::linear_algebra
