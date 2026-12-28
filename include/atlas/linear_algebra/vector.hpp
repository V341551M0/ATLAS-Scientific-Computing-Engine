#pragma once

#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <vector>

#include "atlas/math/numeric.hpp"

namespace atlas::linear_algebra {

class Vector {
public:
    Vector() = default;
    explicit Vector(std::size_t size, double value = 0.0);
    Vector(std::initializer_list<double> values);
    explicit Vector(std::vector<double> values);

    static Vector zeros(std::size_t size);
    static Vector basis(std::size_t size, std::size_t index);

    std::size_t size() const noexcept { return data_.size(); }
    bool empty() const noexcept { return data_.empty(); }

    double* data() noexcept { return data_.data(); }
    const double* data() const noexcept { return data_.data(); }

    double& operator[](std::size_t index) noexcept { return data_[index]; }
    const double& operator[](std::size_t index) const noexcept { return data_[index]; }
    double& at(std::size_t index);
    const double& at(std::size_t index) const;

    auto begin() noexcept { return data_.begin(); }
    auto end() noexcept { return data_.end(); }
    auto begin() const noexcept { return data_.begin(); }
    auto end() const noexcept { return data_.end(); }

    Vector& operator+=(const Vector& rhs);
    Vector& operator-=(const Vector& rhs);
    Vector& operator*=(double scalar);
    Vector& operator/=(double scalar);

    double l1_norm() const noexcept;
    double l2_norm() const noexcept;
    double inf_norm() const noexcept;
    double squared_norm() const noexcept;

    Vector& normalize();
    Vector normalized() const;

    const std::vector<double>& storage() const noexcept { return data_; }

private:
    std::vector<double> data_;
};

Vector operator+(Vector lhs, const Vector& rhs);
Vector operator-(Vector lhs, const Vector& rhs);
Vector operator-(const Vector& value);
Vector operator*(Vector value, double scalar);
Vector operator*(double scalar, Vector value);
Vector operator/(Vector value, double scalar);

double dot(const Vector& lhs, const Vector& rhs);
Vector cross(const Vector& lhs, const Vector& rhs);
double distance(const Vector& lhs, const Vector& rhs);
double angle(const Vector& lhs, const Vector& rhs);
Vector projection(const Vector& vector, const Vector& onto);
bool is_zero(const Vector& value, math::Tolerance<double> tolerance = math::default_tolerance<double>());
bool orthogonal(const Vector& lhs, const Vector& rhs,
                math::Tolerance<double> tolerance = math::default_tolerance<double>());
bool nearly_equal(const Vector& lhs, const Vector& rhs,
                  math::Tolerance<double> tolerance = math::default_tolerance<double>());
bool linearly_independent(const std::vector<Vector>& vectors,
                          math::Tolerance<double> tolerance = math::default_tolerance<double>());

std::ostream& operator<<(std::ostream& output, const Vector& vector);

}  // namespace atlas::linear_algebra
