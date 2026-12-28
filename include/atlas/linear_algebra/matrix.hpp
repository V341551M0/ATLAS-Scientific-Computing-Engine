#pragma once

#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <vector>

#include "atlas/linear_algebra/vector.hpp"

namespace atlas::linear_algebra {

class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols, double value = 0.0);
    Matrix(std::initializer_list<std::initializer_list<double>> rows);
    Matrix(std::size_t rows, std::size_t cols, std::vector<double> values);

    static Matrix identity(std::size_t size);
    static Matrix diagonal(const Vector& diagonal);
    static Matrix zeros(std::size_t rows, std::size_t cols);

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }
    bool is_square() const noexcept { return rows_ == cols_; }

    double* data() noexcept { return data_.data(); }
    const double* data() const noexcept { return data_.data(); }

    double& operator()(std::size_t row, std::size_t col) noexcept {
        return data_[row * cols_ + col];
    }
    double operator()(std::size_t row, std::size_t col) const noexcept {
        return data_[row * cols_ + col];
    }
    double& at(std::size_t row, std::size_t col);
    double at(std::size_t row, std::size_t col) const;

    Vector row(std::size_t index) const;
    Vector column(std::size_t index) const;

    Matrix& operator+=(const Matrix& rhs);
    Matrix& operator-=(const Matrix& rhs);
    Matrix& operator*=(double scalar);
    Matrix& operator/=(double scalar);

    Matrix transpose() const;
    double trace() const;
    double frobenius_norm() const noexcept;
    double max_abs() const noexcept;

    bool is_symmetric(math::Tolerance<double> tolerance = math::default_tolerance<double>()) const;
    bool is_diagonal(math::Tolerance<double> tolerance = math::default_tolerance<double>()) const;
    bool is_upper_triangular(
        math::Tolerance<double> tolerance = math::default_tolerance<double>()) const;
    bool is_lower_triangular(
        math::Tolerance<double> tolerance = math::default_tolerance<double>()) const;
    bool is_orthogonal(math::Tolerance<double> tolerance = math::default_tolerance<double>()) const;

    Matrix submatrix(std::size_t row_start, std::size_t col_start,
                     std::size_t row_count, std::size_t col_count) const;

private:
    std::size_t rows_{0};
    std::size_t cols_{0};
    std::vector<double> data_;
};

Matrix operator+(Matrix lhs, const Matrix& rhs);
Matrix operator-(Matrix lhs, const Matrix& rhs);
Matrix operator-(const Matrix& value);
Matrix operator*(Matrix value, double scalar);
Matrix operator*(double scalar, Matrix value);
Matrix operator/(Matrix value, double scalar);
Matrix operator*(const Matrix& lhs, const Matrix& rhs);
Vector operator*(const Matrix& matrix, const Vector& vector);

bool nearly_equal(const Matrix& lhs, const Matrix& rhs,
                  math::Tolerance<double> tolerance = math::default_tolerance<double>());

std::ostream& operator<<(std::ostream& output, const Matrix& matrix);

}  // namespace atlas::linear_algebra
