#include "atlas/linear_algebra/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <ostream>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::linear_algebra {

Matrix::Matrix(std::size_t rows, std::size_t cols, double value)
    : rows_(rows), cols_(cols), data_(rows * cols, value) {}

Matrix::Matrix(std::initializer_list<std::initializer_list<double>> rows) {
    if (rows.size() == 0) {
        return;
    }
    rows_ = rows.size();
    cols_ = rows.begin()->size();
    data_.reserve(rows_ * cols_);
    for (const auto& row : rows) {
        if (row.size() != cols_) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "matrix rows must have equal length", "Matrix");
        }
        data_.insert(data_.end(), row.begin(), row.end());
    }
}

Matrix::Matrix(std::size_t rows, std::size_t cols, std::vector<double> values)
    : rows_(rows), cols_(cols), data_(std::move(values)) {
    if (data_.size() != rows_ * cols_) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "matrix data size does not match dimensions", "Matrix");
    }
}

Matrix Matrix::identity(std::size_t size) {
    Matrix result(size, size, 0.0);
    for (std::size_t i = 0; i < size; ++i) {
        result(i, i) = 1.0;
    }
    return result;
}

Matrix Matrix::diagonal(const Vector& diagonal) {
    Matrix result(diagonal.size(), diagonal.size(), 0.0);
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
        result(i, i) = diagonal[i];
    }
    return result;
}

Matrix Matrix::zeros(std::size_t rows, std::size_t cols) { return Matrix(rows, cols, 0.0); }

double& Matrix::at(std::size_t row, std::size_t col) {
    if (row >= rows_ || col >= cols_) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "matrix index out of range", "Matrix::at");
    }
    return (*this)(row, col);
}

double Matrix::at(std::size_t row, std::size_t col) const {
    if (row >= rows_ || col >= cols_) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "matrix index out of range", "Matrix::at");
    }
    return (*this)(row, col);
}

Vector Matrix::row(std::size_t index) const {
    if (index >= rows_) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "matrix row index out of range", "Matrix::row");
    }
    Vector result(cols_);
    for (std::size_t j = 0; j < cols_; ++j) {
        result[j] = (*this)(index, j);
    }
    return result;
}

Vector Matrix::column(std::size_t index) const {
    if (index >= cols_) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "matrix column index out of range", "Matrix::column");
    }
    Vector result(rows_);
    for (std::size_t i = 0; i < rows_; ++i) {
        result[i] = (*this)(i, index);
    }
    return result;
}

Matrix& Matrix::operator+=(const Matrix& rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "matrix dimensions do not match", "Matrix::operator+=");
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] += rhs.data_[i];
    }
    return *this;
}

Matrix& Matrix::operator-=(const Matrix& rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "matrix dimensions do not match", "Matrix::operator-=");
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] -= rhs.data_[i];
    }
    return *this;
}

Matrix& Matrix::operator*=(double scalar) {
    for (double& value : data_) {
        value *= scalar;
    }
    return *this;
}

Matrix& Matrix::operator/=(double scalar) {
    if (scalar == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "matrix division by zero", "Matrix::operator/=");
    }
    for (double& value : data_) {
        value /= scalar;
    }
    return *this;
}

Matrix Matrix::transpose() const {
    Matrix result(cols_, rows_, 0.0);
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = 0; j < cols_; ++j) {
            result(j, i) = (*this)(i, j);
        }
    }
    return result;
}

double Matrix::trace() const {
    if (!is_square()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "trace requires a square matrix", "Matrix::trace");
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < rows_; ++i) {
        sum += (*this)(i, i);
    }
    return sum;
}

double Matrix::frobenius_norm() const noexcept {
    double sum = 0.0;
    for (double value : data_) {
        sum += value * value;
    }
    return std::sqrt(sum);
}

double Matrix::max_abs() const noexcept {
    double maximum = 0.0;
    for (double value : data_) {
        maximum = std::max(maximum, std::abs(value));
    }
    return maximum;
}

bool Matrix::is_symmetric(math::Tolerance<double> tolerance) const {
    if (!is_square()) {
        return false;
    }
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = i + 1; j < cols_; ++j) {
            if (!math::nearly_equal((*this)(i, j), (*this)(j, i), tolerance)) {
                return false;
            }
        }
    }
    return true;
}

bool Matrix::is_diagonal(math::Tolerance<double> tolerance) const {
    if (!is_square()) {
        return false;
    }
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = 0; j < cols_; ++j) {
            if (i != j && std::abs((*this)(i, j)) > tolerance.absolute) {
                return false;
            }
        }
    }
    return true;
}

bool Matrix::is_upper_triangular(math::Tolerance<double> tolerance) const {
    if (!is_square()) {
        return false;
    }
    for (std::size_t i = 1; i < rows_; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (std::abs((*this)(i, j)) > tolerance.absolute) {
                return false;
            }
        }
    }
    return true;
}

bool Matrix::is_lower_triangular(math::Tolerance<double> tolerance) const {
    if (!is_square()) {
        return false;
    }
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = i + 1; j < cols_; ++j) {
            if (std::abs((*this)(i, j)) > tolerance.absolute) {
                return false;
            }
        }
    }
    return true;
}

bool Matrix::is_orthogonal(math::Tolerance<double> tolerance) const {
    if (!is_square()) {
        return false;
    }
    return nearly_equal((*this) * transpose(), identity(rows_), tolerance);
}

Matrix Matrix::submatrix(std::size_t row_start, std::size_t col_start,
                         std::size_t row_count, std::size_t col_count) const {
    if (row_start + row_count > rows_ || col_start + col_count > cols_) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "submatrix range exceeds matrix dimensions",
                               "Matrix::submatrix");
    }
    Matrix result(row_count, col_count, 0.0);
    for (std::size_t i = 0; i < row_count; ++i) {
        for (std::size_t j = 0; j < col_count; ++j) {
            result(i, j) = (*this)(row_start + i, col_start + j);
        }
    }
    return result;
}

Matrix operator+(Matrix lhs, const Matrix& rhs) { return lhs += rhs; }
Matrix operator-(Matrix lhs, const Matrix& rhs) { return lhs -= rhs; }

Matrix operator-(const Matrix& value) {
    Matrix result = value;
    result *= -1.0;
    return result;
}

Matrix operator*(Matrix value, double scalar) { return value *= scalar; }
Matrix operator*(double scalar, Matrix value) { return value *= scalar; }
Matrix operator/(Matrix value, double scalar) { return value /= scalar; }

Matrix operator*(const Matrix& lhs, const Matrix& rhs) {
    if (lhs.cols() != rhs.rows()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "matrix multiplication dimensions are incompatible",
                               "Matrix::operator*");
    }
    Matrix result(lhs.rows(), rhs.cols(), 0.0);
    for (std::size_t i = 0; i < lhs.rows(); ++i) {
        for (std::size_t k = 0; k < lhs.cols(); ++k) {
            const double factor = lhs(i, k);
            if (factor == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < rhs.cols(); ++j) {
                result(i, j) += factor * rhs(k, j);
            }
        }
    }
    return result;
}

Vector operator*(const Matrix& matrix, const Vector& vector) {
    if (matrix.cols() != vector.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "matrix-vector dimensions are incompatible",
                               "operator*(Matrix, Vector)");
    }
    Vector result(matrix.rows(), 0.0);
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < matrix.cols(); ++j) {
            sum += matrix(i, j) * vector[j];
        }
        result[i] = sum;
    }
    return result;
}

bool nearly_equal(const Matrix& lhs, const Matrix& rhs, math::Tolerance<double> tolerance) {
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols()) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.rows(); ++i) {
        for (std::size_t j = 0; j < lhs.cols(); ++j) {
            if (!math::nearly_equal(lhs(i, j), rhs(i, j), tolerance)) {
                return false;
            }
        }
    }
    return true;
}

std::ostream& operator<<(std::ostream& output, const Matrix& matrix) {
    output << '[';
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        if (i != 0) {
            output << "; ";
        }
        for (std::size_t j = 0; j < matrix.cols(); ++j) {
            if (j != 0) {
                output << ", ";
            }
            output << matrix(i, j);
        }
    }
    output << ']';
    return output;
}

}  // namespace atlas::linear_algebra
