#include "atlas/linear_algebra/sparse.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "atlas/core/error.hpp"

namespace atlas::linear_algebra {

CSRMatrix::CSRMatrix(std::size_t rows, std::size_t cols, std::vector<std::size_t> row_pointer,
                     std::vector<std::size_t> column_indices, std::vector<double> values)
    : rows_(rows),
      cols_(cols),
      row_pointer_(std::move(row_pointer)),
      column_indices_(std::move(column_indices)),
      values_(std::move(values)) {}

CSRMatrix CSRMatrix::from_triplets(std::size_t rows, std::size_t cols,
                                   const std::vector<SparseEntry>& entries,
                                   double zero_tolerance) {
    if (zero_tolerance < 0.0 || !std::isfinite(zero_tolerance)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "zero tolerance must be finite and non-negative",
                               "CSRMatrix::from_triplets");
    }
    for (const auto& entry : entries) {
        if (entry.row >= rows || entry.col >= cols) {
            throw core::AtlasError(core::ErrorCode::out_of_range,
                                   "sparse entry index out of range",
                                   "CSRMatrix::from_triplets");
        }
        if (!std::isfinite(entry.value)) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "sparse entry value must be finite",
                                   "CSRMatrix::from_triplets");
        }
    }
    std::vector<SparseEntry> sorted = entries;
    std::sort(sorted.begin(), sorted.end(), [](const SparseEntry& lhs, const SparseEntry& rhs) {
        if (lhs.row != rhs.row) {
            return lhs.row < rhs.row;
        }
        return lhs.col < rhs.col;
    });

    std::vector<SparseEntry> merged;
    merged.reserve(sorted.size());
    for (const auto& entry : sorted) {
        if (!merged.empty() && merged.back().row == entry.row &&
            merged.back().col == entry.col) {
            merged.back().value += entry.value;
        } else {
            merged.push_back(entry);
        }
    }
    merged.erase(std::remove_if(merged.begin(), merged.end(),
                                [zero_tolerance](const SparseEntry& entry) {
                                    return std::abs(entry.value) <= zero_tolerance;
                                }),
                 merged.end());

    std::vector<std::size_t> row_pointer(rows + 1, 0);
    for (const auto& entry : merged) {
        ++row_pointer[entry.row + 1];
    }
    std::partial_sum(row_pointer.begin(), row_pointer.end(), row_pointer.begin());

    std::vector<std::size_t> columns;
    std::vector<double> values;
    columns.reserve(merged.size());
    values.reserve(merged.size());
    for (const auto& entry : merged) {
        columns.push_back(entry.col);
        values.push_back(entry.value);
    }
    return CSRMatrix(rows, cols, std::move(row_pointer), std::move(columns), std::move(values));
}

CSRMatrix CSRMatrix::identity(std::size_t size) {
    std::vector<SparseEntry> entries;
    entries.reserve(size);
    for (std::size_t i = 0; i < size; ++i) {
        entries.push_back({i, i, 1.0});
    }
    return from_triplets(size, size, entries);
}

double CSRMatrix::at(std::size_t row, std::size_t col) const {
    if (row >= rows_ || col >= cols_) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "sparse matrix index out of range", "CSRMatrix::at");
    }
    const auto begin = column_indices_.begin() + static_cast<std::ptrdiff_t>(row_pointer_[row]);
    const auto end = column_indices_.begin() + static_cast<std::ptrdiff_t>(row_pointer_[row + 1]);
    const auto position = std::lower_bound(begin, end, col);
    if (position == end || *position != col) {
        return 0.0;
    }
    const auto index = static_cast<std::size_t>(position - column_indices_.begin());
    return values_[index];
}

Vector CSRMatrix::multiply(const Vector& vector) const {
    if (vector.size() != cols_) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "sparse matrix-vector dimensions are incompatible",
                               "CSRMatrix::multiply");
    }
    Vector result(rows_, 0.0);
    for (std::size_t row = 0; row < rows_; ++row) {
        double sum = 0.0;
        for (std::size_t index = row_pointer_[row]; index < row_pointer_[row + 1]; ++index) {
            sum += values_[index] * vector[column_indices_[index]];
        }
        result[row] = sum;
    }
    return result;
}

Vector CSRMatrix::transpose_multiply(const Vector& vector) const {
    if (vector.size() != rows_) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "sparse transpose multiply dimensions are incompatible",
                               "CSRMatrix::transpose_multiply");
    }
    Vector result(cols_, 0.0);
    for (std::size_t row = 0; row < rows_; ++row) {
        const double factor = vector[row];
        if (factor == 0.0) {
            continue;
        }
        for (std::size_t index = row_pointer_[row]; index < row_pointer_[row + 1]; ++index) {
            result[column_indices_[index]] += values_[index] * factor;
        }
    }
    return result;
}

Matrix CSRMatrix::to_dense() const {
    Matrix result(rows_, cols_, 0.0);
    for (std::size_t row = 0; row < rows_; ++row) {
        for (std::size_t index = row_pointer_[row]; index < row_pointer_[row + 1]; ++index) {
            result(row, column_indices_[index]) = values_[index];
        }
    }
    return result;
}

CSRMatrix CSRMatrix::transpose() const {
    std::vector<SparseEntry> entries;
    entries.reserve(nonzeros());
    for (std::size_t row = 0; row < rows_; ++row) {
        for (std::size_t index = row_pointer_[row]; index < row_pointer_[row + 1]; ++index) {
            entries.push_back({column_indices_[index], row, values_[index]});
        }
    }
    return from_triplets(cols_, rows_, entries);
}

double CSRMatrix::frobenius_norm() const noexcept {
    double sum = 0.0;
    for (double value : values_) {
        sum += value * value;
    }
    return std::sqrt(sum);
}

}  // namespace atlas::linear_algebra
