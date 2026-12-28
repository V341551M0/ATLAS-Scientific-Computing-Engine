#pragma once

#include <cstddef>
#include <vector>

#include "atlas/linear_algebra/matrix.hpp"

namespace atlas::linear_algebra {

struct SparseEntry {
    std::size_t row{0};
    std::size_t col{0};
    double value{0.0};
};

class CSRMatrix {
public:
    CSRMatrix() = default;

    static CSRMatrix from_triplets(std::size_t rows, std::size_t cols,
                                   const std::vector<SparseEntry>& entries,
                                   double zero_tolerance = 0.0);
    static CSRMatrix identity(std::size_t size);

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t nonzeros() const noexcept { return values_.size(); }
    bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }

    const std::vector<std::size_t>& row_pointer() const noexcept { return row_pointer_; }
    const std::vector<std::size_t>& column_indices() const noexcept { return column_indices_; }
    const std::vector<double>& values() const noexcept { return values_; }

    double at(std::size_t row, std::size_t col) const;
    Vector multiply(const Vector& vector) const;
    Vector operator*(const Vector& vector) const { return multiply(vector); }
    Vector transpose_multiply(const Vector& vector) const;
    Matrix to_dense() const;
    CSRMatrix transpose() const;
    double frobenius_norm() const noexcept;

private:
    CSRMatrix(std::size_t rows, std::size_t cols, std::vector<std::size_t> row_pointer,
              std::vector<std::size_t> column_indices, std::vector<double> values);

    std::size_t rows_{0};
    std::size_t cols_{0};
    std::vector<std::size_t> row_pointer_;
    std::vector<std::size_t> column_indices_;
    std::vector<double> values_;
};

}  // namespace atlas::linear_algebra
