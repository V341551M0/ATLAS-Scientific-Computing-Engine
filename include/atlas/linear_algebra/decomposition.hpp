#pragma once

#include <cstddef>
#include <vector>

#include "atlas/linear_algebra/matrix.hpp"
#include "atlas/linear_algebra/vector.hpp"

namespace atlas::linear_algebra {

struct LUDecomposition {
    Matrix lu;
    std::vector<std::size_t> permutation;
    int sign{1};
    bool singular{false};
};

struct QRDecomposition {
    Matrix q;
    Matrix r;
};

struct CholeskyDecomposition {
    Matrix l;
};

struct SingularValueDecomposition {
    Matrix u;
    Vector singular_values;
    Matrix v;
};

struct EigenDecomposition {
    Vector eigenvalues;
    Matrix eigenvectors;
};

struct PowerIterationResult {
    double eigenvalue{0.0};
    Vector eigenvector;
    int iterations{0};
    bool converged{false};
};

LUDecomposition lu_decompose(const Matrix& matrix, double pivot_tolerance = 0.0);
Vector solve_lu(const LUDecomposition& decomposition, const Vector& rhs);
double determinant(const LUDecomposition& decomposition);
double determinant(const Matrix& matrix);

QRDecomposition qr_decompose(const Matrix& matrix);
Vector solve_qr(const QRDecomposition& decomposition, const Vector& rhs);

CholeskyDecomposition cholesky_decompose(
    const Matrix& matrix,
    math::Tolerance<double> symmetry_tolerance = math::default_tolerance<double>());
Vector solve_cholesky(const CholeskyDecomposition& decomposition, const Vector& rhs);

SingularValueDecomposition svd_decompose(const Matrix& matrix, int max_sweeps = 100);
double condition_number(const Matrix& matrix);
std::size_t matrix_rank(const Matrix& matrix, double relative_tolerance = 1e-12);

EigenDecomposition symmetric_eigen(const Matrix& matrix, int max_sweeps = 100,
                                   double tolerance = 1e-12);
PowerIterationResult power_iteration(
    const Matrix& matrix, const Vector& initial,
    math::Tolerance<double> tolerance = {1e-10, 1e-10}, int max_iterations = 1000);

Matrix matrix_inverse(const Matrix& matrix);
Matrix pseudo_inverse(const Matrix& matrix, double relative_tolerance = 1e-12);
double residual_norm(const Matrix& matrix, const Vector& solution, const Vector& rhs,
                     math::Tolerance<double> tolerance = math::default_tolerance<double>());

}  // namespace atlas::linear_algebra
