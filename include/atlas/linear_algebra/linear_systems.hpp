#pragma once

#include "atlas/linear_algebra/decomposition.hpp"

namespace atlas::linear_algebra {

struct IterativeOptions {
    int max_iterations{1000};
    double tolerance{1e-10};
    double relaxation{1.0};
};

struct IterativeResult {
    Vector solution;
    int iterations{0};
    double residual{0.0};
    bool converged{false};
};

Vector gaussian_elimination(const Matrix& matrix, const Vector& rhs);
Vector gauss_jordan(const Matrix& matrix, const Vector& rhs);

IterativeResult jacobi_solve(const Matrix& matrix, const Vector& rhs,
                             IterativeOptions options = {});
IterativeResult gauss_seidel_solve(const Matrix& matrix, const Vector& rhs,
                                   IterativeOptions options = {});
IterativeResult sor_solve(const Matrix& matrix, const Vector& rhs,
                          IterativeOptions options = {});
IterativeResult conjugate_gradient(const Matrix& matrix, const Vector& rhs,
                                   IterativeOptions options = {});
IterativeResult gmres_solve(const Matrix& matrix, const Vector& rhs,
                            IterativeOptions options = {}, int restart = 30);

double matrix_one_norm(const Matrix& matrix) noexcept;
double matrix_infinity_norm(const Matrix& matrix) noexcept;
double condition_number_one(const Matrix& matrix);
double condition_number_infinity(const Matrix& matrix);

}  // namespace atlas::linear_algebra
