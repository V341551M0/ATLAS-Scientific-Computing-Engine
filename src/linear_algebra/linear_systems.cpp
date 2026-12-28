#include "atlas/linear_algebra/linear_systems.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "atlas/core/error.hpp"

namespace atlas::linear_algebra {

namespace {

void require_square_system(const Matrix& matrix, const Vector& rhs, const char* context) {
    if (!matrix.is_square()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "system matrix must be square", context);
    }
    if (rhs.size() != matrix.rows()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "right-hand side dimension does not match matrix", context);
    }
}

void validate_iterative_options(const IterativeOptions& options, const char* context) {
    if (options.max_iterations <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "max_iterations must be positive", context);
    }
    if (!std::isfinite(options.tolerance) || options.tolerance <= 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "tolerance must be finite and positive", context);
    }
}

double relative_residual(const Matrix& matrix, const Vector& solution, const Vector& rhs) {
    const double denominator = std::max(1.0, rhs.l2_norm());
    return (matrix * solution - rhs).l2_norm() / denominator;
}

IterativeResult finish_iteration(const Matrix& matrix, const Vector& solution, const Vector& rhs,
                                 int iterations, double tolerance, bool converged) {
    IterativeResult result;
    result.solution = solution;
    result.iterations = iterations;
    result.residual = relative_residual(matrix, solution, rhs);
    result.converged = converged || result.residual <= tolerance;
    return result;
}

IterativeResult stationary_solve(const Matrix& matrix, const Vector& rhs,
                                 IterativeOptions options, double omega, bool gauss_seidel) {
    require_square_system(matrix, rhs, gauss_seidel ? "gauss_seidel_solve" : "jacobi_solve");
    validate_iterative_options(options, gauss_seidel ? "gauss_seidel_solve" : "jacobi_solve");
    const std::size_t n = matrix.rows();
    for (std::size_t i = 0; i < n; ++i) {
        if (matrix(i, i) == 0.0) {
            throw core::AtlasError(core::ErrorCode::singular_matrix,
                                   "zero diagonal entry", "stationary_solve");
        }
    }
    if (!gauss_seidel && omega != 1.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "Jacobi iteration does not use relaxation", "jacobi_solve");
    }

    Vector solution(n, 0.0);
    if (rhs.l2_norm() == 0.0) {
        return finish_iteration(matrix, solution, rhs, 0, options.tolerance, true);
    }
    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        Vector next = solution;
        for (std::size_t i = 0; i < n; ++i) {
            double sum = rhs[i];
            for (std::size_t j = 0; j < n; ++j) {
                if (j == i) {
                    continue;
                }
                const double value = gauss_seidel ? next[j] : solution[j];
                sum -= matrix(i, j) * value;
            }
            const double candidate = sum / matrix(i, i);
            next[i] = gauss_seidel ? (1.0 - omega) * solution[i] + omega * candidate : candidate;
        }
        solution = std::move(next);
        if (relative_residual(matrix, solution, rhs) <= options.tolerance) {
            return finish_iteration(matrix, solution, rhs, iteration, options.tolerance, true);
        }
    }
    return finish_iteration(matrix, solution, rhs, options.max_iterations, options.tolerance,
                            false);
}

}  // namespace

Vector gaussian_elimination(const Matrix& matrix, const Vector& rhs) {
    require_square_system(matrix, rhs, "gaussian_elimination");
    const std::size_t n = matrix.rows();
    Matrix a = matrix;
    Vector b = rhs;
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < n; ++row) {
            if (std::abs(a(row, column)) > std::abs(a(pivot, column))) {
                pivot = row;
            }
        }
        if (a(pivot, column) == 0.0) {
            throw core::AtlasError(core::ErrorCode::singular_matrix,
                                   "matrix is singular", "gaussian_elimination");
        }
        if (pivot != column) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(a(column, j), a(pivot, j));
            }
            std::swap(b[column], b[pivot]);
        }
        for (std::size_t row = column + 1; row < n; ++row) {
            const double factor = a(row, column) / a(column, column);
            a(row, column) = 0.0;
            for (std::size_t j = column + 1; j < n; ++j) {
                a(row, j) -= factor * a(column, j);
            }
            b[row] -= factor * b[column];
        }
    }
    Vector solution(n, 0.0);
    for (std::size_t offset = 0; offset < n; ++offset) {
        const std::size_t i = n - 1 - offset;
        double sum = b[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            sum -= a(i, j) * solution[j];
        }
        solution[i] = sum / a(i, i);
    }
    return solution;
}

Vector gauss_jordan(const Matrix& matrix, const Vector& rhs) {
    require_square_system(matrix, rhs, "gauss_jordan");
    const std::size_t n = matrix.rows();
    Matrix a = matrix;
    Vector b = rhs;
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < n; ++row) {
            if (std::abs(a(row, column)) > std::abs(a(pivot, column))) {
                pivot = row;
            }
        }
        if (a(pivot, column) == 0.0) {
            throw core::AtlasError(core::ErrorCode::singular_matrix,
                                   "matrix is singular", "gauss_jordan");
        }
        if (pivot != column) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(a(column, j), a(pivot, j));
            }
            std::swap(b[column], b[pivot]);
        }
        const double diagonal = a(column, column);
        for (std::size_t j = 0; j < n; ++j) {
            a(column, j) /= diagonal;
        }
        b[column] /= diagonal;
        for (std::size_t row = 0; row < n; ++row) {
            if (row == column) {
                continue;
            }
            const double factor = a(row, column);
            if (factor == 0.0) {
                continue;
            }
            for (std::size_t j = 0; j < n; ++j) {
                a(row, j) -= factor * a(column, j);
            }
            b[row] -= factor * b[column];
        }
    }
    return b;
}

IterativeResult jacobi_solve(const Matrix& matrix, const Vector& rhs, IterativeOptions options) {
    return stationary_solve(matrix, rhs, options, 1.0, false);
}

IterativeResult gauss_seidel_solve(const Matrix& matrix, const Vector& rhs,
                                   IterativeOptions options) {
    return stationary_solve(matrix, rhs, options, 1.0, true);
}

IterativeResult sor_solve(const Matrix& matrix, const Vector& rhs, IterativeOptions options) {
    if (!(options.relaxation > 0.0 && options.relaxation < 2.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "SOR relaxation must lie in (0, 2)", "sor_solve");
    }
    return stationary_solve(matrix, rhs, options, options.relaxation, true);
}

IterativeResult conjugate_gradient(const Matrix& matrix, const Vector& rhs,
                                   IterativeOptions options) {
    require_square_system(matrix, rhs, "conjugate_gradient");
    validate_iterative_options(options, "conjugate_gradient");
    if (!matrix.is_symmetric(math::Tolerance<double>{1e-12, 1e-12})) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "conjugate gradient requires a symmetric matrix",
                               "conjugate_gradient");
    }
    const std::size_t n = matrix.rows();
    Vector solution(n, 0.0);
    const double norm_b = rhs.l2_norm();
    if (norm_b == 0.0) {
        return finish_iteration(matrix, solution, rhs, 0, options.tolerance, true);
    }
    Vector residual = rhs;
    Vector direction = residual;
    double residual_squared = dot(residual, residual);

    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        const Vector product = matrix * direction;
        const double curvature = dot(direction, product);
        if (curvature <= 0.0) {
            throw core::AtlasError(core::ErrorCode::domain_error,
                                   "matrix is not symmetric positive definite",
                                   "conjugate_gradient");
        }
        const double alpha = residual_squared / curvature;
        solution += direction * alpha;
        residual -= product * alpha;
        const double next_squared = dot(residual, residual);
        if (std::sqrt(next_squared) / std::max(1.0, norm_b) <= options.tolerance) {
            return finish_iteration(matrix, solution, rhs, iteration, options.tolerance, true);
        }
        const double beta = next_squared / residual_squared;
        direction = residual + direction * beta;
        residual_squared = next_squared;
    }
    return finish_iteration(matrix, solution, rhs, options.max_iterations, options.tolerance,
                            false);
}

IterativeResult gmres_solve(const Matrix& matrix, const Vector& rhs, IterativeOptions options,
                            int restart) {
    require_square_system(matrix, rhs, "gmres_solve");
    validate_iterative_options(options, "gmres_solve");
    if (restart <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "GMRES restart must be positive", "gmres_solve");
    }
    const std::size_t n = matrix.rows();
    Vector solution(n, 0.0);
    const double norm_b = rhs.l2_norm();
    if (norm_b == 0.0) {
        return finish_iteration(matrix, solution, rhs, 0, options.tolerance, true);
    }
    const double target = options.tolerance * std::max(1.0, norm_b);
    int total_iterations = 0;

    while (total_iterations < options.max_iterations) {
        const Vector initial_residual = rhs - matrix * solution;
        const double beta = initial_residual.l2_norm();
        if (beta <= target) {
            return finish_iteration(matrix, solution, rhs, total_iterations, options.tolerance,
                                    true);
        }
        const int cycle_length =
            std::min(restart, options.max_iterations - total_iterations);
        const int m = std::min(cycle_length, static_cast<int>(n));
        std::vector<Vector> basis(static_cast<std::size_t>(m) + 1, Vector(n, 0.0));
        basis[0] = initial_residual / beta;
        Matrix h(static_cast<std::size_t>(m) + 1, static_cast<std::size_t>(m), 0.0);
        std::vector<double> cs(static_cast<std::size_t>(m), 0.0);
        std::vector<double> sn(static_cast<std::size_t>(m), 0.0);
        Vector g(static_cast<std::size_t>(m) + 1, 0.0);
        g[0] = beta;
        int used = 0;

        for (int j = 0; j < m; ++j) {
            const std::size_t jj = static_cast<std::size_t>(j);
            Vector w = matrix * basis[jj];
            for (int i = 0; i <= j; ++i) {
                const double coefficient = dot(w, basis[static_cast<std::size_t>(i)]);
                h(static_cast<std::size_t>(i), jj) = coefficient;
                w -= basis[static_cast<std::size_t>(i)] * coefficient;
            }
            const double next_norm = w.l2_norm();
            h(jj + 1, jj) = next_norm;
            if (next_norm > 0.0) {
                basis[jj + 1] = w / next_norm;
            }

            for (int i = 0; i < j; ++i) {
                const std::size_t ii = static_cast<std::size_t>(i);
                const double upper = h(ii, jj);
                const double lower = h(ii + 1, jj);
                h(ii, jj) = cs[ii] * upper + sn[ii] * lower;
                h(ii + 1, jj) = -sn[ii] * upper + cs[ii] * lower;
            }
            const double a = h(jj, jj);
            const double b = h(jj + 1, jj);
            const double r = std::hypot(a, b);
            if (r == 0.0) {
                cs[jj] = 1.0;
                sn[jj] = 0.0;
            } else {
                cs[jj] = a / r;
                sn[jj] = b / r;
            }
            h(jj, jj) = cs[jj] * a + sn[jj] * b;
            h(jj + 1, jj) = 0.0;
            const double g_j = g[jj];
            const double g_next = g[jj + 1];
            g[jj] = cs[jj] * g_j + sn[jj] * g_next;
            g[jj + 1] = -sn[jj] * g_j + cs[jj] * g_next;

            ++total_iterations;
            used = j + 1;
            if (std::abs(g[jj + 1]) <= target || next_norm == 0.0) {
                break;
            }
            if (total_iterations >= options.max_iterations) {
                break;
            }
        }

        if (used > 0) {
            Vector y(static_cast<std::size_t>(used), 0.0);
            for (int i = used - 1; i >= 0; --i) {
                const std::size_t ii = static_cast<std::size_t>(i);
                double sum = g[ii];
                for (int j = i + 1; j < used; ++j) {
                    sum -= h(ii, static_cast<std::size_t>(j)) *
                           y[static_cast<std::size_t>(j)];
                }
                if (h(ii, ii) == 0.0) {
                    throw core::AtlasError(core::ErrorCode::numerical_error,
                                           "singular Hessenberg matrix in GMRES",
                                           "gmres_solve");
                }
                y[ii] = sum / h(ii, ii);
            }
            for (int j = 0; j < used; ++j) {
                solution += basis[static_cast<std::size_t>(j)] *
                            y[static_cast<std::size_t>(j)];
            }
        }
        if (relative_residual(matrix, solution, rhs) <= options.tolerance) {
            return finish_iteration(matrix, solution, rhs, total_iterations, options.tolerance,
                                    true);
        }
    }
    return finish_iteration(matrix, solution, rhs, total_iterations, options.tolerance, false);
}

double matrix_one_norm(const Matrix& matrix) noexcept {
    double maximum = 0.0;
    for (std::size_t j = 0; j < matrix.cols(); ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < matrix.rows(); ++i) {
            sum += std::abs(matrix(i, j));
        }
        maximum = std::max(maximum, sum);
    }
    return maximum;
}

double matrix_infinity_norm(const Matrix& matrix) noexcept {
    double maximum = 0.0;
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < matrix.cols(); ++j) {
            sum += std::abs(matrix(i, j));
        }
        maximum = std::max(maximum, sum);
    }
    return maximum;
}

double condition_number_one(const Matrix& matrix) {
    if (!matrix.is_square()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "condition number requires a square matrix",
                               "condition_number_one");
    }
    const Matrix inverse = matrix_inverse(matrix);
    return matrix_one_norm(matrix) * matrix_one_norm(inverse);
}

double condition_number_infinity(const Matrix& matrix) {
    if (!matrix.is_square()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "condition number requires a square matrix",
                               "condition_number_infinity");
    }
    const Matrix inverse = matrix_inverse(matrix);
    return matrix_infinity_norm(matrix) * matrix_infinity_norm(inverse);
}

}  // namespace atlas::linear_algebra
