#include "atlas/linear_algebra/decomposition.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "atlas/core/error.hpp"

namespace atlas::linear_algebra {

namespace {

void require_square(const Matrix& matrix, const char* context) {
    if (!matrix.is_square()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "matrix must be square", context);
    }
}

Vector forward_substitute(const Matrix& lower, const Vector& rhs) {
    const std::size_t n = lower.rows();
    Vector result(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double sum = rhs[i];
        for (std::size_t j = 0; j < i; ++j) {
            sum -= lower(i, j) * result[j];
        }
        const double diagonal = lower(i, i);
        if (diagonal == 0.0) {
            throw core::AtlasError(core::ErrorCode::singular_matrix,
                                   "zero diagonal in forward substitution",
                                   "forward_substitute");
        }
        result[i] = sum / diagonal;
    }
    return result;
}

Vector back_substitute(const Matrix& upper, const Vector& rhs) {
    const std::size_t n = upper.rows();
    Vector result(n, 0.0);
    for (std::size_t offset = 0; offset < n; ++offset) {
        const std::size_t i = n - 1 - offset;
        double sum = rhs[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            sum -= upper(i, j) * result[j];
        }
        const double diagonal = upper(i, i);
        if (diagonal == 0.0) {
            throw core::AtlasError(core::ErrorCode::singular_matrix,
                                   "zero diagonal in back substitution",
                                   "back_substitute");
        }
        result[i] = sum / diagonal;
    }
    return result;
}

void apply_rotation(Matrix& matrix, Matrix& vectors, std::size_t p, std::size_t q,
                    double c, double s) {
    const std::size_t m = matrix.rows();
    const std::size_t n = matrix.cols();
    for (std::size_t i = 0; i < m; ++i) {
        const double a = matrix(i, p);
        const double b = matrix(i, q);
        matrix(i, p) = c * a - s * b;
        matrix(i, q) = s * a + c * b;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double a = vectors(i, p);
        const double b = vectors(i, q);
        vectors(i, p) = c * a - s * b;
        vectors(i, q) = s * a + c * b;
    }
}

double column_dot(const Matrix& matrix, std::size_t p, std::size_t q) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        sum += matrix(i, p) * matrix(i, q);
    }
    return sum;
}

struct OneSidedSvd {
    Matrix u;
    Vector s;
    Matrix v;
};

OneSidedSvd one_sided_svd_tall(const Matrix& matrix, int max_sweeps) {
    const std::size_t m = matrix.rows();
    const std::size_t n = matrix.cols();
    Matrix b = matrix;
    Matrix v = Matrix::identity(n);
    constexpr double rotation_tolerance = 1e-15;

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        bool rotated = false;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double alpha = column_dot(b, p, p);
                const double beta = column_dot(b, q, q);
                const double gamma = column_dot(b, p, q);
                if (alpha == 0.0 || beta == 0.0) {
                    continue;
                }
                if (std::abs(gamma) <= rotation_tolerance * std::sqrt(alpha * beta)) {
                    continue;
                }
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double sign = zeta >= 0.0 ? 1.0 : -1.0;
                const double t = sign / (std::abs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                apply_rotation(b, v, p, q, c, s);
                rotated = true;
            }
        }
        if (!rotated) {
            break;
        }
    }

    std::vector<double> singular(n, 0.0);
    double maximum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        singular[j] = std::sqrt(std::max(0.0, column_dot(b, j, j)));
        maximum = std::max(maximum, singular[j]);
    }
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
        return singular[lhs] > singular[rhs];
    });

    const double threshold =
        maximum == 0.0 ? 0.0
                       : static_cast<double>(std::max(m, n)) *
                             std::numeric_limits<double>::epsilon() * maximum;

    Matrix u(m, n, 0.0);
    Vector sorted_singular(n, 0.0);
    Matrix sorted_v(n, n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t source = order[k];
        const double value = singular[source];
        sorted_singular[k] = value <= threshold ? 0.0 : value;
        for (std::size_t i = 0; i < n; ++i) {
            sorted_v(i, k) = v(i, source);
        }
        if (value > threshold) {
            for (std::size_t i = 0; i < m; ++i) {
                u(i, k) = b(i, source) / value;
            }
        } else {
            Vector best(m, 0.0);
            double best_norm = -1.0;
            for (std::size_t candidate = 0; candidate < m; ++candidate) {
                Vector trial(m, 0.0);
                trial[candidate] = 1.0;
                for (int pass = 0; pass < 2; ++pass) {
                    for (std::size_t previous = 0; previous < k; ++previous) {
                        double coefficient = 0.0;
                        for (std::size_t i = 0; i < m; ++i) {
                            coefficient += trial[i] * u(i, previous);
                        }
                        for (std::size_t i = 0; i < m; ++i) {
                            trial[i] -= coefficient * u(i, previous);
                        }
                    }
                }
                const double norm = trial.l2_norm();
                if (norm > best_norm) {
                    best_norm = norm;
                    best = std::move(trial);
                }
            }
            if (best_norm <= 0.0) {
                throw core::AtlasError(core::ErrorCode::numerical_error,
                                       "failed to complete orthonormal basis in SVD",
                                       "svd_decompose");
            }
            best /= best_norm;
            for (std::size_t i = 0; i < m; ++i) {
                u(i, k) = best[i];
            }
        }
    }
    return {std::move(u), std::move(sorted_singular), std::move(sorted_v)};
}

}  // namespace

LUDecomposition lu_decompose(const Matrix& matrix, double pivot_tolerance) {
    require_square(matrix, "lu_decompose");
    const std::size_t n = matrix.rows();
    LUDecomposition result;
    result.lu = matrix;
    result.permutation.resize(n);
    std::iota(result.permutation.begin(), result.permutation.end(), 0);
    result.sign = 1;

    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot_row = column;
        double pivot_value = std::abs(result.lu(column, column));
        for (std::size_t row = column + 1; row < n; ++row) {
            const double candidate = std::abs(result.lu(row, column));
            if (candidate > pivot_value) {
                pivot_value = candidate;
                pivot_row = row;
            }
        }
        if (pivot_value <= pivot_tolerance) {
            result.singular = true;
            return result;
        }
        if (pivot_row != column) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(result.lu(column, j), result.lu(pivot_row, j));
            }
            std::swap(result.permutation[column], result.permutation[pivot_row]);
            result.sign = -result.sign;
        }
        const double pivot = result.lu(column, column);
        for (std::size_t row = column + 1; row < n; ++row) {
            const double factor = result.lu(row, column) / pivot;
            result.lu(row, column) = factor;
            for (std::size_t j = column + 1; j < n; ++j) {
                result.lu(row, j) -= factor * result.lu(column, j);
            }
        }
    }
    return result;
}

Vector solve_lu(const LUDecomposition& decomposition, const Vector& rhs) {
    const Matrix& lu = decomposition.lu;
    require_square(lu, "solve_lu");
    if (decomposition.singular) {
        throw core::AtlasError(core::ErrorCode::singular_matrix,
                               "cannot solve with a singular LU factorization", "solve_lu");
    }
    const std::size_t n = lu.rows();
    if (rhs.size() != n) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "right-hand side dimension does not match matrix", "solve_lu");
    }
    Vector permuted(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        permuted[i] = rhs[decomposition.permutation[i]];
    }
    Matrix lower(n, n, 0.0);
    Matrix upper(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        lower(i, i) = 1.0;
        for (std::size_t j = 0; j < i; ++j) {
            lower(i, j) = lu(i, j);
        }
        for (std::size_t j = i; j < n; ++j) {
            upper(i, j) = lu(i, j);
        }
    }
    const Vector y = forward_substitute(lower, permuted);
    return back_substitute(upper, y);
}

double determinant(const LUDecomposition& decomposition) {
    require_square(decomposition.lu, "determinant");
    if (decomposition.singular) {
        return 0.0;
    }
    double result = static_cast<double>(decomposition.sign);
    for (std::size_t i = 0; i < decomposition.lu.rows(); ++i) {
        result *= decomposition.lu(i, i);
    }
    return result;
}

double determinant(const Matrix& matrix) { return determinant(lu_decompose(matrix)); }

QRDecomposition qr_decompose(const Matrix& matrix) {
    if (matrix.rows() < matrix.cols()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "reduced QR decomposition requires rows >= columns",
                               "qr_decompose");
    }
    const std::size_t m = matrix.rows();
    const std::size_t n = matrix.cols();
    Matrix r = matrix;
    Matrix q = Matrix::identity(m);

    for (std::size_t k = 0; k < n; ++k) {
        Vector x(m - k, 0.0);
        double norm = 0.0;
        for (std::size_t i = k; i < m; ++i) {
            x[i - k] = r(i, k);
            norm += x[i - k] * x[i - k];
        }
        norm = std::sqrt(norm);
        if (norm == 0.0) {
            continue;
        }
        const double alpha = x[0] >= 0.0 ? -norm : norm;
        x[0] -= alpha;
        const double x_norm_squared = dot(x, x);
        if (x_norm_squared == 0.0) {
            continue;
        }
        const double beta = 2.0 / x_norm_squared;
        for (std::size_t j = k; j < n; ++j) {
            double projection = 0.0;
            for (std::size_t i = k; i < m; ++i) {
                projection += x[i - k] * r(i, j);
            }
            for (std::size_t i = k; i < m; ++i) {
                r(i, j) -= beta * x[i - k] * projection;
            }
        }
        for (std::size_t i = 0; i < m; ++i) {
            double projection = 0.0;
            for (std::size_t j = k; j < m; ++j) {
                projection += q(i, j) * x[j - k];
            }
            for (std::size_t j = k; j < m; ++j) {
                q(i, j) -= beta * projection * x[j - k];
            }
        }
    }
    QRDecomposition result;
    result.q = q.submatrix(0, 0, m, n);
    result.r = r.submatrix(0, 0, n, n);
    return result;
}

Vector solve_qr(const QRDecomposition& decomposition, const Vector& rhs) {
    if (decomposition.q.cols() != decomposition.r.rows() ||
        decomposition.r.rows() != decomposition.r.cols()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "invalid QR decomposition dimensions", "solve_qr");
    }
    if (rhs.size() != decomposition.q.rows()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "right-hand side dimension does not match matrix", "solve_qr");
    }
    const Vector transformed = decomposition.q.transpose() * rhs;
    return back_substitute(decomposition.r, transformed);
}

CholeskyDecomposition cholesky_decompose(const Matrix& matrix,
                                         math::Tolerance<double> symmetry_tolerance) {
    require_square(matrix, "cholesky_decompose");
    if (!matrix.is_symmetric(symmetry_tolerance)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "Cholesky decomposition requires a symmetric matrix",
                               "cholesky_decompose");
    }
    const std::size_t n = matrix.rows();
    CholeskyDecomposition result;
    result.l = Matrix(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = matrix(i, j);
            for (std::size_t k = 0; k < j; ++k) {
                sum -= result.l(i, k) * result.l(j, k);
            }
            if (i == j) {
                if (sum <= 0.0) {
                    throw core::AtlasError(core::ErrorCode::domain_error,
                                           "matrix is not positive definite",
                                           "cholesky_decompose");
                }
                result.l(i, j) = std::sqrt(sum);
            } else {
                result.l(i, j) = sum / result.l(j, j);
            }
        }
    }
    return result;
}

Vector solve_cholesky(const CholeskyDecomposition& decomposition, const Vector& rhs) {
    require_square(decomposition.l, "solve_cholesky");
    if (rhs.size() != decomposition.l.rows()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "right-hand side dimension does not match matrix",
                               "solve_cholesky");
    }
    const Vector y = forward_substitute(decomposition.l, rhs);
    const Vector z = back_substitute(decomposition.l.transpose(), y);
    return z;
}

SingularValueDecomposition svd_decompose(const Matrix& matrix, int max_sweeps) {
    if (matrix.rows() == 0 || matrix.cols() == 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "SVD requires a non-empty matrix", "svd_decompose");
    }
    if (max_sweeps <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "max_sweeps must be positive", "svd_decompose");
    }
    if (matrix.rows() >= matrix.cols()) {
        OneSidedSvd tall = one_sided_svd_tall(matrix, max_sweeps);
        return {std::move(tall.u), std::move(tall.s), std::move(tall.v)};
    }
    OneSidedSvd transposed = one_sided_svd_tall(matrix.transpose(), max_sweeps);
    SingularValueDecomposition result;
    result.u = std::move(transposed.v);
    result.singular_values = std::move(transposed.s);
    result.v = std::move(transposed.u);
    return result;
}

double condition_number(const Matrix& matrix) {
    const auto decomposition = svd_decompose(matrix);
    if (decomposition.singular_values.empty()) {
        return 0.0;
    }
    const double largest = decomposition.singular_values[0];
    const double smallest = decomposition.singular_values[decomposition.singular_values.size() - 1];
    if (smallest == 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return largest / smallest;
}

std::size_t matrix_rank(const Matrix& matrix, double relative_tolerance) {
    if (matrix.rows() == 0 || matrix.cols() == 0) {
        return 0;
    }
    const auto decomposition = svd_decompose(matrix);
    if (decomposition.singular_values.empty() ||
        decomposition.singular_values[0] == 0.0) {
        return 0;
    }
    const double threshold = relative_tolerance * decomposition.singular_values[0];
    std::size_t rank = 0;
    for (std::size_t i = 0; i < decomposition.singular_values.size(); ++i) {
        if (decomposition.singular_values[i] > threshold) {
            ++rank;
        }
    }
    return rank;
}

EigenDecomposition symmetric_eigen(const Matrix& matrix, int max_sweeps, double tolerance) {
    require_square(matrix, "symmetric_eigen");
    if (!matrix.is_symmetric(math::Tolerance<double>{1e-10, 1e-10})) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "symmetric_eigen requires a symmetric matrix",
                               "symmetric_eigen");
    }
    if (max_sweeps <= 0 || tolerance < 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "invalid symmetric_eigen convergence parameters",
                               "symmetric_eigen");
    }
    const std::size_t n = matrix.rows();
    Matrix a = matrix;
    Matrix v = Matrix::identity(n);
    const double scale = std::max(1.0, a.frobenius_norm());
    const double threshold = tolerance * scale;

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double maximum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                maximum = std::max(maximum, std::abs(a(i, j)));
            }
        }
        if (maximum <= threshold) {
            break;
        }
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = a(p, q);
                if (std::abs(apq) <= threshold / static_cast<double>(n)) {
                    continue;
                }
                const double tau = (a(q, q) - a(p, p)) / (2.0 * apq);
                const double sign = tau >= 0.0 ? 1.0 : -1.0;
                const double t = sign / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                for (std::size_t k = 0; k < n; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const double akp = a(k, p);
                    const double akq = a(k, q);
                    a(k, p) = c * akp - s * akq;
                    a(p, k) = a(k, p);
                    a(k, q) = s * akp + c * akq;
                    a(q, k) = a(k, q);
                }
                const double app = a(p, p);
                const double aqq = a(q, q);
                a(p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a(q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a(p, q) = 0.0;
                a(q, p) = 0.0;

                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = v(k, p);
                    const double vkq = v(k, q);
                    v(k, p) = c * vkp - s * vkq;
                    v(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }

    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t lhs, std::size_t rhs) { return a(lhs, lhs) < a(rhs, rhs); });

    EigenDecomposition result;
    result.eigenvalues = Vector(n, 0.0);
    result.eigenvectors = Matrix(n, n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
        result.eigenvalues[k] = a(order[k], order[k]);
        for (std::size_t i = 0; i < n; ++i) {
            result.eigenvectors(i, k) = v(i, order[k]);
        }
    }
    return result;
}

PowerIterationResult power_iteration(const Matrix& matrix, const Vector& initial,
                                     math::Tolerance<double> tolerance, int max_iterations) {
    require_square(matrix, "power_iteration");
    if (initial.size() != matrix.rows()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "initial vector dimension does not match matrix",
                               "power_iteration");
    }
    if (max_iterations <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "max_iterations must be positive", "power_iteration");
    }
    Vector vector = initial;
    if (vector.l2_norm() == 0.0) {
        throw core::AtlasError(core::ErrorCode::domain_error,
                               "initial vector must be non-zero", "power_iteration");
    }
    vector.normalize();
    double previous = 0.0;

    PowerIterationResult result;
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const Vector product = matrix * vector;
        const double norm = product.l2_norm();
        if (norm == 0.0) {
            result.eigenvalue = 0.0;
            result.eigenvector = vector;
            result.iterations = iteration;
            result.converged = true;
            return result;
        }
        vector = product / norm;
        const double eigenvalue = dot(vector, matrix * vector);
        result.eigenvalue = eigenvalue;
        result.eigenvector = vector;
        result.iterations = iteration;
        if (iteration > 1 && math::nearly_equal(eigenvalue, previous, tolerance)) {
            result.converged = true;
            return result;
        }
        previous = eigenvalue;
    }
    result.converged = false;
    return result;
}

Matrix matrix_inverse(const Matrix& matrix) {
    require_square(matrix, "matrix_inverse");
    const std::size_t n = matrix.rows();
    const auto decomposition = lu_decompose(matrix);
    if (decomposition.singular) {
        throw core::AtlasError(core::ErrorCode::singular_matrix,
                               "cannot invert a singular matrix", "matrix_inverse");
    }
    Matrix inverse(n, n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        Vector rhs(n, 0.0);
        rhs[j] = 1.0;
        const Vector column = solve_lu(decomposition, rhs);
        for (std::size_t i = 0; i < n; ++i) {
            inverse(i, j) = column[i];
        }
    }
    return inverse;
}

Matrix pseudo_inverse(const Matrix& matrix, double relative_tolerance) {
    const auto decomposition = svd_decompose(matrix);
    const std::size_t k = decomposition.singular_values.size();
    if (k == 0 || decomposition.singular_values[0] == 0.0) {
        return Matrix(matrix.cols(), matrix.rows(), 0.0);
    }
    const double threshold = relative_tolerance * decomposition.singular_values[0];
    Matrix sigma_inverse(k, k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        if (decomposition.singular_values[i] > threshold) {
            sigma_inverse(i, i) = 1.0 / decomposition.singular_values[i];
        }
    }
    return decomposition.v * sigma_inverse * decomposition.u.transpose();
}

double residual_norm(const Matrix& matrix, const Vector& solution, const Vector& rhs,
                     math::Tolerance<double> tolerance) {
    (void)tolerance;
    return (matrix * solution - rhs).l2_norm();
}

}  // namespace atlas::linear_algebra
