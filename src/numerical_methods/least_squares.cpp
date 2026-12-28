#include "atlas/numerical_methods/least_squares.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "atlas/core/error.hpp"
#include "atlas/linear_algebra/decomposition.hpp"

namespace atlas::numerical_methods {

namespace {

void require_finite_data(const linear_algebra::Matrix& matrix, const char* context) {
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        for (std::size_t j = 0; j < matrix.cols(); ++j) {
            if (!std::isfinite(matrix(i, j))) {
                throw core::AtlasError(core::ErrorCode::invalid_argument,
                                       "design matrix entries must be finite", context);
            }
        }
    }
}

void require_finite_data(const linear_algebra::Vector& vector, const char* name,
                         const char* context) {
    for (std::size_t i = 0; i < vector.size(); ++i) {
        if (!std::isfinite(vector[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   std::string(name) + " entries must be finite", context);
        }
    }
}

}  // namespace

LeastSquaresResult linear_least_squares(const linear_algebra::Matrix& design,
                                        const linear_algebra::Vector& observations) {
    if (design.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "design matrix must not be empty", "linear_least_squares");
    }
    if (design.rows() < design.cols()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "least squares requires rows >= columns", "linear_least_squares");
    }
    if (design.rows() != observations.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "observation count must match design matrix rows",
                               "linear_least_squares");
    }
    require_finite_data(design, "linear_least_squares");
    require_finite_data(observations, "observations", "linear_least_squares");

    const linear_algebra::QRDecomposition decomposition =
        linear_algebra::qr_decompose(design);
    const std::size_t columns = design.cols();
    const double scale =
        std::max(1.0, design.max_abs()) *
        static_cast<double>(std::max(design.rows(), design.cols()));
    const double rank_tolerance = 1e-12 * scale;
    for (std::size_t i = 0; i < columns; ++i) {
        if (std::abs(decomposition.r(i, i)) <= rank_tolerance) {
            throw core::AtlasError(core::ErrorCode::singular_matrix,
                                   "design matrix is rank deficient", "linear_least_squares");
        }
    }
    const linear_algebra::Vector coefficients =
        linear_algebra::solve_qr(decomposition, observations);
    const linear_algebra::Vector residual = design * coefficients - observations;
    const linear_algebra::Vector normal =
        design.transpose() * (design * coefficients) - design.transpose() * observations;
    LeastSquaresResult result;
    result.coefficients = coefficients;
    result.residual_norm = residual.l2_norm();
    result.normal_equation_residual = normal.l2_norm();
    if (!std::isfinite(result.residual_norm) || !std::isfinite(result.normal_equation_residual)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "least squares residual became non-finite",
                               "linear_least_squares");
    }
    return result;
}

linear_algebra::Vector polynomial_least_squares(const linear_algebra::Vector& x,
                                                const linear_algebra::Vector& y, int degree) {
    if (x.empty() || y.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "data vectors must not be empty", "polynomial_least_squares");
    }
    if (x.size() != y.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "x and y must have equal size", "polynomial_least_squares");
    }
    if (degree < 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "polynomial degree must be non-negative",
                               "polynomial_least_squares");
    }
    require_finite_data(x, "x", "polynomial_least_squares");
    require_finite_data(y, "y", "polynomial_least_squares");
    const auto columns = static_cast<std::size_t>(degree) + 1;
    if (x.size() < columns) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "not enough observations for the requested degree",
                               "polynomial_least_squares");
    }
    linear_algebra::Matrix design(x.size(), columns, 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        design(i, 0) = 1.0;
        for (std::size_t j = 1; j < columns; ++j) {
            design(i, j) = design(i, j - 1) * x[i];
        }
    }
    return linear_least_squares(design, y).coefficients;
}

double evaluate_polynomial(const linear_algebra::Vector& coefficients, double x) {
    if (coefficients.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "coefficient vector must not be empty", "evaluate_polynomial");
    }
    if (!std::isfinite(x)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "evaluation point must be finite", "evaluate_polynomial");
    }
    double result = 0.0;
    for (std::size_t offset = 0; offset < coefficients.size(); ++offset) {
        const std::size_t index = coefficients.size() - 1 - offset;
        if (!std::isfinite(coefficients[index])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "coefficients must be finite", "evaluate_polynomial");
        }
        result = result * x + coefficients[index];
    }
    if (!std::isfinite(result)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "polynomial evaluation overflowed", "evaluate_polynomial");
    }
    return result;
}

}  // namespace atlas::numerical_methods
