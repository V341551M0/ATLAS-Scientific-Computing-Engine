#pragma once

#include "atlas/linear_algebra/matrix.hpp"
#include "atlas/linear_algebra/vector.hpp"

namespace atlas::numerical_methods {

struct LeastSquaresResult {
    linear_algebra::Vector coefficients;
    double residual_norm{0.0};
    double normal_equation_residual{0.0};
};

LeastSquaresResult linear_least_squares(const linear_algebra::Matrix& design,
                                        const linear_algebra::Vector& observations);

linear_algebra::Vector polynomial_least_squares(const linear_algebra::Vector& x,
                                                const linear_algebra::Vector& y, int degree);

double evaluate_polynomial(const linear_algebra::Vector& coefficients, double x);

}  // namespace atlas::numerical_methods
