#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "atlas/linear_algebra/matrix.hpp"
#include "atlas/linear_algebra/vector.hpp"

namespace atlas::calculus {

using ScalarFunction = std::function<double(double)>;
using MultivariateFunction = std::function<double(const linear_algebra::Vector&)>;
using VectorFunction = std::function<linear_algebra::Vector(const linear_algebra::Vector&)>;

enum class DifferenceFormula { forward, backward, central };

struct DerivativeResult {
    double value{0.0};
    double error_estimate{0.0};
};

DerivativeResult derivative(const ScalarFunction& function, double x, double h = 1e-5,
                            DifferenceFormula formula = DifferenceFormula::central);
DerivativeResult second_derivative(const ScalarFunction& function, double x, double h = 1e-4);
DerivativeResult higher_derivative(const ScalarFunction& function, double x, int order,
                                   double h = 1e-2);

std::vector<double> finite_difference_weights(const std::vector<double>& nodes,
                                              double evaluation_point, int derivative_order);

DerivativeResult partial_derivative(const MultivariateFunction& function,
                                    const linear_algebra::Vector& point, std::size_t index,
                                    double h = 1e-5,
                                    DifferenceFormula formula = DifferenceFormula::central);
linear_algebra::Vector gradient(const MultivariateFunction& function,
                                const linear_algebra::Vector& point, double h = 1e-5);
linear_algebra::Matrix jacobian(const VectorFunction& function,
                                const linear_algebra::Vector& point, double h = 1e-5);
linear_algebra::Matrix hessian(const MultivariateFunction& function,
                               const linear_algebra::Vector& point, double h = 1e-4);

}  // namespace atlas::calculus
