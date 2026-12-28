#pragma once

#include <cstddef>
#include <functional>

#include "atlas/linear_algebra/matrix.hpp"
#include "atlas/linear_algebra/vector.hpp"

namespace atlas::optimization {

using Objective = std::function<double(const linear_algebra::Vector&)>;
using Gradient = std::function<linear_algebra::Vector(const linear_algebra::Vector&)>;
using Hessian = std::function<linear_algebra::Matrix(const linear_algebra::Vector&)>;

struct LineSearchResult {
    double step{0.0};
    double value{0.0};
    int evaluations{0};
};

struct OptimizationResult {
    linear_algebra::Vector point;
    double value{0.0};
    linear_algebra::Vector gradient;
    int iterations{0};
    int evaluations{0};
    bool converged{false};
};

struct ScalarOptimizationResult {
    double point{0.0};
    double value{0.0};
    int iterations{0};
    int evaluations{0};
    bool converged{false};
};

LineSearchResult backtracking_line_search(const Objective& objective,
                                          const linear_algebra::Vector& point,
                                          const linear_algebra::Vector& direction,
                                          double directional_derivative,
                                          double initial_step = 1.0,
                                          double armijo_parameter = 1e-4,
                                          double shrinkage = 0.5, int max_steps = 50);

OptimizationResult gradient_descent(const Objective& objective, const Gradient& gradient,
                                    const linear_algebra::Vector& initial, double step_size,
                                    double tolerance = 1e-8, int max_iterations = 10000);

OptimizationResult gradient_descent_backtracking(const Objective& objective,
                                                 const Gradient& gradient,
                                                 const linear_algebra::Vector& initial,
                                                 double tolerance = 1e-8,
                                                 int max_iterations = 1000);

OptimizationResult newton_method(const Objective& objective, const Gradient& gradient,
                                 const Hessian& hessian, const linear_algebra::Vector& initial,
                                 double tolerance = 1e-8, int max_iterations = 100);

OptimizationResult bfgs(const Objective& objective, const Gradient& gradient,
                        const linear_algebra::Vector& initial, double tolerance = 1e-8,
                        int max_iterations = 1000);

ScalarOptimizationResult golden_section_search(const std::function<double(double)>& function,
                                               double a, double b,
                                               double tolerance = 1e-10,
                                               int max_iterations = 200);

}  // namespace atlas::optimization
