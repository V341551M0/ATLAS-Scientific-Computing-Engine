#include "atlas/optimization/optimization.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "atlas/core/error.hpp"
#include "atlas/linear_algebra/linear_systems.hpp"

namespace atlas::optimization {

namespace {

void require_objective(const Objective& objective, const char* context) {
    if (!objective) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "objective function must not be empty", context);
    }
}

void require_gradient_function(const Gradient& gradient, const char* context) {
    if (!gradient) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "gradient function must not be empty", context);
    }
}

void require_hessian_function(const Hessian& hessian, const char* context) {
    if (!hessian) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "Hessian function must not be empty", context);
    }
}

void require_initial_point(const linear_algebra::Vector& initial, const char* context) {
    if (initial.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "initial point must not be empty", context);
    }
    for (std::size_t i = 0; i < initial.size(); ++i) {
        if (!std::isfinite(initial[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "initial point must be finite", context);
        }
    }
}

void require_tolerance(double tolerance, const char* context) {
    if (!(tolerance > 0.0) || !std::isfinite(tolerance)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "tolerance must be finite and positive", context);
    }
}

void require_max_iterations(int max_iterations, const char* context) {
    if (max_iterations <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "max iterations must be positive", context);
    }
}

double safe_objective(const Objective& objective, const linear_algebra::Vector& point,
                      const char* context) {
    const double value = objective(point);
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "objective function produced a non-finite value", context);
    }
    return value;
}

linear_algebra::Vector safe_gradient(const Gradient& gradient,
                                     const linear_algebra::Vector& point, std::size_t dimension,
                                     const char* context) {
    linear_algebra::Vector result = gradient(point);
    if (result.size() != dimension) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "gradient dimension does not match point", context);
    }
    for (std::size_t i = 0; i < dimension; ++i) {
        if (!std::isfinite(result[i])) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "gradient produced a non-finite value", context);
        }
    }
    return result;
}

void require_parameters(const Objective& objective, const Gradient& gradient,
                        const linear_algebra::Vector& initial, double tolerance,
                        int max_iterations, const char* context) {
    require_objective(objective, context);
    require_gradient_function(gradient, context);
    require_initial_point(initial, context);
    require_tolerance(tolerance, context);
    require_max_iterations(max_iterations, context);
}

OptimizationResult finalize_result(const Objective& objective, const Gradient& gradient,
                                   linear_algebra::Vector point, int iterations, int evaluations,
                                   const char* context) {
    OptimizationResult result;
    result.point = std::move(point);
    result.gradient = safe_gradient(gradient, result.point, result.point.size(), context);
    result.value = safe_objective(objective, result.point, context);
    result.iterations = iterations;
    result.evaluations = evaluations + 2;
    result.converged = false;
    return result;
}

}  // namespace

LineSearchResult backtracking_line_search(const Objective& objective,
                                          const linear_algebra::Vector& point,
                                          const linear_algebra::Vector& direction,
                                          double directional_derivative, double initial_step,
                                          double armijo_parameter, double shrinkage,
                                          int max_steps) {
    require_objective(objective, "backtracking_line_search");
    require_initial_point(point, "backtracking_line_search");
    if (direction.size() != point.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "direction dimension does not match point",
                               "backtracking_line_search");
    }
    for (std::size_t i = 0; i < direction.size(); ++i) {
        if (!std::isfinite(direction[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "direction must be finite", "backtracking_line_search");
        }
    }
    if (!std::isfinite(directional_derivative)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "directional derivative must be finite",
                               "backtracking_line_search");
    }
    if (!(directional_derivative < 0.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "search direction must be a descent direction",
                               "backtracking_line_search");
    }
    if (!(initial_step > 0.0) || !std::isfinite(initial_step)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "initial step must be finite and positive",
                               "backtracking_line_search");
    }
    if (!(armijo_parameter > 0.0 && armijo_parameter < 1.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "Armijo parameter must lie in (0, 1)",
                               "backtracking_line_search");
    }
    if (!(shrinkage > 0.0 && shrinkage < 1.0)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "shrinkage factor must lie in (0, 1)",
                               "backtracking_line_search");
    }
    if (max_steps <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "max steps must be positive", "backtracking_line_search");
    }
    const double current_value = safe_objective(objective, point, "backtracking_line_search");
    double step = initial_step;
    for (int evaluation = 1; evaluation <= max_steps; ++evaluation) {
        const linear_algebra::Vector candidate = point + direction * step;
        const double candidate_value = objective(candidate);
        if (std::isfinite(candidate_value) &&
            candidate_value <= current_value + armijo_parameter * step * directional_derivative) {
            return {step, candidate_value, evaluation};
        }
        step *= shrinkage;
    }
    throw core::AtlasError(core::ErrorCode::not_converged,
                           "backtracking line search failed to find a sufficient decrease",
                           "backtracking_line_search");
}

OptimizationResult gradient_descent(const Objective& objective, const Gradient& gradient,
                                    const linear_algebra::Vector& initial, double step_size,
                                    double tolerance, int max_iterations) {
    require_parameters(objective, gradient, initial, tolerance, max_iterations,
                       "gradient_descent");
    if (!(step_size > 0.0) || !std::isfinite(step_size)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "step size must be finite and positive", "gradient_descent");
    }
    linear_algebra::Vector point = initial;
    int evaluations = 0;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        const linear_algebra::Vector grad =
            safe_gradient(gradient, point, initial.size(), "gradient_descent");
        ++evaluations;
        if (grad.l2_norm() <= tolerance) {
            OptimizationResult result;
            result.point = point;
            result.gradient = grad;
            result.value = safe_objective(objective, point, "gradient_descent");
            result.iterations = iteration;
            result.evaluations = evaluations + 1;
            result.converged = true;
            return result;
        }
        point -= grad * step_size;
        for (std::size_t i = 0; i < point.size(); ++i) {
            if (!std::isfinite(point[i])) {
                throw core::AtlasError(core::ErrorCode::numerical_error,
                                       "fixed-step gradient descent diverged",
                                       "gradient_descent");
            }
        }
    }
    OptimizationResult result = finalize_result(objective, gradient, point, max_iterations,
                                                evaluations, "gradient_descent");
    result.converged = false;
    return result;
}

OptimizationResult gradient_descent_backtracking(const Objective& objective,
                                                 const Gradient& gradient,
                                                 const linear_algebra::Vector& initial,
                                                 double tolerance, int max_iterations) {
    require_parameters(objective, gradient, initial, tolerance, max_iterations,
                       "gradient_descent_backtracking");
    linear_algebra::Vector point = initial;
    int evaluations = 0;
    int line_search_evaluations = 0;
    const Objective counting_objective = [&](const linear_algebra::Vector& candidate) {
        ++line_search_evaluations;
        return objective(candidate);
    };
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        const linear_algebra::Vector grad =
            safe_gradient(gradient, point, initial.size(), "gradient_descent_backtracking");
        ++evaluations;
        if (grad.l2_norm() <= tolerance) {
            OptimizationResult result;
            result.point = point;
            result.gradient = grad;
            result.value = safe_objective(objective, point, "gradient_descent_backtracking");
            result.iterations = iteration;
            result.evaluations = evaluations + line_search_evaluations + 1;
            result.converged = true;
            return result;
        }
        const linear_algebra::Vector direction = -grad;
        const LineSearchResult line = backtracking_line_search(
            counting_objective, point, direction, -grad.squared_norm(), 1.0, 1e-4, 0.5, 60);
        point += direction * line.step;
    }
    OptimizationResult result = finalize_result(objective, gradient, point, max_iterations,
                                                evaluations + line_search_evaluations,
                                                "gradient_descent_backtracking");
    result.converged = false;
    return result;
}

OptimizationResult newton_method(const Objective& objective, const Gradient& gradient,
                                 const Hessian& hessian, const linear_algebra::Vector& initial,
                                 double tolerance, int max_iterations) {
    require_parameters(objective, gradient, initial, tolerance, max_iterations, "newton_method");
    require_hessian_function(hessian, "newton_method");
    linear_algebra::Vector point = initial;
    const std::size_t dimension = initial.size();
    int evaluations = 0;
    int line_search_evaluations = 0;
    const Objective counting_objective = [&](const linear_algebra::Vector& candidate) {
        ++line_search_evaluations;
        return objective(candidate);
    };
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        const linear_algebra::Vector grad =
            safe_gradient(gradient, point, dimension, "newton_method");
        ++evaluations;
        if (grad.l2_norm() <= tolerance) {
            OptimizationResult result;
            result.point = point;
            result.gradient = grad;
            result.value = safe_objective(objective, point, "newton_method");
            result.iterations = iteration;
            result.evaluations = evaluations + line_search_evaluations + 1;
            result.converged = true;
            return result;
        }
        const linear_algebra::Matrix H = hessian(point);
        if (H.rows() != dimension || H.cols() != dimension) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "Hessian dimension does not match point", "newton_method");
        }
        for (std::size_t i = 0; i < dimension; ++i) {
            for (std::size_t j = 0; j < dimension; ++j) {
                if (!std::isfinite(H(i, j))) {
                    throw core::AtlasError(core::ErrorCode::numerical_error,
                                           "Hessian produced a non-finite entry",
                                           "newton_method");
                }
            }
        }
        linear_algebra::Vector direction =
            linear_algebra::gaussian_elimination(H, -grad);
        if (!(linear_algebra::dot(grad, direction) < 0.0)) {
            direction = -grad;
        }
        const double directional = linear_algebra::dot(grad, direction);
        const LineSearchResult line = backtracking_line_search(
            counting_objective, point, direction, directional, 1.0, 1e-4, 0.5, 60);
        point += direction * line.step;
    }
    OptimizationResult result = finalize_result(objective, gradient, point, max_iterations,
                                                evaluations + line_search_evaluations,
                                                "newton_method");
    result.converged = false;
    return result;
}

OptimizationResult bfgs(const Objective& objective, const Gradient& gradient,
                        const linear_algebra::Vector& initial, double tolerance,
                        int max_iterations) {
    require_parameters(objective, gradient, initial, tolerance, max_iterations, "bfgs");
    linear_algebra::Vector point = initial;
    const std::size_t dimension = initial.size();
    linear_algebra::Matrix inverse_hessian = linear_algebra::Matrix::identity(dimension);
    linear_algebra::Vector grad = safe_gradient(gradient, point, dimension, "bfgs");
    int evaluations = 1;
    int line_search_evaluations = 0;
    const Objective counting_objective = [&](const linear_algebra::Vector& candidate) {
        ++line_search_evaluations;
        return objective(candidate);
    };
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        if (grad.l2_norm() <= tolerance) {
            OptimizationResult result;
            result.point = point;
            result.gradient = grad;
            result.value = safe_objective(objective, point, "bfgs");
            result.iterations = iteration;
            result.evaluations = evaluations + line_search_evaluations + 1;
            result.converged = true;
            return result;
        }
        linear_algebra::Vector direction = -(inverse_hessian * grad);
        double directional = linear_algebra::dot(grad, direction);
        if (!(directional < -1e-15 * grad.l2_norm() * std::max(1.0, direction.l2_norm()))) {
            inverse_hessian = linear_algebra::Matrix::identity(dimension);
            direction = -grad;
            directional = -grad.squared_norm();
        }
        const LineSearchResult line = backtracking_line_search(
            counting_objective, point, direction, directional, 1.0, 1e-4, 0.5, 60);
        const linear_algebra::Vector step_vector = direction * line.step;
        const linear_algebra::Vector candidate = point + step_vector;
        const linear_algebra::Vector new_grad =
            safe_gradient(gradient, candidate, dimension, "bfgs");
        ++evaluations;
        const linear_algebra::Vector y = new_grad - grad;
        const double curvature = linear_algebra::dot(step_vector, y);
        const double curvature_scale = step_vector.l2_norm() * y.l2_norm();
        if (curvature > 1e-12 * curvature_scale) {
            const double rho = 1.0 / curvature;
            linear_algebra::Matrix v = linear_algebra::Matrix::identity(dimension);
            for (std::size_t i = 0; i < dimension; ++i) {
                for (std::size_t j = 0; j < dimension; ++j) {
                    v(i, j) -= rho * step_vector[i] * y[j];
                }
            }
            inverse_hessian = v * inverse_hessian * v.transpose();
            for (std::size_t i = 0; i < dimension; ++i) {
                for (std::size_t j = 0; j < dimension; ++j) {
                    inverse_hessian(i, j) += rho * step_vector[i] * step_vector[j];
                }
            }
        }
        point = candidate;
        grad = new_grad;
    }
    OptimizationResult result = finalize_result(objective, gradient, point, max_iterations,
                                                evaluations + line_search_evaluations,
                                                "bfgs");
    result.converged = false;
    return result;
}

ScalarOptimizationResult golden_section_search(const std::function<double(double)>& function,
                                               double a, double b, double tolerance,
                                               int max_iterations) {
    if (!function) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "function must not be empty", "golden_section_search");
    }
    if (!std::isfinite(a) || !std::isfinite(b) || !(a < b)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "interval must satisfy finite a < b", "golden_section_search");
    }
    require_tolerance(tolerance, "golden_section_search");
    require_max_iterations(max_iterations, "golden_section_search");
    const double golden = 0.5 * (std::sqrt(5.0) - 1.0);
    double left = a;
    double right = b;
    double c = right - golden * (right - left);
    double d = left + golden * (right - left);
    auto evaluate = [&](double x) {
        const double value = function(x);
        if (!std::isfinite(value)) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "objective produced a non-finite value",
                                   "golden_section_search");
        }
        return value;
    };
    double fc = evaluate(c);
    double fd = evaluate(d);
    int evaluations = 2;
    int iterations = 0;
    while (right - left > tolerance && iterations < max_iterations) {
        ++iterations;
        if (fc < fd) {
            right = d;
            d = c;
            fd = fc;
            c = right - golden * (right - left);
            fc = evaluate(c);
        } else {
            left = c;
            c = d;
            fc = fd;
            d = left + golden * (right - left);
            fd = evaluate(d);
        }
        ++evaluations;
    }
    const double point = 0.5 * (left + right);
    const double value = evaluate(point);
    ++evaluations;
    return {point, value, iterations, evaluations, right - left <= tolerance};
}

}  // namespace atlas::optimization
