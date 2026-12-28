#include "atlas/calculus/differentiation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "atlas/core/error.hpp"

namespace atlas::calculus {

namespace {

void require_positive_step(double h, const char* context) {
    if (!std::isfinite(h) || h <= 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "step size must be finite and positive", context);
    }
}

double evaluate_formula(const ScalarFunction& function, double x, double h,
                        DifferenceFormula formula) {
    switch (formula) {
        case DifferenceFormula::forward:
            return (function(x + h) - function(x)) / h;
        case DifferenceFormula::backward:
            return (function(x) - function(x - h)) / h;
        case DifferenceFormula::central:
            return (function(x + h) - function(x - h)) / (2.0 * h);
    }
    throw core::AtlasError(core::ErrorCode::internal_error,
                           "unknown finite-difference formula", "derivative");
}

double higher_derivative_value(const ScalarFunction& function, double x, int order, double h) {
    const int half_width = order + 2;
    const int count = 2 * half_width + 1;
    std::vector<double> nodes(static_cast<std::size_t>(count), 0.0);
    std::vector<double> values(static_cast<std::size_t>(count), 0.0);
    for (int i = 0; i < count; ++i) {
        const int offset = i - half_width;
        nodes[static_cast<std::size_t>(i)] = static_cast<double>(offset) * h;
        values[static_cast<std::size_t>(i)] = function(x + nodes[static_cast<std::size_t>(i)]);
    }
    const std::vector<double> weights = finite_difference_weights(nodes, 0.0, order);
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        sum += weights[static_cast<std::size_t>(i)] * values[static_cast<std::size_t>(i)];
    }
    return sum;
}

}  // namespace

std::vector<double> finite_difference_weights(const std::vector<double>& nodes,
                                              double evaluation_point, int derivative_order) {
    if (derivative_order < 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "derivative order must be non-negative",
                               "finite_difference_weights");
    }
    const std::size_t count = nodes.size();
    if (count <= static_cast<std::size_t>(derivative_order)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "not enough nodes for the requested derivative order",
                               "finite_difference_weights");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(nodes[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "nodes must be finite", "finite_difference_weights");
        }
        for (std::size_t j = i + 1; j < count; ++j) {
            if (nodes[i] == nodes[j]) {
                throw core::AtlasError(core::ErrorCode::invalid_argument,
                                       "nodes must be distinct", "finite_difference_weights");
            }
        }
    }
    const int n = static_cast<int>(count) - 1;
    const int m = derivative_order;
    std::vector<std::vector<double>> table(static_cast<std::size_t>(m) + 1,
                                           std::vector<double>(count, 0.0));
    table[0][0] = 1.0;
    double c1 = 1.0;
    double c4 = nodes[0] - evaluation_point;
    for (int i = 1; i <= n; ++i) {
        const int mn = std::min(i, m);
        const auto ii = static_cast<std::size_t>(i);
        double c2 = 1.0;
        const double c5 = c4;
        c4 = nodes[ii] - evaluation_point;
        for (int j = 0; j < i; ++j) {
            const auto jj = static_cast<std::size_t>(j);
            const double c3 = nodes[ii] - nodes[jj];
            c2 *= c3;
            if (j == i - 1) {
                for (int k = mn; k >= 1; --k) {
                    const auto kk = static_cast<std::size_t>(k);
                    table[kk][ii] =
                        c1 * (static_cast<double>(k) * table[kk - 1][ii - 1] -
                              c5 * table[kk][ii - 1]) /
                        c2;
                }
                table[0][ii] = -c1 * c5 * table[0][ii - 1] / c2;
            }
            for (int k = mn; k >= 1; --k) {
                const auto kk = static_cast<std::size_t>(k);
                table[kk][jj] =
                    (c4 * table[kk][jj] - static_cast<double>(k) * table[kk - 1][jj]) / c3;
            }
            table[0][jj] = c4 * table[0][jj] / c3;
        }
        c1 = c2;
    }
    std::vector<double> weights(count, 0.0);
    for (std::size_t j = 0; j < count; ++j) {
        weights[j] = table[static_cast<std::size_t>(m)][j];
    }
    return weights;
}

DerivativeResult derivative(const ScalarFunction& function, double x, double h,
                            DifferenceFormula formula) {
    require_positive_step(h, "derivative");
    const double value = evaluate_formula(function, x, h, formula);
    const double refined = evaluate_formula(function, x, h * 0.5, formula);
    const double scale = formula == DifferenceFormula::central ? 1.0 / 3.0 : 1.0;
    return {value, std::abs(value - refined) * scale};
}

DerivativeResult second_derivative(const ScalarFunction& function, double x, double h) {
    require_positive_step(h, "second_derivative");
    const auto evaluate = [&](double step) {
        return (function(x + step) - 2.0 * function(x) + function(x - step)) / (step * step);
    };
    const double value = evaluate(h);
    const double refined = evaluate(h * 0.5);
    return {value, std::abs(value - refined) / 3.0};
}

DerivativeResult higher_derivative(const ScalarFunction& function, double x, int order,
                                   double h) {
    if (order < 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "derivative order must be non-negative", "higher_derivative");
    }
    require_positive_step(h, "higher_derivative");
    if (order == 0) {
        return {function(x), 0.0};
    }
    const double value = higher_derivative_value(function, x, order, h);
    const double refined = higher_derivative_value(function, x, order, h * 0.5);
    return {value, std::abs(value - refined)};
}

DerivativeResult partial_derivative(const MultivariateFunction& function,
                                    const linear_algebra::Vector& point, std::size_t index,
                                    double h, DifferenceFormula formula) {
    if (index >= point.size()) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "partial derivative index out of range", "partial_derivative");
    }
    const ScalarFunction coordinate_function = [&](double coordinate) {
        linear_algebra::Vector shifted = point;
        shifted[index] = coordinate;
        return function(shifted);
    };
    return derivative(coordinate_function, point[index], h, formula);
}

linear_algebra::Vector gradient(const MultivariateFunction& function,
                                const linear_algebra::Vector& point, double h) {
    require_positive_step(h, "gradient");
    linear_algebra::Vector result(point.size(), 0.0);
    for (std::size_t i = 0; i < point.size(); ++i) {
        result[i] = partial_derivative(function, point, i, h).value;
    }
    return result;
}

linear_algebra::Matrix jacobian(const VectorFunction& function,
                                const linear_algebra::Vector& point, double h) {
    require_positive_step(h, "jacobian");
    const linear_algebra::Vector base = function(point);
    const std::size_t components = base.size();
    const std::size_t dimensions = point.size();
    linear_algebra::Matrix result(components, dimensions, 0.0);
    for (std::size_t j = 0; j < dimensions; ++j) {
        linear_algebra::Vector forward = point;
        linear_algebra::Vector backward = point;
        forward[j] += h;
        backward[j] -= h;
        const linear_algebra::Vector f_forward = function(forward);
        const linear_algebra::Vector f_backward = function(backward);
        if (f_forward.size() != components || f_backward.size() != components) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "function output dimension changed during differentiation",
                                   "jacobian");
        }
        for (std::size_t i = 0; i < components; ++i) {
            result(i, j) = (f_forward[i] - f_backward[i]) / (2.0 * h);
        }
    }
    return result;
}

linear_algebra::Matrix hessian(const MultivariateFunction& function,
                               const linear_algebra::Vector& point, double h) {
    require_positive_step(h, "hessian");
    const std::size_t n = point.size();
    linear_algebra::Matrix result(n, n, 0.0);
    const double center = function(point);
    for (std::size_t i = 0; i < n; ++i) {
        linear_algebra::Vector plus = point;
        linear_algebra::Vector minus = point;
        plus[i] += h;
        minus[i] -= h;
        result(i, i) = (function(plus) - 2.0 * center + function(minus)) / (h * h);
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            linear_algebra::Vector pp = point;
            linear_algebra::Vector pm = point;
            linear_algebra::Vector mp = point;
            linear_algebra::Vector mm = point;
            pp[i] += h;
            pp[j] += h;
            pm[i] += h;
            pm[j] -= h;
            mp[i] -= h;
            mp[j] += h;
            mm[i] -= h;
            mm[j] -= h;
            const double value =
                (function(pp) - function(pm) - function(mp) + function(mm)) / (4.0 * h * h);
            result(i, j) = value;
            result(j, i) = value;
        }
    }
    return result;
}

}  // namespace atlas::calculus
