#include "atlas/numerical_methods/interpolation.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <utility>

#include "atlas/core/error.hpp"

namespace atlas::numerical_methods {

namespace {

void require_finite_value(double value, const char* name, const char* context) {
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be finite", context);
    }
}

void require_interpolation_data(const linear_algebra::Vector& nodes,
                                const linear_algebra::Vector& values, const char* context) {
    if (nodes.empty() || values.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "interpolation nodes and values must not be empty", context);
    }
    if (nodes.size() != values.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "interpolation nodes and values must have equal size", context);
    }
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        require_finite_value(nodes[i], "node", context);
        require_finite_value(values[i], "value", context);
    }
}

void require_unique_nodes(const linear_algebra::Vector& nodes, const char* context) {
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        for (std::size_t j = i + 1; j < nodes.size(); ++j) {
            if (nodes[i] == nodes[j]) {
                throw core::AtlasError(core::ErrorCode::invalid_argument,
                                       "interpolation nodes must be distinct", context);
            }
        }
    }
}

std::size_t find_segment(const CubicSpline& spline, double x, const char* context) {
    if (spline.nodes.size() < 2 || spline.a.size() != spline.nodes.size() ||
        spline.b.size() != spline.nodes.size() || spline.c.size() != spline.nodes.size() ||
        spline.d.size() != spline.nodes.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument, "spline is not initialized",
                               context);
    }
    if (!std::isfinite(x)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument, "evaluation point must be finite",
                               context);
    }
    if (x < spline.nodes[0] || x > spline.nodes[spline.nodes.size() - 1]) {
        throw core::AtlasError(core::ErrorCode::out_of_range,
                               "evaluation point lies outside the spline domain", context);
    }
    const auto iterator =
        std::upper_bound(spline.nodes.begin(), spline.nodes.end(), x);
    if (iterator == spline.nodes.end()) {
        return spline.nodes.size() - 2;
    }
    const auto index = static_cast<std::size_t>(iterator - spline.nodes.begin());
    return index == 0 ? 0 : index - 1;
}

}  // namespace

BarycentricInterpolator::BarycentricInterpolator(linear_algebra::Vector nodes,
                                                 linear_algebra::Vector values)
    : nodes_(std::move(nodes)), values_(std::move(values)) {
    require_interpolation_data(nodes_, values_, "BarycentricInterpolator");
    require_unique_nodes(nodes_, "BarycentricInterpolator");
    weights_ = linear_algebra::Vector(nodes_.size(), 1.0);
    if (nodes_.size() == 1) {
        return;
    }
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        double product = 1.0;
        for (std::size_t j = 0; j < nodes_.size(); ++j) {
            if (i != j) {
                product *= nodes_[i] - nodes_[j];
            }
        }
        if (product == 0.0 || !std::isfinite(product)) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "barycentric weight computation failed",
                                   "BarycentricInterpolator");
        }
        weights_[i] = 1.0 / product;
    }
}

double BarycentricInterpolator::evaluate(double x) const {
    if (!std::isfinite(x)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "evaluation point must be finite", "BarycentricInterpolator");
    }
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        if (x == nodes_[i]) {
            return values_[i];
        }
    }
    if (nodes_.size() == 1) {
        return values_[0];
    }
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const double term = weights_[i] / (x - nodes_[i]);
        numerator += term * values_[i];
        denominator += term;
    }
    if (denominator == 0.0 || !std::isfinite(numerator) || !std::isfinite(denominator)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "barycentric evaluation became numerically unstable",
                               "BarycentricInterpolator");
    }
    return numerator / denominator;
}

double lagrange_interpolate(const linear_algebra::Vector& nodes,
                            const linear_algebra::Vector& values, double x) {
    const BarycentricInterpolator interpolator(nodes, values);
    return interpolator.evaluate(x);
}

linear_algebra::Vector newton_divided_differences(const linear_algebra::Vector& nodes,
                                                  const linear_algebra::Vector& values) {
    require_interpolation_data(nodes, values, "newton_divided_differences");
    require_unique_nodes(nodes, "newton_divided_differences");
    linear_algebra::Vector coefficients = values;
    const std::size_t count = nodes.size();
    for (std::size_t order = 1; order < count; ++order) {
        for (std::size_t i = count - 1; i >= order; --i) {
            const double denominator = nodes[i] - nodes[i - order];
            if (denominator == 0.0) {
                throw core::AtlasError(core::ErrorCode::invalid_argument,
                                       "interpolation nodes must be distinct",
                                       "newton_divided_differences");
            }
            coefficients[i] = (coefficients[i] - coefficients[i - 1]) / denominator;
        }
    }
    return coefficients;
}

double evaluate_newton_polynomial(const linear_algebra::Vector& nodes,
                                  const linear_algebra::Vector& coefficients, double x) {
    if (nodes.empty() || coefficients.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "nodes and coefficients must not be empty",
                               "evaluate_newton_polynomial");
    }
    if (nodes.size() != coefficients.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "nodes and coefficients must have equal size",
                               "evaluate_newton_polynomial");
    }
    if (!std::isfinite(x)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "evaluation point must be finite", "evaluate_newton_polynomial");
    }
    double result = coefficients[nodes.size() - 1];
    for (std::size_t offset = 1; offset < nodes.size(); ++offset) {
        const std::size_t index = nodes.size() - 1 - offset;
        result = result * (x - nodes[index]) + coefficients[index];
    }
    if (!std::isfinite(result)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "Newton polynomial evaluation overflowed",
                               "evaluate_newton_polynomial");
    }
    return result;
}

linear_algebra::Vector chebyshev_nodes(int count, double a, double b) {
    if (count <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "number of Chebyshev nodes must be positive", "chebyshev_nodes");
    }
    if (!std::isfinite(a) || !std::isfinite(b) || !(a < b)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "Chebyshev interval must satisfy finite a < b", "chebyshev_nodes");
    }
    linear_algebra::Vector nodes(static_cast<std::size_t>(count), 0.0);
    const double midpoint = 0.5 * (a + b);
    const double half_width = 0.5 * (b - a);
    const double pi = std::numbers::pi_v<double>;
    for (int i = 0; i < count; ++i) {
        const double angle = (2.0 * static_cast<double>(i) + 1.0) * pi /
                             (2.0 * static_cast<double>(count));
        nodes[static_cast<std::size_t>(i)] = midpoint - half_width * std::cos(angle);
    }
    return nodes;
}

double CubicSpline::evaluate(double x) const {
    const std::size_t index = find_segment(*this, x, "CubicSpline::evaluate");
    const double dx = x - nodes[index];
    return a[index] + dx * (b[index] + dx * (c[index] + dx * d[index]));
}

double CubicSpline::derivative(double x) const {
    const std::size_t index = find_segment(*this, x, "CubicSpline::derivative");
    const double dx = x - nodes[index];
    return b[index] + dx * (2.0 * c[index] + 3.0 * dx * d[index]);
}

double CubicSpline::second_derivative(double x) const {
    const std::size_t index = find_segment(*this, x, "CubicSpline::second_derivative");
    const double dx = x - nodes[index];
    return 2.0 * c[index] + 6.0 * dx * d[index];
}

CubicSpline natural_cubic_spline(const linear_algebra::Vector& nodes,
                                 const linear_algebra::Vector& values) {
    require_interpolation_data(nodes, values, "natural_cubic_spline");
    const std::size_t count = nodes.size();
    if (count < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "natural cubic spline requires at least two nodes",
                               "natural_cubic_spline");
    }
    CubicSpline spline;
    spline.nodes = nodes;
    spline.a = values;
    spline.b = linear_algebra::Vector(count, 0.0);
    spline.c = linear_algebra::Vector(count, 0.0);
    spline.d = linear_algebra::Vector(count, 0.0);
    for (std::size_t i = 1; i < count; ++i) {
        if (!(nodes[i - 1] < nodes[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "spline nodes must be strictly increasing",
                                   "natural_cubic_spline");
        }
    }
    if (count == 2) {
        spline.b[0] = (values[1] - values[0]) / (nodes[1] - nodes[0]);
        return spline;
    }

    linear_algebra::Vector h(count - 1, 0.0);
    linear_algebra::Vector alpha(count, 0.0);
    for (std::size_t i = 0; i + 1 < count; ++i) {
        h[i] = nodes[i + 1] - nodes[i];
    }
    for (std::size_t i = 1; i + 1 < count; ++i) {
        alpha[i] = 3.0 / h[i] * (values[i + 1] - values[i]) -
                   3.0 / h[i - 1] * (values[i] - values[i - 1]);
    }

    linear_algebra::Vector l(count, 0.0);
    linear_algebra::Vector mu(count, 0.0);
    linear_algebra::Vector z(count, 0.0);
    l[0] = 1.0;
    for (std::size_t i = 1; i + 1 < count; ++i) {
        l[i] = 2.0 * (nodes[i + 1] - nodes[i - 1]) - h[i - 1] * mu[i - 1];
        if (l[i] == 0.0 || !std::isfinite(l[i])) {
            throw core::AtlasError(core::ErrorCode::singular_matrix,
                                   "spline tridiagonal system is singular",
                                   "natural_cubic_spline");
        }
        mu[i] = h[i] / l[i];
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
    }
    l[count - 1] = 1.0;

    for (std::size_t offset = 1; offset < count; ++offset) {
        const std::size_t i = count - 1 - offset;
        spline.c[i] = z[i] - mu[i] * spline.c[i + 1];
    }
    for (std::size_t i = 0; i + 1 < count; ++i) {
        spline.b[i] = (values[i + 1] - values[i]) / h[i] -
                      h[i] * (spline.c[i + 1] + 2.0 * spline.c[i]) / 3.0;
        spline.d[i] = (spline.c[i + 1] - spline.c[i]) / (3.0 * h[i]);
    }
    return spline;
}

}  // namespace atlas::numerical_methods
