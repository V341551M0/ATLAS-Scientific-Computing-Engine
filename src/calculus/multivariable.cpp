#include "atlas/calculus/multivariable.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::calculus {

namespace {

void require_function(const std::function<double(const linear_algebra::Vector&)>& function,
                      const char* context) {
    if (!function) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "function must not be empty", context);
    }
}

void require_pair(const BivariateFunction& p, const BivariateFunction& q, const char* context) {
    if (!p || !q) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "bivariate functions must not be empty", context);
    }
}

void require_vector_function(const VectorField& field, const char* context) {
    if (!field) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "vector field must not be empty", context);
    }
}

void require_finite_bounds(double lower, double upper, const char* context) {
    if (!std::isfinite(lower) || !std::isfinite(upper)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "integration bounds must be finite", context);
    }
}

void require_ordered_bounds(double lower, double upper, const char* context) {
    if (!(lower < upper)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "surface parameter bounds must satisfy lower < upper", context);
    }
}

linear_algebra::Vector curve_derivative(const ParametricCurve& curve, double t) {
    constexpr double step = 1e-6;
    return (curve(t + step) - curve(t - step)) / (2.0 * step);
}

std::pair<linear_algebra::Vector, linear_algebra::Vector> surface_partials(
    const ParametricSurface& surface, double u, double v) {
    constexpr double step = 1e-6;
    const linear_algebra::Vector du =
        (surface(u + step, v) - surface(u - step, v)) / (2.0 * step);
    const linear_algebra::Vector dv =
        (surface(u, v + step) - surface(u, v - step)) / (2.0 * step);
    if (du.size() != 3 || dv.size() != 3) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "surface parametrization must be three-dimensional",
                               "surface_integral");
    }
    return {du, dv};
}

IntegrationResult surface_integral_impl(
    const std::function<double(const linear_algebra::Vector&, const linear_algebra::Vector&)>&
        integrand,
    const ParametricSurface& surface, double u0, double u1, double v0, double v1, int order,
    const char* context) {
    if (!surface) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "surface parametrization must not be empty", context);
    }
    require_finite_bounds(u0, u1, context);
    require_finite_bounds(v0, v1, context);
    if (order <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "quadrature order must be positive", context);
    }
    if (u0 == u1 || v0 == v1) {
        return {0.0, 0.0, 0, true};
    }
    require_ordered_bounds(u0, u1, context);
    require_ordered_bounds(v0, v1, context);

    const auto evaluate = [&](int quadrature_order) {
        const GaussLegendreRule rule = gauss_legendre_rule(quadrature_order);
        const double u_mid = 0.5 * (u0 + u1);
        const double u_half = 0.5 * (u1 - u0);
        const double v_mid = 0.5 * (v0 + v1);
        const double v_half = 0.5 * (v1 - v0);
        double total = 0.0;
        for (int i = 0; i < quadrature_order; ++i) {
            const double u = u_mid + u_half * rule.nodes[i];
            const double weight_u = u_half * rule.weights[i];
            for (int j = 0; j < quadrature_order; ++j) {
                const double v = v_mid + v_half * rule.nodes[j];
                const double weight_v = v_half * rule.weights[j];
                const auto [du, dv] = surface_partials(surface, u, v);
                const linear_algebra::Vector normal = linear_algebra::cross(du, dv);
                const linear_algebra::Vector point = surface(u, v);
                total += weight_u * weight_v * integrand(point, normal);
            }
        }
        return total;
    };
    const double coarse = evaluate(order);
    const double fine = evaluate(order + 1);
    const long long evaluations = static_cast<long long>(order) * order +
                                  static_cast<long long>(order + 1) * (order + 1);
    return {coarse, std::abs(coarse - fine), evaluations, true};
}

double integrate_hyperrectangle_recursive(
    const MultivariateFunction& function, const std::vector<std::vector<double>>& nodes,
    const std::vector<std::vector<double>>& weights, linear_algebra::Vector& point,
    std::size_t dimension, double weight) {
    if (dimension == nodes.size()) {
        return weight * function(point);
    }
    double total = 0.0;
    for (std::size_t k = 0; k < nodes[dimension].size(); ++k) {
        point[dimension] = nodes[dimension][k];
        total += integrate_hyperrectangle_recursive(function, nodes, weights, point,
                                                    dimension + 1,
                                                    weight * weights[dimension][k]);
    }
    return total;
}

TheoremVerification make_verification(double left, double right) {
    return {left, right, std::abs(left - right)};
}

}  // namespace

double multiple_integral(const MultivariateFunction& function,
                         const std::vector<std::pair<double, double>>& bounds, int order) {
    require_function(function, "multiple_integral");
    if (bounds.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "at least one integration dimension is required",
                               "multiple_integral");
    }
    if (order <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "quadrature order must be positive", "multiple_integral");
    }
    const std::size_t dimensions = bounds.size();
    double estimated_evaluations = 1.0;
    for (std::size_t i = 0; i < dimensions; ++i) {
        estimated_evaluations *= static_cast<double>(order);
    }
    if (estimated_evaluations > 5.0e7) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "requested quadrature grid is too large", "multiple_integral");
    }

    const GaussLegendreRule rule = gauss_legendre_rule(order);
    std::vector<std::vector<double>> nodes(dimensions);
    std::vector<std::vector<double>> weights(dimensions);
    double orientation = 1.0;
    for (std::size_t dim = 0; dim < dimensions; ++dim) {
        double lower = bounds[dim].first;
        double upper = bounds[dim].second;
        require_finite_bounds(lower, upper, "multiple_integral");
        if (lower == upper) {
            return 0.0;
        }
        if (lower > upper) {
            std::swap(lower, upper);
            orientation = -orientation;
        }
        const double midpoint = 0.5 * (lower + upper);
        const double half_width = 0.5 * (upper - lower);
        nodes[dim].resize(static_cast<std::size_t>(order));
        weights[dim].resize(static_cast<std::size_t>(order));
        for (int k = 0; k < order; ++k) {
            const auto index = static_cast<std::size_t>(k);
            nodes[dim][index] = midpoint + half_width * rule.nodes[index];
            weights[dim][index] = half_width * rule.weights[index];
        }
    }
    linear_algebra::Vector point(dimensions, 0.0);
    return orientation * integrate_hyperrectangle_recursive(function, nodes, weights, point, 0,
                                                            1.0);
}

double double_integral(const MultivariateFunction& function, double ax, double bx, double ay,
                       double by, int order) {
    return multiple_integral(function, {{ax, bx}, {ay, by}}, order);
}

double triple_integral(const MultivariateFunction& function, double ax, double bx, double ay,
                       double by, double az, double bz, int order) {
    return multiple_integral(function, {{ax, bx}, {ay, by}, {az, bz}}, order);
}

double divergence(const VectorField& field, const linear_algebra::Vector& point, double h) {
    require_vector_function(field, "divergence");
    const linear_algebra::Matrix jac = jacobian(field, point, h);
    if (jac.rows() != point.size() || jac.cols() != point.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "vector field dimension must match point dimension", "divergence");
    }
    double total = 0.0;
    for (std::size_t i = 0; i < point.size(); ++i) {
        total += jac(i, i);
    }
    return total;
}

linear_algebra::Vector curl(const VectorField& field, const linear_algebra::Vector& point,
                            double h) {
    require_vector_function(field, "curl");
    if (point.size() != 3) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "curl requires a three-dimensional point", "curl");
    }
    const linear_algebra::Matrix jac = jacobian(field, point, h);
    if (jac.rows() != 3) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "curl requires a three-dimensional vector field", "curl");
    }
    return {jac(2, 1) - jac(1, 2), jac(0, 2) - jac(2, 0), jac(1, 0) - jac(0, 1)};
}

IntegrationResult line_integral_scalar(const ScalarField& field, const ParametricCurve& curve,
                                       double t0, double t1, int panels) {
    require_function(field, "line_integral_scalar");
    if (!curve) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "curve must not be empty", "line_integral_scalar");
    }
    const Integrand integrand = [&](double t) {
        const linear_algebra::Vector point = curve(t);
        return field(point) * curve_derivative(curve, t).l2_norm();
    };
    return gauss_legendre(integrand, t0, t1, 5, panels);
}

IntegrationResult line_integral_vector(const VectorField& field, const ParametricCurve& curve,
                                       double t0, double t1, int panels) {
    require_vector_function(field, "line_integral_vector");
    if (!curve) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "curve must not be empty", "line_integral_vector");
    }
    const Integrand integrand = [&](double t) {
        const linear_algebra::Vector point = curve(t);
        return linear_algebra::dot(field(point), curve_derivative(curve, t));
    };
    return gauss_legendre(integrand, t0, t1, 5, panels);
}

IntegrationResult surface_integral_scalar(const ScalarField& field,
                                          const ParametricSurface& surface, double u0, double u1,
                                          double v0, double v1, int order) {
    require_function(field, "surface_integral_scalar");
    return surface_integral_impl(
        [&](const linear_algebra::Vector& point, const linear_algebra::Vector& normal) {
            return field(point) * normal.l2_norm();
        },
        surface, u0, u1, v0, v1, order, "surface_integral_scalar");
}

IntegrationResult surface_integral_vector(const VectorField& field,
                                          const ParametricSurface& surface, double u0, double u1,
                                          double v0, double v1, int order) {
    require_vector_function(field, "surface_integral_vector");
    return surface_integral_impl(
        [&](const linear_algebra::Vector& point, const linear_algebra::Vector& normal) {
            return linear_algebra::dot(field(point), normal);
        },
        surface, u0, u1, v0, v1, order, "surface_integral_vector");
}

TheoremVerification verify_green_theorem(const BivariateFunction& p, const BivariateFunction& q,
                                         double x0, double x1,
                                         const std::function<double(double)>& y_lower,
                                         const std::function<double(double)>& y_upper,
                                         int order, int boundary_panels) {
    require_pair(p, q, "verify_green_theorem");
    if (!y_lower || !y_upper) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "boundary functions must not be empty", "verify_green_theorem");
    }
    require_finite_bounds(x0, x1, "verify_green_theorem");
    if (!(x0 < x1)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "x0 must be strictly smaller than x1", "verify_green_theorem");
    }
    for (int i = 0; i <= 32; ++i) {
        const double x = x0 + (x1 - x0) * static_cast<double>(i) / 32.0;
        if (y_lower(x) > y_upper(x)) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "y_lower must not exceed y_upper on [x0, x1]",
                                   "verify_green_theorem");
        }
    }
    const VectorField field = [&](const linear_algebra::Vector& point) {
        return linear_algebra::Vector{p(point[0], point[1]), q(point[0], point[1])};
    };
    const ParametricCurve bottom = [&](double x) {
        return linear_algebra::Vector{x, y_lower(x)};
    };
    const ParametricCurve right = [&](double y) { return linear_algebra::Vector{x1, y}; };
    const ParametricCurve top = [&](double x) {
        return linear_algebra::Vector{x, y_upper(x)};
    };
    const ParametricCurve left = [&](double y) { return linear_algebra::Vector{x0, y}; };

    const double circulation =
        line_integral_vector(field, bottom, x0, x1, boundary_panels).value +
        line_integral_vector(field, right, y_lower(x1), y_upper(x1), boundary_panels).value +
        line_integral_vector(field, top, x1, x0, boundary_panels).value +
        line_integral_vector(field, left, y_upper(x0), y_lower(x0), boundary_panels).value;

    const MultivariateFunction integrand = [&](const linear_algebra::Vector& point) {
        const double dq_dx = partial_derivative(
                                 [&](const linear_algebra::Vector& position) {
                                     return q(position[0], position[1]);
                                 },
                                 point, 0, 1e-5)
                                 .value;
        const double dp_dy = partial_derivative(
                                 [&](const linear_algebra::Vector& position) {
                                     return p(position[0], position[1]);
                                 },
                                 point, 1, 1e-5)
                                 .value;
        return dq_dx - dp_dy;
    };
    const double region_integral = [&]() {
        const GaussLegendreRule rule = gauss_legendre_rule(order);
        double total = 0.0;
        const double x_mid = 0.5 * (x0 + x1);
        const double x_half = 0.5 * (x1 - x0);
        for (int i = 0; i < order; ++i) {
            const double x = x_mid + x_half * rule.nodes[i];
            const double lower = y_lower(x);
            const double upper = y_upper(x);
            const double y_mid = 0.5 * (lower + upper);
            const double y_half = 0.5 * (upper - lower);
            for (int j = 0; j < order; ++j) {
                const double y = y_mid + y_half * rule.nodes[j];
                total += x_half * rule.weights[i] * y_half * rule.weights[j] *
                         integrand(linear_algebra::Vector{x, y});
            }
        }
        return total;
    }();
    return make_verification(circulation, region_integral);
}

TheoremVerification verify_stokes_theorem(const VectorField& field,
                                          const ParametricSurface& surface, double u0, double u1,
                                          double v0, double v1, int order,
                                          int boundary_panels) {
    require_vector_function(field, "verify_stokes_theorem");
    if (!surface) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "surface parametrization must not be empty",
                               "verify_stokes_theorem");
    }
    require_ordered_bounds(u0, u1, "verify_stokes_theorem");
    require_ordered_bounds(v0, v1, "verify_stokes_theorem");
    const ParametricCurve bottom = [&](double u) { return surface(u, v0); };
    const ParametricCurve right = [&](double v) { return surface(u1, v); };
    const ParametricCurve top = [&](double u) { return surface(u, v1); };
    const ParametricCurve left = [&](double v) { return surface(u0, v); };

    const double circulation =
        line_integral_vector(field, bottom, u0, u1, boundary_panels).value +
        line_integral_vector(field, right, v0, v1, boundary_panels).value +
        line_integral_vector(field, top, u1, u0, boundary_panels).value +
        line_integral_vector(field, left, v1, v0, boundary_panels).value;

    const VectorField curl_field = [&](const linear_algebra::Vector& point) {
        return curl(field, point, 1e-5);
    };
    const double flux =
        surface_integral_vector(curl_field, surface, u0, u1, v0, v1, order).value;
    return make_verification(circulation, flux);
}

TheoremVerification verify_divergence_theorem(const VectorField& field, double x0, double x1,
                                              double y0, double y1, double z0, double z1,
                                              int order) {
    require_vector_function(field, "verify_divergence_theorem");
    require_finite_bounds(x0, x1, "verify_divergence_theorem");
    require_finite_bounds(y0, y1, "verify_divergence_theorem");
    require_finite_bounds(z0, z1, "verify_divergence_theorem");
    if (!(x0 < x1) || !(y0 < y1) || !(z0 < z1)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "box bounds must be strictly increasing",
                               "verify_divergence_theorem");
    }

    using linear_algebra::Vector;
    const std::array<ParametricSurface, 6> faces{
        [&](double y, double z) { return Vector{x1, y, z}; },
        [&](double z, double y) { return Vector{x0, y, z}; },
        [&](double z, double x) { return Vector{x, y1, z}; },
        [&](double x, double z) { return Vector{x, y0, z}; },
        [&](double x, double y) { return Vector{x, y, z1}; },
        [&](double y, double x) { return Vector{x, y, z0}; },
    };
    const std::array<std::array<double, 2>, 6> first_bounds{
        std::array<double, 2>{y0, y1}, std::array<double, 2>{z0, z1},
        std::array<double, 2>{z0, z1}, std::array<double, 2>{x0, x1},
        std::array<double, 2>{x0, x1}, std::array<double, 2>{y0, y1},
    };
    const std::array<std::array<double, 2>, 6> second_bounds{
        std::array<double, 2>{z0, z1}, std::array<double, 2>{y0, y1},
        std::array<double, 2>{x0, x1}, std::array<double, 2>{z0, z1},
        std::array<double, 2>{y0, y1}, std::array<double, 2>{x0, x1},
    };
    double flux = 0.0;
    for (std::size_t face = 0; face < faces.size(); ++face) {
        flux += surface_integral_vector(field, faces[face], first_bounds[face][0],
                                        first_bounds[face][1], second_bounds[face][0],
                                        second_bounds[face][1], order)
                    .value;
    }
    const MultivariateFunction divergence_integrand = [&](const Vector& point) {
        return divergence(field, point, 1e-5);
    };
    const double volume_integral =
        triple_integral(divergence_integrand, x0, x1, y0, y1, z0, z1, order);
    return make_verification(flux, volume_integral);
}

}  // namespace atlas::calculus
