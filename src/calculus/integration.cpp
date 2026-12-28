#include "atlas/calculus/integration.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "atlas/core/error.hpp"
#include "atlas/math/constants.hpp"

namespace atlas::calculus {

namespace {

void validate_integral(const Integrand& function, double a, double b, const char* context) {
    if (!function) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "integrand must not be empty", context);
    }
    if (!std::isfinite(a) || !std::isfinite(b)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "integration bounds must be finite", context);
    }
}

void validate_order(int value, const char* name, const char* context) {
    if (value <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be positive", context);
    }
}

double prepare_bounds(double& a, double& b, double& orientation, const char* context) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "integration bounds must be finite", context);
    }
    orientation = 1.0;
    if (a > b) {
        std::swap(a, b);
        orientation = -1.0;
    }
    return b - a;
}

template <typename SingleRule>
IntegrationResult composite_with_estimate(const Integrand& function, double a, double b,
                                          int n, SingleRule&& rule, const char* context) {
    validate_integral(function, a, b, context);
    validate_order(n, "n", context);
    if (a == b) {
        return {0.0, 0.0, 0, true};
    }
    double lower = a;
    double upper = b;
    double orientation = 1.0;
    prepare_bounds(lower, upper, orientation, context);
    long long evaluations = 0;
    const Integrand counted = [&](double x) {
        ++evaluations;
        return function(x);
    };
    const double coarse = rule(counted, lower, upper, n);
    const double fine = rule(counted, lower, upper, 2 * n);
    return {orientation * coarse, std::abs(coarse - fine), evaluations, true};
}

double composite_rectangle(const Integrand& function, double a, double b, int n) {
    const double h = (b - a) / static_cast<double>(n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += function(a + static_cast<double>(i) * h);
    }
    return h * sum;
}

double composite_midpoint(const Integrand& function, double a, double b, int n) {
    const double h = (b - a) / static_cast<double>(n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += function(a + (static_cast<double>(i) + 0.5) * h);
    }
    return h * sum;
}

double composite_trapezoidal(const Integrand& function, double a, double b, int n) {
    const double h = (b - a) / static_cast<double>(n);
    double sum = 0.5 * (function(a) + function(b));
    for (int i = 1; i < n; ++i) {
        sum += function(a + static_cast<double>(i) * h);
    }
    return h * sum;
}

double composite_simpson_13(const Integrand& function, double a, double b, int n) {
    if (n % 2 != 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "Simpson 1/3 rule requires an even number of intervals",
                               "simpson_13");
    }
    const double h = (b - a) / static_cast<double>(n);
    double sum = function(a) + function(b);
    for (int i = 1; i < n; ++i) {
        const double x = a + static_cast<double>(i) * h;
        sum += (i % 2 == 1 ? 4.0 : 2.0) * function(x);
    }
    return sum * h / 3.0;
}

double composite_simpson_38(const Integrand& function, double a, double b, int n) {
    if (n % 3 != 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "Simpson 3/8 rule requires a multiple of three intervals",
                               "simpson_38");
    }
    const double h = (b - a) / static_cast<double>(n);
    double sum = function(a) + function(b);
    for (int i = 1; i < n; ++i) {
        const double x = a + static_cast<double>(i) * h;
        if (i % 3 == 0) {
            sum += 2.0 * function(x);
        } else {
            sum += 3.0 * function(x);
        }
    }
    return sum * 3.0 * h / 8.0;
}

}  // namespace

GaussLegendreRule gauss_legendre_rule(int order) {
    validate_order(order, "order", "gauss_legendre_rule");
    linear_algebra::Vector nodes(order, 0.0);
    linear_algebra::Vector weights(order, 0.0);
    const int pairs = (order + 1) / 2;
    for (int i = 0; i < pairs; ++i) {
        double z =
            std::cos(math::pi<double> * (static_cast<double>(i) + 0.75) /
                     (static_cast<double>(order) + 0.5));
        double derivative = 0.0;
        for (int iteration = 0; iteration < 100; ++iteration) {
            double p_previous = 1.0;
            double p_current = z;
            if (order == 1) {
                p_current = z;
            }
            for (int degree = 2; degree <= order; ++degree) {
                const double p_next =
                    ((2.0 * degree - 1.0) * z * p_current -
                     (degree - 1.0) * p_previous) /
                    static_cast<double>(degree);
                p_previous = p_current;
                p_current = p_next;
            }
            const double p_n = (order == 1) ? z : p_current;
            const double p_n_minus_1 = (order == 1) ? 1.0 : p_previous;
            derivative = static_cast<double>(order) * (z * p_n - p_n_minus_1) / (z * z - 1.0);
            const double next = z - p_n / derivative;
            if (std::abs(next - z) <= 1e-15) {
                z = next;
                break;
            }
            z = next;
        }
        const double weight = 2.0 / ((1.0 - z * z) * derivative * derivative);
        const auto index = static_cast<std::size_t>(i);
        nodes[index] = -z;
        nodes[static_cast<std::size_t>(order - 1 - i)] = z;
        weights[index] = weight;
        weights[static_cast<std::size_t>(order - 1 - i)] = weight;
    }
    return {nodes, weights};
}

IntegrationResult rectangle_rule(const Integrand& function, double a, double b, int n) {
    return composite_with_estimate(function, a, b, n, composite_rectangle, "rectangle_rule");
}

IntegrationResult midpoint_rule(const Integrand& function, double a, double b, int n) {
    return composite_with_estimate(function, a, b, n, composite_midpoint, "midpoint_rule");
}

IntegrationResult trapezoidal_rule(const Integrand& function, double a, double b, int n) {
    return composite_with_estimate(function, a, b, n, composite_trapezoidal, "trapezoidal_rule");
}

IntegrationResult simpson_13(const Integrand& function, double a, double b, int n) {
    if (n <= 0 || n % 2 != 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "Simpson 1/3 rule requires a positive even number of intervals",
                               "simpson_13");
    }
    return composite_with_estimate(function, a, b, n, composite_simpson_13, "simpson_13");
}

IntegrationResult simpson_38(const Integrand& function, double a, double b, int n) {
    if (n <= 0 || n % 3 != 0) {
        throw core::AtlasError(
            core::ErrorCode::invalid_argument,
            "Simpson 3/8 rule requires a positive multiple of three intervals", "simpson_38");
    }
    return composite_with_estimate(function, a, b, n, composite_simpson_38, "simpson_38");
}

IntegrationResult gauss_legendre(const Integrand& function, double a, double b, int order,
                                 int panels) {
    validate_integral(function, a, b, "gauss_legendre");
    validate_order(order, "order", "gauss_legendre");
    validate_order(panels, "panels", "gauss_legendre");
    if (a == b) {
        return {0.0, 0.0, 0, true};
    }
    double lower = a;
    double upper = b;
    double orientation = 1.0;
    prepare_bounds(lower, upper, orientation, "gauss_legendre");
    const GaussLegendreRule rule = gauss_legendre_rule(order);
    long long evaluations = 0;
    const auto integrate = [&](int partition_count) {
        const double width = (upper - lower) / static_cast<double>(partition_count);
        double total = 0.0;
        for (int panel = 0; panel < partition_count; ++panel) {
            const double start = lower + static_cast<double>(panel) * width;
            const double midpoint = start + width * 0.5;
            double sum = 0.0;
            for (int node = 0; node < order; ++node) {
                const double x = midpoint + width * 0.5 * rule.nodes[node];
                ++evaluations;
                sum += rule.weights[node] * function(x);
            }
            total += width * 0.5 * sum;
        }
        return total;
    };
    const double coarse = integrate(panels);
    const double fine = integrate(2 * panels);
    return {orientation * coarse, std::abs(coarse - fine), evaluations, true};
}

IntegrationResult romberg(const Integrand& function, double a, double b, double tolerance,
                          int max_levels) {
    validate_integral(function, a, b, "romberg");
    if (!std::isfinite(tolerance) || tolerance <= 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "tolerance must be finite and positive", "romberg");
    }
    validate_order(max_levels, "max_levels", "romberg");
    if (a == b) {
        return {0.0, 0.0, 0, true};
    }
    double lower = a;
    double upper = b;
    double orientation = 1.0;
    prepare_bounds(lower, upper, orientation, "romberg");

    long long evaluations = 0;
    const Integrand counted = [&](double x) {
        ++evaluations;
        return function(x);
    };
    const auto size = static_cast<std::size_t>(max_levels + 1);
    std::vector<std::vector<double>> table(size, std::vector<double>(size, 0.0));
    double h = upper - lower;
    table[0][0] = 0.5 * h * (counted(lower) + counted(upper));

    double value = table[0][0];
    double error = std::numeric_limits<double>::infinity();
    bool converged = false;
    for (int level = 1; level <= max_levels; ++level) {
        h *= 0.5;
        const int new_points = 1 << (level - 1);
        double sum = 0.0;
        for (int k = 1; k <= new_points; ++k) {
            sum += counted(lower + (2.0 * static_cast<double>(k) - 1.0) * h);
        }
        const auto row = static_cast<std::size_t>(level);
        table[row][0] = 0.5 * table[row - 1][0] + h * sum;
        double factor = 4.0;
        for (int col = 1; col <= level; ++col) {
            const auto c = static_cast<std::size_t>(col);
            table[row][c] =
                (factor * table[row][c - 1] - table[row - 1][c - 1]) / (factor - 1.0);
            factor *= 4.0;
        }
        value = table[row][row];
        error = std::abs(value - table[row - 1][row - 1]);
        if (error <= tolerance * std::max(1.0, std::abs(value))) {
            converged = true;
            break;
        }
    }
    return {orientation * value, error, evaluations, converged};
}

IntegrationResult adaptive_simpson(const Integrand& function, double a, double b,
                                   double tolerance, int max_depth) {
    validate_integral(function, a, b, "adaptive_simpson");
    if (!std::isfinite(tolerance) || tolerance <= 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "tolerance must be finite and positive", "adaptive_simpson");
    }
    if (max_depth < 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "max_depth must be non-negative", "adaptive_simpson");
    }
    if (a == b) {
        return {0.0, 0.0, 0, true};
    }
    double lower = a;
    double upper = b;
    double orientation = 1.0;
    prepare_bounds(lower, upper, orientation, "adaptive_simpson");

    long long evaluations = 0;
    bool exhausted = false;
    const Integrand counted = [&](double x) {
        ++evaluations;
        return function(x);
    };

    const auto simpson_panel = [](double left, double right, double f_left, double f_mid,
                                  double f_right) {
        return (right - left) * (f_left + 4.0 * f_mid + f_right) / 6.0;
    };

    const auto recurse = [&](auto&& self, double left, double right, double f_left,
                             double f_mid, double f_right, double whole, double local_tolerance,
                             int depth) -> double {
        const double mid = 0.5 * (left + right);
        const double left_mid = 0.5 * (left + mid);
        const double right_mid = 0.5 * (mid + right);
        const double f_left_mid = counted(left_mid);
        const double f_right_mid = counted(right_mid);
        const double left_panel =
            simpson_panel(left, mid, f_left, f_left_mid, f_mid);
        const double right_panel =
            simpson_panel(mid, right, f_mid, f_right_mid, f_right);
        const double refined = left_panel + right_panel;
        if (depth >= max_depth) {
            exhausted = true;
            return refined;
        }
        if (std::abs(refined - whole) <= 15.0 * local_tolerance) {
            return refined + (refined - whole) / 15.0;
        }
        return self(self, left, mid, f_left, f_left_mid, f_mid, left_panel,
                    local_tolerance * 0.5, depth + 1) +
               self(self, mid, right, f_mid, f_right_mid, f_right, right_panel,
                    local_tolerance * 0.5, depth + 1);
    };

    const double midpoint = 0.5 * (lower + upper);
    const double f_left = counted(lower);
    const double f_mid = counted(midpoint);
    const double f_right = counted(upper);
    const double whole = simpson_panel(lower, upper, f_left, f_mid, f_right);
    const double value = recurse(recurse, lower, upper, f_left, f_mid, f_right, whole,
                                 tolerance, 0);

    const GaussLegendreRule rule = gauss_legendre_rule(10);
    double reference = 0.0;
    const double half_width = (upper - lower) * 0.5;
    const double center = (lower + upper) * 0.5;
    for (int i = 0; i < 10; ++i) {
        ++evaluations;
        reference += rule.weights[i] * function(center + half_width * rule.nodes[i]);
    }
    reference *= half_width;
    const double error = std::abs(orientation * value - orientation * reference);
    return {orientation * value, error, evaluations, !exhausted};
}

IntegrationResult monte_carlo(const Integrand& function, double a, double b, long long samples,
                              std::uint64_t seed) {
    validate_integral(function, a, b, "monte_carlo");
    if (samples <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "samples must be positive", "monte_carlo");
    }
    if (a == b) {
        return {0.0, 0.0, 0, true};
    }
    double lower = a;
    double upper = b;
    double orientation = 1.0;
    prepare_bounds(lower, upper, orientation, "monte_carlo");
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> distribution(lower, upper);
    double mean = 0.0;
    double sum_squared_deviations = 0.0;
    for (long long i = 1; i <= samples; ++i) {
        const double x = distribution(generator);
        const double value = function(x);
        const double delta = value - mean;
        mean += delta / static_cast<double>(i);
        sum_squared_deviations += delta * (value - mean);
    }
    const double width = upper - lower;
    const double estimate = width * mean;
    double error = std::numeric_limits<double>::infinity();
    if (samples > 1) {
        const double variance = sum_squared_deviations / static_cast<double>(samples - 1);
        error = width * std::sqrt(variance / static_cast<double>(samples));
    }
    return {orientation * estimate, error, samples, true};
}

}  // namespace atlas::calculus
