#pragma once

#include <cstdint>

#include <functional>

#include "atlas/linear_algebra/vector.hpp"

namespace atlas::calculus {

using Integrand = std::function<double(double)>;

struct IntegrationResult {
    double value{0.0};
    double error_estimate{0.0};
    long long evaluations{0};
    bool converged{true};
};

struct GaussLegendreRule {
    linear_algebra::Vector nodes;
    linear_algebra::Vector weights;
};

GaussLegendreRule gauss_legendre_rule(int order);

IntegrationResult rectangle_rule(const Integrand& function, double a, double b, int n);
IntegrationResult midpoint_rule(const Integrand& function, double a, double b, int n);
IntegrationResult trapezoidal_rule(const Integrand& function, double a, double b, int n);
IntegrationResult simpson_13(const Integrand& function, double a, double b, int n);
IntegrationResult simpson_38(const Integrand& function, double a, double b, int n);
IntegrationResult gauss_legendre(const Integrand& function, double a, double b, int order = 5,
                                 int panels = 1);
IntegrationResult romberg(const Integrand& function, double a, double b,
                          double tolerance = 1e-10, int max_levels = 15);
IntegrationResult adaptive_simpson(const Integrand& function, double a, double b,
                                   double tolerance = 1e-10, int max_depth = 20);
IntegrationResult monte_carlo(const Integrand& function, double a, double b,
                              long long samples = 100000, std::uint64_t seed = 12345);

}  // namespace atlas::calculus
