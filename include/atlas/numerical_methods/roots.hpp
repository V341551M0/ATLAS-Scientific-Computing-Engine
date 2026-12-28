#pragma once

#include <functional>

namespace atlas::numerical_methods {

using ScalarFunction = std::function<double(double)>;

struct RootResult {
    double root{0.0};
    double residual{0.0};
    int iterations{0};
    bool converged{false};
};

RootResult bisection(const ScalarFunction& function, double a, double b,
                     double tolerance = 1e-12, int max_iterations = 200);
RootResult false_position(const ScalarFunction& function, double a, double b,
                          double tolerance = 1e-12, int max_iterations = 200);
RootResult secant(const ScalarFunction& function, double x0, double x1,
                  double tolerance = 1e-12, int max_iterations = 200);
RootResult newton(const ScalarFunction& function, const ScalarFunction& derivative, double x0,
                  double tolerance = 1e-12, int max_iterations = 100);
RootResult newton_finite_difference(const ScalarFunction& function, double x0,
                                    double tolerance = 1e-12, int max_iterations = 100);
RootResult fixed_point(const ScalarFunction& iteration, double x0, double tolerance = 1e-12,
                       int max_iterations = 500);

}  // namespace atlas::numerical_methods
