#include "atlas/numerical_methods/roots.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "atlas/core/error.hpp"

namespace atlas::numerical_methods {

namespace {

void require_function(const ScalarFunction& function, const char* context) {
    if (!function) {
        throw core::AtlasError(core::ErrorCode::invalid_argument, "function must not be empty",
                               context);
    }
}

void require_finite(double value, const char* name, const char* context) {
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be finite", context);
    }
}

void require_parameters(double tolerance, int max_iterations, const char* context) {
    if (!(tolerance > 0.0) || !std::isfinite(tolerance)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "tolerance must be finite and positive", context);
    }
    if (max_iterations <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "max iterations must be positive", context);
    }
}

double evaluate(const ScalarFunction& function, double x, const char* context) {
    const double value = function(x);
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::numerical_error,
                               "iteration function produced a non-finite value", context);
    }
    return value;
}

bool sign_differs(double lhs, double rhs) noexcept {
    return std::signbit(lhs) != std::signbit(rhs);
}

RootResult bracket_root(const ScalarFunction& function, double a, double b, double tolerance,
                        int max_iterations, const char* context) {
    require_function(function, context);
    require_finite(a, "a", context);
    require_finite(b, "b", context);
    require_parameters(tolerance, max_iterations, context);
    if (a == b) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "bracket endpoints must be distinct", context);
    }
    if (a > b) {
        std::swap(a, b);
    }
    double fa = evaluate(function, a, context);
    double fb = evaluate(function, b, context);
    if (fa == 0.0) {
        return {a, 0.0, 0, true};
    }
    if (fb == 0.0) {
        return {b, 0.0, 0, true};
    }
    if (!sign_differs(fa, fb)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "function values at bracket endpoints must have opposite signs",
                               context);
    }
    return {a, std::abs(fa), 0, false};
}

}  // namespace

RootResult bisection(const ScalarFunction& function, double a, double b, double tolerance,
                     int max_iterations) {
    const RootResult initial = bracket_root(function, a, b, tolerance, max_iterations, "bisection");
    if (initial.converged) {
        return initial;
    }
    double fa = evaluate(function, a, "bisection");
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const double midpoint = a + 0.5 * (b - a);
        const double fm = evaluate(function, midpoint, "bisection");
        if (fm == 0.0 || 0.5 * (b - a) <= tolerance) {
            return {midpoint, std::abs(fm), iteration, true};
        }
        if (sign_differs(fa, fm)) {
            b = midpoint;
        } else {
            a = midpoint;
            fa = fm;
        }
        if (b - a <= tolerance) {
            const double root = 0.5 * (a + b);
            return {root, std::abs(evaluate(function, root, "bisection")), iteration, true};
        }
    }
    const double root = 0.5 * (a + b);
    return {root, std::abs(evaluate(function, root, "bisection")), max_iterations, false};
}

RootResult false_position(const ScalarFunction& function, double a, double b, double tolerance,
                          int max_iterations) {
    const RootResult initial =
        bracket_root(function, a, b, tolerance, max_iterations, "false_position");
    if (initial.converged) {
        return initial;
    }
    double fa = evaluate(function, a, "false_position");
    double fb = evaluate(function, b, "false_position");
    double previous = a;
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const double denominator = fb - fa;
        if (denominator == 0.0) {
            return {previous, std::abs(evaluate(function, previous, "false_position")),
                    iteration - 1, false};
        }
        double candidate = b - fb * (b - a) / denominator;
        if (!std::isfinite(candidate)) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "false-position update produced a non-finite value",
                                   "false_position");
        }
        if (candidate <= a || candidate >= b) {
            candidate = 0.5 * (a + b);
        }
        const double fc = evaluate(function, candidate, "false_position");
        if (fc == 0.0 || std::abs(fc) <= tolerance || std::abs(candidate - previous) <= tolerance ||
            b - a <= tolerance) {
            return {candidate, std::abs(fc), iteration, true};
        }
        if (sign_differs(fa, fc)) {
            b = candidate;
            fb = fc;
        } else {
            a = candidate;
            fa = fc;
        }
        previous = candidate;
    }
    const double root = 0.5 * (a + b);
    return {root, std::abs(evaluate(function, root, "false_position")), max_iterations, false};
}

RootResult secant(const ScalarFunction& function, double x0, double x1, double tolerance,
                  int max_iterations) {
    require_function(function, "secant");
    require_finite(x0, "x0", "secant");
    require_finite(x1, "x1", "secant");
    require_parameters(tolerance, max_iterations, "secant");
    if (x0 == x1) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "secant initial points must be distinct", "secant");
    }
    double f0 = evaluate(function, x0, "secant");
    double f1 = evaluate(function, x1, "secant");
    if (f0 == 0.0) {
        return {x0, 0.0, 0, true};
    }
    if (f1 == 0.0) {
        return {x1, 0.0, 0, true};
    }
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const double denominator = f1 - f0;
        if (denominator == 0.0 || !std::isfinite(denominator)) {
            return {x1, std::abs(f1), iteration - 1, false};
        }
        const double next = x1 - f1 * (x1 - x0) / denominator;
        if (!std::isfinite(next)) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "secant update produced a non-finite value", "secant");
        }
        const double fnext = evaluate(function, next, "secant");
        if (fnext == 0.0 || std::abs(next - x1) <= tolerance || std::abs(fnext) <= tolerance) {
            return {next, std::abs(fnext), iteration, true};
        }
        x0 = x1;
        f0 = f1;
        x1 = next;
        f1 = fnext;
    }
    return {x1, std::abs(f1), max_iterations, false};
}

RootResult newton(const ScalarFunction& function, const ScalarFunction& derivative, double x0,
                  double tolerance, int max_iterations) {
    require_function(function, "newton");
    require_function(derivative, "newton");
    require_finite(x0, "x0", "newton");
    require_parameters(tolerance, max_iterations, "newton");
    double x = x0;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        const double fx = evaluate(function, x, "newton");
        if (fx == 0.0 || std::abs(fx) <= tolerance) {
            return {x, std::abs(fx), iteration, true};
        }
        const double dfx = evaluate(derivative, x, "newton");
        if (std::abs(dfx) <= 1e-15) {
            return {x, std::abs(fx), iteration, false};
        }
        const double next = x - fx / dfx;
        if (!std::isfinite(next)) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "Newton update produced a non-finite value", "newton");
        }
        const double fnext = evaluate(function, next, "newton");
        if (fnext == 0.0 || std::abs(next - x) <= tolerance || std::abs(fnext) <= tolerance) {
            return {next, std::abs(fnext), iteration + 1, true};
        }
        x = next;
    }
    const double residual = std::abs(evaluate(function, x, "newton"));
    return {x, residual, max_iterations, false};
}

RootResult newton_finite_difference(const ScalarFunction& function, double x0, double tolerance,
                                    int max_iterations) {
    require_function(function, "newton_finite_difference");
    require_finite(x0, "x0", "newton_finite_difference");
    require_parameters(tolerance, max_iterations, "newton_finite_difference");
    const ScalarFunction derivative = [&](double x) {
        const double step = 1e-6 * std::max(1.0, std::abs(x));
        return (function(x + step) - function(x - step)) / (2.0 * step);
    };
    return newton(function, derivative, x0, tolerance, max_iterations);
}

RootResult fixed_point(const ScalarFunction& iteration, double x0, double tolerance,
                       int max_iterations) {
    require_function(iteration, "fixed_point");
    require_finite(x0, "x0", "fixed_point");
    require_parameters(tolerance, max_iterations, "fixed_point");
    double x = x0;
    for (int iter = 1; iter <= max_iterations; ++iter) {
        const double next = evaluate(iteration, x, "fixed_point");
        if (std::abs(next - x) <= tolerance) {
            return {next, std::abs(next - x), iter, true};
        }
        x = next;
    }
    return {x, std::abs(evaluate(iteration, x, "fixed_point") - x), max_iterations, false};
}

}  // namespace atlas::numerical_methods
