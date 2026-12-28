#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/optimization/optimization.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::linear_algebra::Matrix;
using atlas::linear_algebra::Vector;

double quadratic(const Vector& point) {
    return (point[0] - 1.0) * (point[0] - 1.0) +
           2.0 * (point[1] + 2.0) * (point[1] + 2.0);
}

Vector quadratic_gradient(const Vector& point) {
    return Vector{2.0 * (point[0] - 1.0), 4.0 * (point[1] + 2.0)};
}

Matrix quadratic_hessian(const Vector&) { return Matrix{{2.0, 0.0}, {0.0, 4.0}}; }

TEST(Optimization, BacktrackingLineSearchFindsSufficientDecrease) {
    const auto objective = [](const Vector& point) {
        const double difference = point[0] - 2.0;
        return difference * difference;
    };
    const Vector point{0.0};
    const Vector direction{1.0};
    const auto result = atlas::optimization::backtracking_line_search(
        objective, point, direction, -4.0, 10.0, 1e-4, 0.5, 50);
    EXPECT_DOUBLE_EQ(result.step, 2.5);
    EXPECT_DOUBLE_EQ(result.value, 0.25);
    EXPECT_EQ(result.evaluations, 3);
    EXPECT_THROW(atlas::optimization::backtracking_line_search(
                     objective, point, direction, 4.0, 1.0, 1e-4, 0.5, 10),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::backtracking_line_search(
                     objective, point, Vector{1.0, 2.0}, -4.0, 1.0, 1e-4, 0.5, 10),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::backtracking_line_search(
                     objective, point, direction, -4.0, 0.0, 1e-4, 0.5, 10),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::backtracking_line_search(
                     objective, point, direction, -4.0, 1.0, 1.0, 0.5, 10),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::backtracking_line_search(
                     objective, point, direction, -4.0, 1.0, 1e-4, 0.5, 0),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::backtracking_line_search(
                     nullptr, point, direction, -4.0),
                 AtlasError);
}

TEST(Optimization, GradientDescentMethodsMinimizeQuadratic) {
    const Vector initial{0.0, 0.0};
    const auto fixed = atlas::optimization::gradient_descent(
        quadratic, quadratic_gradient, initial, 0.1, 1e-8, 5000);
    EXPECT_TRUE(fixed.converged);
    EXPECT_NEAR(fixed.point[0], 1.0, 1e-6);
    EXPECT_NEAR(fixed.point[1], -2.0, 1e-6);
    EXPECT_NEAR(fixed.value, 0.0, 1e-12);
    EXPECT_LE(fixed.gradient.l2_norm(), 1e-8);

    const auto backtracking = atlas::optimization::gradient_descent_backtracking(
        quadratic, quadratic_gradient, initial, 1e-8, 500);
    EXPECT_TRUE(backtracking.converged);
    EXPECT_NEAR(backtracking.point[0], 1.0, 1e-7);
    EXPECT_NEAR(backtracking.point[1], -2.0, 1e-7);
    EXPECT_LT(backtracking.value, 1e-12);
    EXPECT_GT(backtracking.evaluations, 0);
}

TEST(Optimization, NewtonMethodConvergesQuadratically) {
    const auto result = atlas::optimization::newton_method(
        quadratic, quadratic_gradient, quadratic_hessian, Vector{0.0, 0.0}, 1e-10, 20);
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(result.point[0], 1.0, 1e-12);
    EXPECT_NEAR(result.point[1], -2.0, 1e-12);
    EXPECT_LE(result.iterations, 2);
    EXPECT_LT(result.value, 1e-20);

    const auto rosenbrock = [](const Vector& point) {
        const double first = 1.0 - point[0];
        const double second = point[1] - point[0] * point[0];
        return first * first + 100.0 * second * second;
    };
    const auto rosenbrock_gradient = [](const Vector& point) {
        const double first = 1.0 - point[0];
        const double second = point[1] - point[0] * point[0];
        return Vector{-2.0 * first - 400.0 * point[0] * second, 200.0 * second};
    };
    const auto rosenbrock_hessian = [](const Vector& point) {
        return Matrix{{2.0 - 400.0 * point[1] + 1200.0 * point[0] * point[0],
                       -400.0 * point[0]},
                      {-400.0 * point[0], 200.0}};
    };
    const auto rosenbrock_result = atlas::optimization::newton_method(
        rosenbrock, rosenbrock_gradient, rosenbrock_hessian, Vector{-1.2, 1.0}, 1e-8, 100);
    EXPECT_TRUE(rosenbrock_result.converged);
    EXPECT_NEAR(rosenbrock_result.point[0], 1.0, 1e-5);
    EXPECT_NEAR(rosenbrock_result.point[1], 1.0, 1e-5);
    EXPECT_LT(rosenbrock_result.value, 1e-8);
}

TEST(Optimization, BfgsMinimizesRosenbrockFunction) {
    const auto rosenbrock = [](const Vector& point) {
        const double first = 1.0 - point[0];
        const double second = point[1] - point[0] * point[0];
        return first * first + 100.0 * second * second;
    };
    const auto rosenbrock_gradient = [](const Vector& point) {
        const double first = 1.0 - point[0];
        const double second = point[1] - point[0] * point[0];
        return Vector{-2.0 * first - 400.0 * point[0] * second, 200.0 * second};
    };
    const auto result = atlas::optimization::bfgs(rosenbrock, rosenbrock_gradient,
                                                  Vector{-1.2, 1.0}, 1e-6, 1000);
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(result.point[0], 1.0, 1e-5);
    EXPECT_NEAR(result.point[1], 1.0, 1e-5);
    EXPECT_LT(result.value, 1e-10);
    EXPECT_LE(result.gradient.l2_norm(), 1e-6);
}

TEST(Optimization, GoldenSectionSearchMinimizesScalarFunction) {
    const auto function = [](double x) {
        const double difference = x - 2.0;
        return difference * difference + 1.0;
    };
    const auto result = atlas::optimization::golden_section_search(function, 0.0, 5.0, 1e-10);
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(result.point, 2.0, 1e-7);
    EXPECT_NEAR(result.value, 1.0, 1e-12);
    EXPECT_GT(result.iterations, 0);
    const auto limited = atlas::optimization::golden_section_search(function, 0.0, 5.0, 1e-10, 2);
    EXPECT_FALSE(limited.converged);
    EXPECT_EQ(limited.iterations, 2);
}

TEST(Optimization, ValidatesInputs) {
    const Vector initial{0.0, 0.0};
    EXPECT_THROW(atlas::optimization::gradient_descent(nullptr, quadratic_gradient, initial, 0.1),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::gradient_descent(quadratic, nullptr, initial, 0.1),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::gradient_descent(quadratic, quadratic_gradient, Vector{},
                                                       0.1),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::gradient_descent(quadratic, quadratic_gradient, initial,
                                                       0.0),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::gradient_descent(quadratic, quadratic_gradient, initial, 0.1,
                                                       0.0),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::gradient_descent(quadratic, quadratic_gradient, initial, 0.1,
                                                       1e-8, 0),
                 AtlasError);
    const auto dimension_mismatch = [](const Vector&) { return Vector{1.0}; };
    EXPECT_THROW(atlas::optimization::gradient_descent(quadratic, dimension_mismatch, initial,
                                                       0.1, 1e-8, 10),
                 AtlasError);
    const auto non_finite = [](const Vector&) {
        return std::numeric_limits<double>::quiet_NaN();
    };
    EXPECT_THROW(atlas::optimization::gradient_descent(non_finite, quadratic_gradient, initial,
                                                       0.1, 1e-8, 10),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::newton_method(quadratic, quadratic_gradient, nullptr,
                                                    initial),
                 AtlasError);
    const auto wrong_hessian = [](const Vector&) { return Matrix{{1.0}}; };
    EXPECT_THROW(atlas::optimization::newton_method(quadratic, quadratic_gradient, wrong_hessian,
                                                    initial),
                 AtlasError);
    EXPECT_THROW(atlas::optimization::bfgs(quadratic, quadratic_gradient, initial, 0.0), AtlasError);
    EXPECT_THROW(atlas::optimization::golden_section_search(nullptr, 0.0, 1.0), AtlasError);
    const auto scalar = [](double x) { return x * x; };
    EXPECT_THROW(atlas::optimization::golden_section_search(scalar, 1.0, 1.0), AtlasError);
}

}  // namespace
