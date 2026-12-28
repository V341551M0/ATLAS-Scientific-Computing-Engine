#include <gtest/gtest.h>

#include <cmath>

#include "atlas/calculus/differentiation.hpp"
#include "atlas/core/error.hpp"

using namespace atlas::calculus;
using atlas::linear_algebra::Matrix;
using atlas::linear_algebra::Vector;

TEST(Differentiation, ComputesForwardBackwardAndCentralDifferences) {
    const ScalarFunction f = [](double x) { return std::sin(x); };
    const double x = 0.7;
    const double expected = std::cos(x);

    const auto forward = derivative(f, x, 1e-6, DifferenceFormula::forward);
    const auto backward = derivative(f, x, 1e-6, DifferenceFormula::backward);
    const auto central = derivative(f, x, 1e-5, DifferenceFormula::central);

    EXPECT_NEAR(forward.value, expected, 1e-5);
    EXPECT_NEAR(backward.value, expected, 1e-5);
    EXPECT_NEAR(central.value, expected, 1e-9);
    EXPECT_GT(forward.error_estimate, 0.0);
    EXPECT_GT(central.error_estimate, 0.0);
    EXPECT_THROW((void)derivative(f, x, 0.0), atlas::core::AtlasError);
    EXPECT_THROW((void)derivative(f, x, -1.0), atlas::core::AtlasError);
}

TEST(Differentiation, ComputesSecondAndHigherDerivatives) {
    const ScalarFunction polynomial = [](double x) { return std::pow(x, 4); };
    const double x = 1.5;
    EXPECT_NEAR(second_derivative(polynomial, x, 1e-3).value, 12.0 * x * x, 1e-5);
    EXPECT_NEAR(higher_derivative(polynomial, x, 3, 1e-2).value, 24.0 * x, 1e-4);
    EXPECT_NEAR(higher_derivative(polynomial, x, 4, 1e-1).value, 24.0, 1e-4);
    EXPECT_DOUBLE_EQ(higher_derivative(polynomial, x, 0).value, std::pow(x, 4));
    EXPECT_THROW((void)higher_derivative(polynomial, x, -1), atlas::core::AtlasError);
    EXPECT_THROW((void)second_derivative(polynomial, x, 0.0), atlas::core::AtlasError);
}

TEST(Differentiation, GeneratesFiniteDifferenceWeights) {
    const std::vector<double> nodes{-1.0, 0.0, 1.0};
    const auto first = finite_difference_weights(nodes, 0.0, 1);
    ASSERT_EQ(first.size(), 3U);
    EXPECT_NEAR(first[0], -0.5, 1e-12);
    EXPECT_NEAR(first[1], 0.0, 1e-12);
    EXPECT_NEAR(first[2], 0.5, 1e-12);

    const auto second = finite_difference_weights(nodes, 0.0, 2);
    EXPECT_NEAR(second[0], 1.0, 1e-12);
    EXPECT_NEAR(second[1], -2.0, 1e-12);
    EXPECT_NEAR(second[2], 1.0, 1e-12);

    EXPECT_THROW((void)finite_difference_weights(nodes, 0.0, 3), atlas::core::AtlasError);
    EXPECT_THROW((void)finite_difference_weights({0.0, 0.0, 1.0}, 0.0, 1),
                 atlas::core::AtlasError);
    EXPECT_THROW((void)finite_difference_weights(nodes, 0.0, -1), atlas::core::AtlasError);
}

TEST(Differentiation, ComputesPartialDerivativesAndGradient) {
    const MultivariateFunction f = [](const Vector& p) {
        return p[0] * p[0] * p[1] + std::sin(p[1]);
    };
    const Vector point{2.0, 0.5};
    const auto partial = partial_derivative(f, point, 0, 1e-5);
    EXPECT_NEAR(partial.value, 2.0, 1e-6);
    EXPECT_NEAR(partial_derivative(f, point, 1).value,
                point[0] * point[0] + std::cos(point[1]), 1e-6);
    const Vector g = gradient(f, point);
    EXPECT_NEAR(g[0], 2.0, 1e-6);
    EXPECT_NEAR(g[1], 4.0 + std::cos(0.5), 1e-6);
    EXPECT_THROW((void)partial_derivative(f, point, 2), atlas::core::AtlasError);
}

TEST(Differentiation, ComputesJacobian) {
    const VectorFunction f = [](const Vector& x) {
        return Vector{x[0] * x[1], x[0] + x[1] * x[1]};
    };
    const Vector point{2.0, 3.0};
    const Matrix j = jacobian(f, point, 1e-6);
    EXPECT_NEAR(j(0, 0), 3.0, 1e-6);
    EXPECT_NEAR(j(0, 1), 2.0, 1e-6);
    EXPECT_NEAR(j(1, 0), 1.0, 1e-6);
    EXPECT_NEAR(j(1, 1), 6.0, 1e-6);
}

TEST(Differentiation, ComputesHessian) {
    const MultivariateFunction f = [](const Vector& x) {
        return x[0] * x[0] * x[0] + 2.0 * x[0] * x[1] + 3.0 * x[1] * x[1] + std::sin(x[0]);
    };
    const Vector point{0.5, -1.0};
    const Matrix h = hessian(f, point, 1e-3);
    EXPECT_NEAR(h(0, 0), 6.0 * point[0] - std::sin(point[0]), 1e-4);
    EXPECT_NEAR(h(0, 1), 2.0, 1e-4);
    EXPECT_NEAR(h(1, 0), 2.0, 1e-4);
    EXPECT_NEAR(h(1, 1), 6.0, 1e-4);
    EXPECT_DOUBLE_EQ(h(0, 1), h(1, 0));
}
