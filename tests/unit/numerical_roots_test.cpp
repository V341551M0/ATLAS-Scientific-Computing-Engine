#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/numerical_methods/roots.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::numerical_methods::RootResult;

double quadratic(double x) { return x * x - 2.0; }
double quadratic_derivative(double x) { return 2.0 * x; }

TEST(Roots, BisectionAndFalsePositionFindRoots) {
    const RootResult bisected = atlas::numerical_methods::bisection(quadratic, 0.0, 2.0, 1e-12);
    EXPECT_TRUE(bisected.converged);
    EXPECT_NEAR(bisected.root, std::sqrt(2.0), 1e-11);
    EXPECT_LT(bisected.residual, 1e-11);
    EXPECT_GT(bisected.iterations, 0);
    EXPECT_LT(bisected.iterations, 60);

    const RootResult positioned =
        atlas::numerical_methods::false_position(quadratic, 0.0, 2.0, 1e-12, 200);
    EXPECT_TRUE(positioned.converged);
    EXPECT_NEAR(positioned.root, std::sqrt(2.0), 1e-10);
    EXPECT_LT(positioned.residual, 1e-10);

    const RootResult cosine = atlas::numerical_methods::bisection(
        [](double x) { return std::cos(x); }, 1.0, 2.0, 1e-12);
    EXPECT_TRUE(cosine.converged);
    EXPECT_NEAR(cosine.root, std::acos(-1.0) / 2.0, 1e-11);
}

TEST(Roots, SecantAndNewtonConvergeRapidly) {
    const RootResult secant =
        atlas::numerical_methods::secant(quadratic, 1.0, 2.0, 1e-12, 100);
    EXPECT_TRUE(secant.converged);
    EXPECT_NEAR(secant.root, std::sqrt(2.0), 1e-10);

    const RootResult newton =
        atlas::numerical_methods::newton(quadratic, quadratic_derivative, 1.5, 1e-12, 50);
    EXPECT_TRUE(newton.converged);
    EXPECT_NEAR(newton.root, std::sqrt(2.0), 1e-12);
    EXPECT_LE(newton.iterations, 6);

    const RootResult numerical_newton =
        atlas::numerical_methods::newton_finite_difference(quadratic, 1.5, 1e-10, 50);
    EXPECT_TRUE(numerical_newton.converged);
    EXPECT_NEAR(numerical_newton.root, std::sqrt(2.0), 1e-9);

    const RootResult cosine_newton = atlas::numerical_methods::newton(
        [](double x) { return std::cos(x); }, [](double x) { return -std::sin(x); }, 1.0, 1e-12,
        50);
    EXPECT_TRUE(cosine_newton.converged);
    EXPECT_NEAR(cosine_newton.root, std::acos(-1.0) / 2.0, 1e-12);
}

TEST(Roots, FixedPointIterationFindsAttractiveFixedPoint) {
    const RootResult result = atlas::numerical_methods::fixed_point(
        [](double x) { return std::cos(x); }, 0.5, 1e-12, 200);
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(result.root, 0.7390851332151607, 1e-10);
    EXPECT_LT(result.residual, 1e-11);
}

TEST(Roots, ReportsNonConvergenceAndEndpoints) {
    const RootResult endpoint = atlas::numerical_methods::bisection(quadratic, 0.0, 2.0, 1e-12);
    EXPECT_TRUE(endpoint.converged);
    const RootResult exact_endpoint =
        atlas::numerical_methods::bisection([](double x) { return x - 1.0; }, 1.0, 2.0);
    EXPECT_TRUE(exact_endpoint.converged);
    EXPECT_EQ(exact_endpoint.iterations, 0);
    EXPECT_DOUBLE_EQ(exact_endpoint.root, 1.0);

    const RootResult limited =
        atlas::numerical_methods::bisection(quadratic, 0.0, 2.0, 1e-12, 2);
    EXPECT_FALSE(limited.converged);
    EXPECT_EQ(limited.iterations, 2);
    EXPECT_GT(limited.residual, 1e-3);

    const RootResult flat_derivative =
        atlas::numerical_methods::newton([](double) { return 1.0; }, [](double) { return 0.0; },
                                         1.0, 1e-12, 10);
    EXPECT_FALSE(flat_derivative.converged);
}

TEST(Roots, ValidatesInputs) {
    const auto valid = [](double x) { return x; };
    EXPECT_THROW(atlas::numerical_methods::bisection(nullptr, 0.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::bisection(valid, 1.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::bisection(valid, 1.0, 2.0), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::bisection(valid, 0.0, 1.0, 0.0), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::bisection(valid, 0.0, 1.0, 1e-6, 0), AtlasError);
    EXPECT_THROW(
        atlas::numerical_methods::bisection(valid, std::numeric_limits<double>::quiet_NaN(), 1.0),
        AtlasError);
    EXPECT_THROW(
        atlas::numerical_methods::secant([](double x) { return x + 1.0; }, 1.0, 1.0, 1e-12, 10),
        AtlasError);
    EXPECT_THROW(
        atlas::numerical_methods::newton(
            [](double) { return std::numeric_limits<double>::quiet_NaN(); },
            [](double) { return 1.0; }, 0.0, 1e-12, 10),
        AtlasError);
    EXPECT_THROW(atlas::numerical_methods::fixed_point(nullptr, 1.0), AtlasError);
}

}  // namespace
