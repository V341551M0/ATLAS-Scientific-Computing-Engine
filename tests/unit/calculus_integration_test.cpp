#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atlas/calculus/integration.hpp"
#include "atlas/core/error.hpp"
#include "atlas/math/constants.hpp"

using namespace atlas::calculus;

namespace {
double square(double x) { return x * x; }
double cube(double x) { return x * x * x; }
}  // namespace

TEST(Integration, ComputesNewtonCotesRules) {
    const auto rect = rectangle_rule(square, 0.0, 3.0, 2000);
    EXPECT_NEAR(rect.value, 9.0, 0.01);
    EXPECT_LT(rect.error_estimate, 0.02);
    EXPECT_GT(rect.evaluations, 0);

    const auto mid = midpoint_rule(square, 0.0, 3.0, 200);
    EXPECT_NEAR(mid.value, 9.0, 1e-3);
    const auto trap = trapezoidal_rule(square, 0.0, 3.0, 200);
    EXPECT_NEAR(trap.value, 9.0, 1e-3);
    const auto s13 = simpson_13(square, 0.0, 3.0, 20);
    EXPECT_NEAR(s13.value, 9.0, 1e-10);
    const auto s38 = simpson_38(square, 0.0, 3.0, 30);
    EXPECT_NEAR(s38.value, 9.0, 1e-10);
}

TEST(Integration, SimpsonRulesAreExactForCubics) {
    EXPECT_NEAR(simpson_13(cube, 0.0, 2.0, 2).value, 4.0, 1e-12);
    const auto s38 = simpson_38(cube, 0.0, 2.0, 3);
    EXPECT_NEAR(s38.value, 4.0, 1e-3);
}

TEST(Integration, HandlesReversedAndEmptyIntervals) {
    const double expected = 9.0;
    EXPECT_NEAR(trapezoidal_rule(square, 3.0, 0.0, 100).value, -expected, 1e-2);
    EXPECT_DOUBLE_EQ(midpoint_rule(square, 2.0, 2.0, 10).value, 0.0);
    EXPECT_EQ(midpoint_rule(square, 2.0, 2.0, 10).evaluations, 0);
}

TEST(Integration, ValidatesInputs) {
    EXPECT_THROW((void)simpson_13(square, 0.0, 1.0, 3), atlas::core::AtlasError);
    EXPECT_THROW((void)simpson_38(square, 0.0, 1.0, 4), atlas::core::AtlasError);
    EXPECT_THROW((void)trapezoidal_rule(square, 0.0, 1.0, 0), atlas::core::AtlasError);
    EXPECT_THROW((void)trapezoidal_rule(nullptr, 0.0, 1.0, 10), atlas::core::AtlasError);
    EXPECT_THROW((void)trapezoidal_rule(square, 0.0, std::numeric_limits<double>::infinity(), 10),
                 atlas::core::AtlasError);
}

TEST(Integration, GeneratesGaussLegendreRules) {
    const auto rule = gauss_legendre_rule(4);
    ASSERT_EQ(rule.nodes.size(), 4U);
    EXPECT_NEAR(rule.weights.l1_norm(), 2.0, 1e-12);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(rule.nodes[i], -rule.nodes[3 - i], 1e-12);
        EXPECT_NEAR(rule.weights[i], rule.weights[3 - i], 1e-12);
    }
    EXPECT_THROW((void)gauss_legendre_rule(0), atlas::core::AtlasError);

    const auto integral = gauss_legendre(square, 0.0, 3.0, 4);
    EXPECT_NEAR(integral.value, 9.0, 1e-12);
    const auto exp_integral = gauss_legendre(
        [](double x) { return std::exp(x); }, 0.0, 1.0, 8);
    EXPECT_NEAR(exp_integral.value, std::exp(1.0) - 1.0, 1e-12);
    EXPECT_THROW((void)gauss_legendre(square, 0.0, 1.0, 0), atlas::core::AtlasError);
    EXPECT_THROW((void)gauss_legendre(square, 0.0, 1.0, 2, 0), atlas::core::AtlasError);
}

TEST(Integration, RombergAndAdaptiveConverge) {
    const auto rom = romberg([](double x) { return std::sin(x); }, 0.0, atlas::math::pi<double>,
                             1e-10, 15);
    EXPECT_TRUE(rom.converged);
    EXPECT_NEAR(rom.value, 2.0, 1e-10);

    const auto adaptive = adaptive_simpson(
        [](double x) { return std::sin(x); }, 0.0, atlas::math::pi<double>, 1e-10, 20);
    EXPECT_TRUE(adaptive.converged);
    EXPECT_NEAR(adaptive.value, 2.0, 1e-10);
    EXPECT_LT(adaptive.error_estimate, 1e-9);

    const auto limited = adaptive_simpson(square, 0.0, 3.0, 1e-15, 0);
    EXPECT_FALSE(limited.converged);
    EXPECT_THROW((void)romberg(square, 0.0, 1.0, 0.0, 5), atlas::core::AtlasError);
    EXPECT_THROW((void)romberg(square, 0.0, 1.0, 1e-8, 0), atlas::core::AtlasError);
    EXPECT_THROW((void)adaptive_simpson(square, 0.0, 1.0, 1e-8, -1),
                 atlas::core::AtlasError);
}

TEST(Integration, MonCarloRespectsDeterministicSeed) {
    const auto first = monte_carlo(square, 0.0, 3.0, 200000, 42);
    const auto second = monte_carlo(square, 0.0, 3.0, 200000, 42);
    EXPECT_DOUBLE_EQ(first.value, second.value);
    EXPECT_DOUBLE_EQ(first.error_estimate, second.error_estimate);
    EXPECT_EQ(first.evaluations, 200000);
    EXPECT_NEAR(first.value, 9.0, 4.0 * first.error_estimate + 1e-9);

    const auto constant = monte_carlo([](double) { return 2.5; }, 1.0, 5.0, 1000, 1);
    EXPECT_NEAR(constant.value, 10.0, 1e-12);
    EXPECT_NEAR(constant.error_estimate, 0.0, 1e-12);
    EXPECT_THROW((void)monte_carlo(square, 0.0, 1.0, 0), atlas::core::AtlasError);
}
