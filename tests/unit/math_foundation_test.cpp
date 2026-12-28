#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include "atlas/core/error.hpp"
#include "atlas/math/constants.hpp"
#include "atlas/math/elementary.hpp"
#include "atlas/math/numeric.hpp"

using namespace atlas::math;

TEST(Numeric, ConstantsHaveExpectedPrecision) {
    EXPECT_NEAR(pi<double>, 3.141592653589793, 1e-15);
    EXPECT_NEAR(e<long double>, 2.71828182845904523536L, 1e-18L);
    EXPECT_NEAR(phi<double>, (1.0 + std::sqrt(5.0)) / 2.0, 1e-15);
    EXPECT_NEAR(degrees_to_radians(180.0), pi<double>, 1e-15);
    EXPECT_NEAR(radians_to_degrees(pi<float>), 180.0F, 1e-4F);
}

TEST(Numeric, ComparesFloatingPointWithTolerance) {
    const Tolerance<double> tolerance{1e-12, 1e-12};
    EXPECT_TRUE(nearly_equal(1.0, 1.0 + 1e-13, tolerance));
    EXPECT_FALSE(nearly_equal(1.0, 1.0 + 1e-6, tolerance));
    EXPECT_TRUE(nearly_zero(1e-14, tolerance));
    EXPECT_FALSE(nearly_zero(1e-8, tolerance));
    EXPECT_TRUE(nearly_equal(std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::infinity(), tolerance));
    EXPECT_FALSE(nearly_equal(std::numeric_limits<double>::quiet_NaN(), 0.0, tolerance));
    EXPECT_TRUE(definitely_greater(2.0, 1.0, tolerance));
    EXPECT_FALSE(definitely_greater(1.0 + 1e-13, 1.0, tolerance));
    EXPECT_TRUE(definitely_less(1.0, 2.0, tolerance));
}

TEST(Numeric, ClampsAndInterpolates) {
    EXPECT_DOUBLE_EQ(clamp_value(5.0, 0.0, 3.0), 3.0);
    EXPECT_DOUBLE_EQ(clamp_value(-1.0, 0.0, 3.0), 0.0);
    EXPECT_THROW((void)clamp_value(1.0, 2.0, 1.0), atlas::core::AtlasError);
    EXPECT_DOUBLE_EQ(lerp(2.0, 10.0, 0.25), 4.0);
}

TEST(Numeric, SafeDivideDetectsSingularAndOverflow) {
    EXPECT_DOUBLE_EQ(safe_divide(6.0, 3.0), 2.0);
    EXPECT_THROW((void)safe_divide(1.0, 0.0), atlas::core::AtlasError);
    EXPECT_THROW((void)safe_divide(std::numeric_limits<double>::max(), 0.5),
                 atlas::core::AtlasError);
}

TEST(Elementary, ComputesRootsAndPowers) {
    EXPECT_NEAR(power(2.0, 10.0), 1024.0, 1e-12);
    EXPECT_NEAR(power(4.0, 0.5), 2.0, 1e-12);
    EXPECT_THROW((void)power(-2.0, 0.5), atlas::core::AtlasError);
    EXPECT_THROW((void)power(0.0, -1.0), atlas::core::AtlasError);
    EXPECT_THROW((void)power(1e308, 2.0), atlas::core::AtlasError);
    EXPECT_DOUBLE_EQ(square_root(9.0), 3.0);
    EXPECT_THROW((void)square_root(-1.0), atlas::core::AtlasError);
    EXPECT_DOUBLE_EQ(cube_root(27.0), 3.0);
    EXPECT_NEAR(nth_root(32.0, 5), 2.0, 1e-12);
    EXPECT_NEAR(nth_root(-27.0, 3), -3.0, 1e-12);
    EXPECT_THROW((void)nth_root(-4.0, 2), atlas::core::AtlasError);
    EXPECT_THROW((void)nth_root(4.0, 0), atlas::core::AtlasError);
}

TEST(Elementary, ComputesExponentialsAndLogarithms) {
    EXPECT_NEAR(exponential(1.0), std::exp(1.0), 1e-15);
    EXPECT_THROW((void)exponential(1000.0), atlas::core::AtlasError);
    EXPECT_NEAR(logarithm(8.0, 2.0), 3.0, 1e-12);
    EXPECT_NEAR(logarithm10(1000.0), 3.0, 1e-12);
    EXPECT_NEAR(logarithm2(1024.0), 10.0, 1e-12);
    EXPECT_THROW((void)logarithm(0.0), atlas::core::AtlasError);
    EXPECT_THROW((void)logarithm(2.0, 1.0), atlas::core::AtlasError);
}

TEST(Elementary, ComputesTrigonometricIdentities) {
    const double x = 0.7;
    const double s = sine(x);
    const double c = cosine(x);
    EXPECT_NEAR(s * s + c * c, 1.0, 1e-15);
    EXPECT_NEAR(tangent(x), s / c, 1e-15);
    EXPECT_NEAR(cotangent(x), c / s, 1e-15);
    EXPECT_NEAR(secant(x), 1.0 / c, 1e-15);
    EXPECT_NEAR(cosecant(x), 1.0 / s, 1e-15);
    EXPECT_NEAR(arcsine(sine(0.3)), 0.3, 1e-15);
    EXPECT_NEAR(arccosine(cosine(0.3)), 0.3, 1e-15);
    EXPECT_NEAR(arctangent2(sine(0.4), cosine(0.4)), 0.4, 1e-15);
    EXPECT_THROW((void)arcsine(1.1), atlas::core::AtlasError);
    EXPECT_THROW((void)arccosine(-1.1), atlas::core::AtlasError);
    EXPECT_THROW((void)cotangent(0.0), atlas::core::AtlasError);
}

TEST(Elementary, ComputesHyperbolicFunctions) {
    const double x = 0.5;
    const double sh = hyperbolic_sine(x);
    const double ch = hyperbolic_cosine(x);
    EXPECT_NEAR(ch * ch - sh * sh, 1.0, 1e-15);
    EXPECT_NEAR(hyperbolic_tangent(x), sh / ch, 1e-15);
    EXPECT_NEAR(inverse_hyperbolic_sine(sh), x, 1e-15);
    EXPECT_NEAR(inverse_hyperbolic_cosine(ch), x, 1e-15);
    EXPECT_NEAR(inverse_hyperbolic_tangent(hyperbolic_tangent(x)), x, 1e-15);
    EXPECT_THROW((void)inverse_hyperbolic_cosine(0.5), atlas::core::AtlasError);
    EXPECT_THROW((void)inverse_hyperbolic_tangent(1.0), atlas::core::AtlasError);
}

TEST(Elementary, ComputesSincAndSignum) {
    EXPECT_DOUBLE_EQ(sinc(0.0), 1.0);
    EXPECT_NEAR(sinc(pi<double> / 2.0), 2.0 / pi<double>, 1e-15);
    EXPECT_EQ(signum(-4), -1);
    EXPECT_EQ(signum(0.0), 0);
    EXPECT_EQ(signum(4.0F), 1);
}

TEST(Combinatorics, ComputesExactCounts) {
    EXPECT_EQ(factorial(0), 1U);
    EXPECT_EQ(factorial(5), 120U);
    EXPECT_EQ(factorial(20), 2432902008176640000ULL);
    EXPECT_THROW((void)factorial(21), atlas::core::AtlasError);
    EXPECT_EQ(permutations(5, 2), 20U);
    EXPECT_EQ(permutations(5, 0), 1U);
    EXPECT_THROW((void)permutations(2, 3), atlas::core::AtlasError);
    EXPECT_THROW((void)permutations(100, 50), atlas::core::AtlasError);
    EXPECT_EQ(combinations(10, 3), 120U);
    EXPECT_EQ(combinations(52, 5), 2598960U);
    EXPECT_EQ(combinations(10, 10), 1U);
    EXPECT_NEAR(falling_factorial(5, 3), 60.0L, 1e-18L);
}

TEST(Elementary, SupportsFloatAndLongDouble) {
    EXPECT_NEAR(square_root(2.0F), 1.41421356F, 1e-6F);
    EXPECT_NEAR(logarithm(10.0L), std::log(10.0L), 1e-18L);
    EXPECT_TRUE(nearly_equal(1.0F, 1.0F + 1e-7F, Tolerance<float>{1e-6F, 1e-6F}));
}
