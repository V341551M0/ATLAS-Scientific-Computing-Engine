#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <sstream>

#include "atlas/core/error.hpp"
#include "atlas/math/complex.hpp"
#include "atlas/math/constants.hpp"
#include "atlas/math/interval.hpp"

using namespace atlas::math;

TEST(Complex, PerformsBasicArithmetic) {
    const Complex a{3.0, 4.0};
    const Complex b{1.0, -2.0};
    EXPECT_TRUE(nearly_equal(a + b, Complex{4.0, 2.0}));
    EXPECT_TRUE(nearly_equal(a - b, Complex{2.0, 6.0}));
    EXPECT_TRUE(nearly_equal(a * b, Complex{11.0, -2.0}));
    EXPECT_TRUE(nearly_equal(a / b, Complex{-1.0, 2.0}));
    EXPECT_TRUE(nearly_equal(2.0 * a, Complex{6.0, 8.0}));
    EXPECT_TRUE(nearly_equal(a / 2.0, Complex{1.5, 2.0}));
    EXPECT_TRUE(nearly_equal(-a, Complex{-3.0, -4.0}));
    EXPECT_THROW((void)(a / Complex{}), atlas::core::AtlasError);
}

TEST(Complex, ComputesMagnitudeAndConjugate) {
    const Complex z{3.0, 4.0};
    EXPECT_DOUBLE_EQ(absolute(z), 5.0);
    EXPECT_DOUBLE_EQ(squared_magnitude(z), 25.0);
    EXPECT_TRUE(nearly_equal(conjugate(z), Complex{3.0, -4.0}));
    EXPECT_TRUE(nearly_equal(z * conjugate(z), Complex{25.0, 0.0}));
    EXPECT_NEAR(argument(Complex{0.0, 1.0}), pi<double> / 2.0, 1e-15);
}

TEST(Complex, SupportsPolarAndExponentialIdentities) {
    const Complex z = polar(2.0, pi<double> / 3.0);
    EXPECT_NEAR(absolute(z), 2.0, 1e-15);
    EXPECT_NEAR(argument(z), pi<double> / 3.0, 1e-15);
    EXPECT_THROW((void)polar(-1.0, 0.0), atlas::core::AtlasError);

    const Complex euler = exponential(Complex{0.0, pi<double>});
    EXPECT_NEAR(euler.real(), -1.0, 1e-15);
    EXPECT_NEAR(euler.imag(), 0.0, 1e-15);

    const Complex z1{1.0, 2.0};
    const Complex value = exponential(logarithm(z1));
    EXPECT_TRUE(nearly_equal(value, z1, Tolerance<double>{1e-13, 1e-13}));
    EXPECT_THROW((void)logarithm(Complex{}), atlas::core::AtlasError);
}

TEST(Complex, ComputesRootsAndIntegerPowers) {
    const Complex z{-4.0, 0.0};
    const Complex root = square_root(z);
    EXPECT_TRUE(nearly_equal(root * root, z, Tolerance<double>{1e-12, 1e-12}));

    const Complex base{1.0, 1.0};
    const Complex squared = power(base, 2);
    EXPECT_TRUE(nearly_equal(squared, base * base));
    const Complex inverse = power(base, -1);
    EXPECT_TRUE(nearly_equal(base * inverse, Complex{1.0, 0.0}));
    EXPECT_THROW((void)power(Complex{}, -1), atlas::core::AtlasError);
    EXPECT_TRUE(nearly_equal(power(Complex{}, 2), Complex{}));
    EXPECT_TRUE(nearly_equal(power(Complex{2.0, 0.0}, Complex{3.0, 0.0}),
                             Complex{8.0, 0.0}, Tolerance<double>{1e-12, 1e-12}));
}

TEST(Complex, ComputesTrigonometricFunctionsAndStream) {
    const Complex z{0.5, -0.25};
    const Complex identity = sine(z) * sine(z) + cosine(z) * cosine(z);
    EXPECT_TRUE(nearly_equal(identity, Complex{1.0, 0.0}, Tolerance<double>{1e-13, 1e-13}));
    std::ostringstream stream;
    stream << Complex{1.0, -2.0};
    EXPECT_EQ(stream.str(), "1-2i");
    stream.str("");
    stream << Complex{1.0, 2.0};
    EXPECT_EQ(stream.str(), "1+2i");
}

TEST(Interval, ValidatesBounds) {
    EXPECT_THROW((void)Interval(2.0, 1.0), atlas::core::AtlasError);
    EXPECT_THROW((void)Interval(std::numeric_limits<double>::infinity(), 1.0),
                 atlas::core::AtlasError);
    EXPECT_THROW((void)Interval::centered(0.0, -1.0), atlas::core::AtlasError);
    const Interval point = Interval::point(3.0);
    EXPECT_TRUE(point.is_point());
    EXPECT_DOUBLE_EQ(point.width(), 0.0);
}

TEST(Interval, ComputesGeometricProperties) {
    const Interval interval = Interval::centered(2.0, 0.5);
    EXPECT_DOUBLE_EQ(interval.lower(), 1.5);
    EXPECT_DOUBLE_EQ(interval.upper(), 2.5);
    EXPECT_DOUBLE_EQ(interval.midpoint(), 2.0);
    EXPECT_DOUBLE_EQ(interval.radius(), 0.5);
    EXPECT_TRUE(interval.contains(2.25));
    EXPECT_FALSE(interval.contains(3.0));
    EXPECT_TRUE(interval.contains(Interval(1.75, 2.25)));
    EXPECT_TRUE(interval.overlaps(Interval(2.4, 3.0)));
    EXPECT_FALSE(interval.overlaps(Interval(2.6, 3.0)));
}

TEST(Interval, PerformsArithmetic) {
    const Interval a{1.0, 2.0};
    const Interval b{-1.0, 3.0};
    EXPECT_EQ(a + b, Interval(0.0, 5.0));
    EXPECT_EQ(a - b, Interval(-2.0, 3.0));
    EXPECT_EQ(a * b, Interval(-2.0, 6.0));
    EXPECT_EQ(a / Interval(2.0, 4.0), Interval(0.25, 1.0));
    EXPECT_THROW((void)(a / Interval(-1.0, 1.0)), atlas::core::AtlasError);
    EXPECT_EQ(-a, Interval(-2.0, -1.0));
    EXPECT_EQ(a * 2.0, Interval(2.0, 4.0));
    EXPECT_EQ(a + 1.0, Interval(2.0, 3.0));
    EXPECT_THROW((void)(a / 0.0), atlas::core::AtlasError);
}

TEST(Interval, HandlesIntersectionAndPowers) {
    EXPECT_EQ(intersection(Interval(0.0, 3.0), Interval(2.0, 5.0)), Interval(2.0, 3.0));
    EXPECT_THROW((void)intersection(Interval(0.0, 1.0), Interval(2.0, 3.0)),
                 atlas::core::AtlasError);
    EXPECT_EQ(hull(Interval(0.0, 1.0), Interval(2.0, 3.0)), Interval(0.0, 3.0));
    EXPECT_EQ(power(Interval(-2.0, 3.0), 2), Interval(0.0, 9.0));
    EXPECT_EQ(power(Interval(2.0, 3.0), 2), Interval(4.0, 9.0));
    EXPECT_EQ(power(Interval(-2.0, -1.0), 3), Interval(-8.0, -1.0));
    EXPECT_EQ(power(Interval(-2.0, 3.0), 0), Interval::point(1.0));
    EXPECT_EQ(power(Interval(-2.0, 3.0), 1), Interval(-2.0, 3.0));
}
