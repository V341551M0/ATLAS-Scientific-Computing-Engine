#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/numerical_methods/interpolation.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::linear_algebra::Vector;

double cubic(double x) { return x * x * x - 2.0 * x + 1.0; }

TEST(Interpolation, BarycentricAndLagrangeReproducePolynomials) {
    const Vector nodes{-2.0, -1.0, 0.0, 1.0, 3.0};
    Vector values(nodes.size(), 0.0);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        values[i] = cubic(nodes[i]);
    }
    const atlas::numerical_methods::BarycentricInterpolator interpolator(nodes, values);
    EXPECT_EQ(interpolator.size(), 5U);
    for (double x : {-1.5, -0.25, 0.5, 2.25, 4.0}) {
        EXPECT_NEAR(interpolator.evaluate(x), cubic(x), 1e-12);
        EXPECT_NEAR(atlas::numerical_methods::lagrange_interpolate(nodes, values, x), cubic(x),
                    1e-12);
    }
    EXPECT_DOUBLE_EQ(interpolator.evaluate(1.0), cubic(1.0));

    const Vector single_node{2.0};
    const Vector single_value{5.0};
    const atlas::numerical_methods::BarycentricInterpolator constant(single_node, single_value);
    EXPECT_DOUBLE_EQ(constant.evaluate(100.0), 5.0);
}

TEST(Interpolation, NewtonDividedDifferencesReproducePolynomials) {
    const Vector nodes{-2.0, -1.0, 0.0, 1.0, 3.0};
    Vector values(nodes.size(), 0.0);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        values[i] = cubic(nodes[i]);
    }
    const Vector coefficients =
        atlas::numerical_methods::newton_divided_differences(nodes, values);
    ASSERT_EQ(coefficients.size(), nodes.size());
    EXPECT_NEAR(coefficients[0], cubic(-2.0), 1e-12);
    for (double x : {-1.5, -0.5, 0.5, 2.5, 4.0}) {
        EXPECT_NEAR(atlas::numerical_methods::evaluate_newton_polynomial(nodes, coefficients, x),
                    cubic(x), 1e-10);
    }

    const Vector linear_nodes{0.0, 1.0, 2.0};
    const Vector linear_values{1.0, 3.0, 5.0};
    const Vector linear_coefficients =
        atlas::numerical_methods::newton_divided_differences(linear_nodes, linear_values);
    EXPECT_NEAR(linear_coefficients[0], 1.0, 1e-12);
    EXPECT_NEAR(linear_coefficients[1], 2.0, 1e-12);
    EXPECT_NEAR(linear_coefficients[2], 0.0, 1e-12);
}

TEST(Interpolation, ChebyshevNodesInterpolateHighDegreePolynomials) {
    const Vector nodes = atlas::numerical_methods::chebyshev_nodes(6, -2.0, 2.0);
    ASSERT_EQ(nodes.size(), 6U);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        EXPECT_GE(nodes[i], -2.0);
        EXPECT_LE(nodes[i], 2.0);
        if (i > 0) {
            EXPECT_LT(nodes[i - 1], nodes[i]);
        }
    }
    const auto fifth = [](double x) { return x * x * x * x * x - x + 2.0; };
    Vector values(nodes.size(), 0.0);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        values[i] = fifth(nodes[i]);
    }
    const atlas::numerical_methods::BarycentricInterpolator interpolator(nodes, values);
    EXPECT_NEAR(interpolator.evaluate(0.37), fifth(0.37), 1e-10);
    EXPECT_NEAR(interpolator.evaluate(-1.62), fifth(-1.62), 1e-10);
}

TEST(Interpolation, NaturalCubicSplineMatchesAnalyticExample) {
    const Vector nodes{0.0, 1.0, 2.0};
    const Vector values{0.0, 1.0, 0.0};
    const auto spline = atlas::numerical_methods::natural_cubic_spline(nodes, values);
    EXPECT_EQ(spline.segments(), 2U);
    EXPECT_DOUBLE_EQ(spline.evaluate(0.0), 0.0);
    EXPECT_DOUBLE_EQ(spline.evaluate(1.0), 1.0);
    EXPECT_DOUBLE_EQ(spline.evaluate(2.0), 0.0);
    EXPECT_NEAR(spline.evaluate(0.5), 0.6875, 1e-12);
    EXPECT_NEAR(spline.evaluate(1.5), 0.6875, 1e-12);
    EXPECT_NEAR(spline.derivative(0.5), 1.125, 1e-12);
    EXPECT_NEAR(spline.derivative(1.5), -1.125, 1e-12);
    EXPECT_NEAR(spline.second_derivative(0.5), -1.5, 1e-12);
    EXPECT_NEAR(spline.second_derivative(0.0), 0.0, 1e-12);
    EXPECT_NEAR(spline.second_derivative(2.0), 0.0, 1e-12);

    const Vector linear_nodes{0.0, 2.0};
    const Vector linear_values{3.0, 7.0};
    const auto linear = atlas::numerical_methods::natural_cubic_spline(linear_nodes, linear_values);
    EXPECT_EQ(linear.segments(), 1U);
    EXPECT_NEAR(linear.evaluate(1.0), 5.0, 1e-12);
    EXPECT_NEAR(linear.derivative(1.0), 2.0, 1e-12);
    EXPECT_NEAR(linear.second_derivative(1.0), 0.0, 1e-12);
    EXPECT_THROW(linear.evaluate(-1.0), AtlasError);
}

TEST(Interpolation, ValidatesInputs) {
    const Vector good_nodes{0.0, 1.0};
    const Vector good_values{1.0, 2.0};
    EXPECT_THROW(
        atlas::numerical_methods::BarycentricInterpolator(Vector{}, Vector{}), AtlasError);
    EXPECT_THROW(
        atlas::numerical_methods::BarycentricInterpolator(Vector{0.0}, Vector{1.0, 2.0}),
        AtlasError);
    EXPECT_THROW(
        atlas::numerical_methods::BarycentricInterpolator(Vector{0.0, 0.0}, Vector{1.0, 2.0}),
        AtlasError);
    EXPECT_THROW(
        atlas::numerical_methods::BarycentricInterpolator(
            Vector{std::numeric_limits<double>::infinity()}, Vector{1.0}),
        AtlasError);
    EXPECT_THROW(atlas::numerical_methods::lagrange_interpolate(good_nodes, good_values,
                                                                std::numeric_limits<double>::
                                                                    quiet_NaN()),
                 AtlasError);
    EXPECT_THROW(atlas::numerical_methods::newton_divided_differences(Vector{0.0, 0.0},
                                                                      Vector{1.0, 2.0}),
                 AtlasError);
    EXPECT_THROW(atlas::numerical_methods::evaluate_newton_polynomial(Vector{0.0},
                                                                      Vector{1.0, 2.0}, 0.5),
                 AtlasError);
    EXPECT_THROW(atlas::numerical_methods::chebyshev_nodes(0), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::chebyshev_nodes(3, 2.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::natural_cubic_spline(Vector{0.0}, Vector{1.0}),
                 AtlasError);
    EXPECT_THROW(
        atlas::numerical_methods::natural_cubic_spline(Vector{1.0, 0.0}, Vector{1.0, 2.0}),
        AtlasError);
    EXPECT_THROW(atlas::numerical_methods::natural_cubic_spline(good_nodes, good_values).evaluate(
                     std::numeric_limits<double>::quiet_NaN()),
                 AtlasError);
}

}  // namespace
