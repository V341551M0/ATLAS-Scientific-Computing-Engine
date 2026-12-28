#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atlas/calculus/multivariable.hpp"
#include "atlas/core/error.hpp"

namespace {

using atlas::calculus::BivariateFunction;
using atlas::calculus::MultivariateFunction;
using atlas::calculus::ParametricCurve;
using atlas::calculus::ParametricSurface;
using atlas::calculus::ScalarField;
using atlas::calculus::VectorField;
using atlas::core::AtlasError;
using atlas::linear_algebra::Matrix;
using atlas::linear_algebra::Vector;

TEST(MultivariableCalculus, ComputesMultipleIntegrals) {
    const MultivariateFunction exponential = [](const Vector& point) {
        return std::exp(point[0] + point[1]);
    };
    const double expected_exponential = std::pow(std::exp(1.0) - 1.0, 2);
    EXPECT_NEAR(atlas::calculus::double_integral(exponential, 0.0, 1.0, 0.0, 1.0, 12),
                expected_exponential, 1e-10);

    const MultivariateFunction product = [](const Vector& point) {
        return point[0] * point[1];
    };
    EXPECT_NEAR(atlas::calculus::double_integral(product, 0.0, 1.0, 0.0, 2.0, 8), 1.0, 1e-12);

    const MultivariateFunction xyz = [](const Vector& point) {
        return point[0] * point[1] * point[2];
    };
    EXPECT_NEAR(atlas::calculus::triple_integral(xyz, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 6),
                0.125, 1e-12);

    const MultivariateFunction one = [](const Vector&) { return 1.0; };
    EXPECT_NEAR(atlas::calculus::multiple_integral(one, {{-1.0, 1.0}, {-1.0, 1.0},
                                                         {-1.0, 1.0}, {-1.0, 1.0}}, 3),
                16.0, 1e-12);
    EXPECT_NEAR(atlas::calculus::double_integral(one, 1.0, 0.0, 0.0, 1.0, 4), -1.0, 1e-12);
    EXPECT_NEAR(atlas::calculus::double_integral(one, 0.0, 0.0, 0.0, 1.0, 4), 0.0, 1e-12);
}

TEST(MultivariableCalculus, ValidatesMultipleIntegralInputs) {
    const MultivariateFunction identity = [](const Vector& point) { return point[0]; };
    const MultivariateFunction one = [](const Vector&) { return 1.0; };
    EXPECT_THROW(atlas::calculus::multiple_integral(nullptr, {{0.0, 1.0}}), AtlasError);
    EXPECT_THROW(atlas::calculus::multiple_integral(identity, {}), AtlasError);
    EXPECT_THROW(atlas::calculus::multiple_integral(identity, {{0.0, 1.0}}, 0), AtlasError);
    EXPECT_THROW(
        atlas::calculus::multiple_integral(
            one, {{0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}}, 100),
        AtlasError);
    EXPECT_THROW(atlas::calculus::multiple_integral(identity, {{0.0, std::numeric_limits<double>::infinity()}}),
                 AtlasError);
}

TEST(MultivariableCalculus, ComputesDivergenceAndCurl) {
    const Vector point{1.0, 2.0, 3.0};
    const VectorField field = [](const Vector& position) {
        return Vector{position[0] * position[0], position[1] * position[2],
                      position[2] * position[2] * position[2]};
    };
    EXPECT_NEAR(atlas::calculus::divergence(field, point), 32.0, 1e-4);
    const Vector curl = atlas::calculus::curl(field, point);
    ASSERT_EQ(curl.size(), 3U);
    EXPECT_NEAR(curl[0], -2.0, 1e-4);
    EXPECT_NEAR(curl[1], 0.0, 1e-4);
    EXPECT_NEAR(curl[2], 0.0, 1e-4);

    const VectorField wrong_dimension = [](const Vector&) { return Vector{1.0, 2.0}; };
    EXPECT_THROW(atlas::calculus::divergence(wrong_dimension, point), AtlasError);
    EXPECT_THROW(atlas::calculus::curl(wrong_dimension, point), AtlasError);
    EXPECT_THROW(atlas::calculus::curl(field, Vector{1.0, 2.0}), AtlasError);
}

TEST(MultivariableCalculus, ComputesLineIntegrals) {
    const ParametricCurve circle = [](double t) {
        return Vector{std::cos(t), std::sin(t)};
    };
    const ScalarField one = [](const Vector&) { return 1.0; };
    const ScalarField x_field = [](const Vector& point) { return point[0]; };
    const VectorField rotation = [](const Vector& point) {
        return Vector{-point[1], point[0]};
    };
    EXPECT_NEAR(atlas::calculus::line_integral_scalar(one, circle, 0.0, std::acos(-1.0) / 2.0)
                    .value,
                std::acos(-1.0) / 2.0, 1e-8);
    EXPECT_NEAR(atlas::calculus::line_integral_scalar(x_field, circle, 0.0,
                                                      std::acos(-1.0) / 2.0)
                    .value,
                1.0, 1e-8);
    EXPECT_NEAR(atlas::calculus::line_integral_vector(rotation, circle, 0.0,
                                                      std::acos(-1.0) / 2.0)
                    .value,
                std::acos(-1.0) / 2.0, 1e-8);
    EXPECT_NEAR(atlas::calculus::line_integral_scalar(one, circle, 0.0, 0.0).value, 0.0, 1e-12);
    EXPECT_THROW(atlas::calculus::line_integral_scalar(nullptr, circle, 0.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::calculus::line_integral_vector(rotation, nullptr, 0.0, 1.0), AtlasError);
}

TEST(MultivariableCalculus, ComputesSurfaceIntegrals) {
    const ParametricSurface plane = [](double u, double v) { return Vector{u, v, 0.0}; };
    const ScalarField one = [](const Vector&) { return 1.0; };
    const ScalarField sum = [](const Vector& point) { return point[0] + point[1]; };
    const VectorField vertical = [](const Vector&) { return Vector{0.0, 0.0, 1.0}; };
    const VectorField tangent = [](const Vector& point) { return Vector{point[0], 0.0, 0.0}; };

    EXPECT_NEAR(atlas::calculus::surface_integral_scalar(one, plane, 0.0, 1.0, 0.0, 1.0, 8)
                    .value,
                1.0, 1e-8);
    EXPECT_NEAR(atlas::calculus::surface_integral_scalar(sum, plane, 0.0, 1.0, 0.0, 1.0, 8)
                    .value,
                1.0, 1e-8);
    EXPECT_NEAR(atlas::calculus::surface_integral_vector(vertical, plane, 0.0, 1.0, 0.0, 1.0, 8)
                    .value,
                1.0, 1e-8);
    EXPECT_NEAR(atlas::calculus::surface_integral_vector(tangent, plane, 0.0, 1.0, 0.0, 1.0, 8)
                    .value,
                0.0, 1e-8);
    EXPECT_NEAR(atlas::calculus::surface_integral_scalar(one, plane, 1.0, 1.0, 0.0, 1.0, 8)
                    .value,
                0.0, 1e-12);
    EXPECT_THROW(atlas::calculus::surface_integral_scalar(one, nullptr, 0.0, 1.0, 0.0, 1.0),
                 AtlasError);
    EXPECT_THROW(atlas::calculus::surface_integral_scalar(one, plane, 1.0, 0.0, 0.0, 1.0),
                 AtlasError);
}

TEST(MultivariableCalculus, VerifiesGreenTheorem) {
    const BivariateFunction p = [](double, double y) { return -y; };
    const BivariateFunction q = [](double x, double) { return x; };
    const auto lower = [](double) { return 0.0; };
    const auto upper = [](double) { return 1.0; };
    const auto result = atlas::calculus::verify_green_theorem(p, q, 0.0, 1.0, lower, upper, 10,
                                                              64);
    EXPECT_NEAR(result.left_side, 2.0, 1e-6);
    EXPECT_NEAR(result.right_side, 2.0, 1e-6);
    EXPECT_LT(result.absolute_error, 1e-6);
    EXPECT_THROW(atlas::calculus::verify_green_theorem(nullptr, q, 0.0, 1.0, lower, upper),
                 AtlasError);
    EXPECT_THROW(atlas::calculus::verify_green_theorem(p, q, 1.0, 1.0, lower, upper), AtlasError);
    EXPECT_THROW(atlas::calculus::verify_green_theorem(p, q, 0.0, 1.0, upper, lower), AtlasError);
}

TEST(MultivariableCalculus, VerifiesStokesTheorem) {
    const ParametricSurface plane = [](double u, double v) { return Vector{u, v, 0.0}; };
    const VectorField rotation = [](const Vector& point) {
        return Vector{-point[1], point[0], 0.0};
    };
    const auto result =
        atlas::calculus::verify_stokes_theorem(rotation, plane, 0.0, 1.0, 0.0, 1.0, 8, 64);
    EXPECT_NEAR(result.left_side, 2.0, 1e-6);
    EXPECT_NEAR(result.right_side, 2.0, 1e-6);
    EXPECT_LT(result.absolute_error, 1e-6);
    EXPECT_THROW(
        atlas::calculus::verify_stokes_theorem(rotation, plane, 1.0, 0.0, 0.0, 1.0), AtlasError);
}

TEST(MultivariableCalculus, VerifiesDivergenceTheorem) {
    const VectorField radial = [](const Vector& point) { return point; };
    const auto result =
        atlas::calculus::verify_divergence_theorem(radial, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 6);
    EXPECT_NEAR(result.left_side, 3.0, 1e-6);
    EXPECT_NEAR(result.right_side, 3.0, 1e-6);
    EXPECT_LT(result.absolute_error, 1e-6);

    const VectorField quadratic = [](const Vector& point) {
        return Vector{point[0] * point[0], 0.0, 0.0};
    };
    const auto quadratic_result =
        atlas::calculus::verify_divergence_theorem(quadratic, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 6);
    EXPECT_NEAR(quadratic_result.left_side, 1.0, 1e-6);
    EXPECT_NEAR(quadratic_result.right_side, 1.0, 1e-6);
    EXPECT_THROW(atlas::calculus::verify_divergence_theorem(radial, 1.0, 0.0, 0.0, 1.0, 0.0,
                                                            1.0),
                 AtlasError);
}

}  // namespace
