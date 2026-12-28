#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/numerical_methods/least_squares.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::linear_algebra::Matrix;
using atlas::linear_algebra::Vector;

TEST(LeastSquares, SolvesExactAndOverdeterminedLinearSystems) {
    const Matrix exact_design{{1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}};
    const Vector exact_observations{1.0, 3.0, 5.0, 7.0};
    const auto exact =
        atlas::numerical_methods::linear_least_squares(exact_design, exact_observations);
    ASSERT_EQ(exact.coefficients.size(), 2U);
    EXPECT_NEAR(exact.coefficients[0], 1.0, 1e-12);
    EXPECT_NEAR(exact.coefficients[1], 2.0, 1e-12);
    EXPECT_LT(exact.residual_norm, 1e-12);
    EXPECT_LT(exact.normal_equation_residual, 1e-12);

    const Matrix design{{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}};
    const Vector observations{1.0, 2.0, 4.0};
    const auto result =
        atlas::numerical_methods::linear_least_squares(design, observations);
    ASSERT_EQ(result.coefficients.size(), 2U);
    EXPECT_NEAR(result.coefficients[0], 4.0 / 3.0, 1e-12);
    EXPECT_NEAR(result.coefficients[1], 7.0 / 3.0, 1e-12);
    EXPECT_NEAR(result.residual_norm, std::sqrt(1.0 / 3.0), 1e-12);
    EXPECT_LT(result.normal_equation_residual, 1e-12);
}

TEST(LeastSquares, FitsPolynomialsAndEvaluatesWithHorner) {
    const Vector x{-2.0, -1.0, 0.0, 1.0, 2.0};
    Vector y(x.size(), 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] = 3.0 - 2.0 * x[i] + x[i] * x[i];
    }
    const Vector coefficients = atlas::numerical_methods::polynomial_least_squares(x, y, 2);
    ASSERT_EQ(coefficients.size(), 3U);
    EXPECT_NEAR(coefficients[0], 3.0, 1e-11);
    EXPECT_NEAR(coefficients[1], -2.0, 1e-11);
    EXPECT_NEAR(coefficients[2], 1.0, 1e-11);
    EXPECT_NEAR(atlas::numerical_methods::evaluate_polynomial(coefficients, 1.5), 2.25, 1e-11);

    const Vector cubic_coefficients{1.0, 2.0, 0.0, 3.0};
    EXPECT_NEAR(atlas::numerical_methods::evaluate_polynomial(cubic_coefficients, 2.0), 29.0,
                1e-12);
}

TEST(LeastSquares, ValidatesInputsAndRank) {
    const Matrix wide{{1.0, 2.0}};
    const Vector one{1.0};
    EXPECT_THROW(atlas::numerical_methods::linear_least_squares(Matrix{}, Vector{}), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::linear_least_squares(wide, one), AtlasError);

    const Matrix valid{{1.0, 0.0}, {0.0, 1.0}};
    const Vector wrong_size{1.0, 2.0, 3.0};
    EXPECT_THROW(atlas::numerical_methods::linear_least_squares(valid, wrong_size), AtlasError);

    const Matrix dependent{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}};
    const Vector observations{1.0, 2.0, 3.0};
    EXPECT_THROW(atlas::numerical_methods::linear_least_squares(dependent, observations),
                 AtlasError);

    const Matrix non_finite{{1.0, std::numeric_limits<double>::infinity()}, {1.0, 2.0}};
    const Vector two_observations{1.0, 2.0};
    EXPECT_THROW(atlas::numerical_methods::linear_least_squares(non_finite, two_observations),
                 AtlasError);

    const Vector x{0.0, 1.0};
    const Vector y{1.0, 2.0};
    EXPECT_THROW(atlas::numerical_methods::polynomial_least_squares(x, y, -1), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::polynomial_least_squares(x, y, 2), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::polynomial_least_squares(Vector{0.0}, y, 0),
                 AtlasError);
    EXPECT_THROW(atlas::numerical_methods::evaluate_polynomial(Vector{}, 1.0), AtlasError);
    EXPECT_THROW(atlas::numerical_methods::evaluate_polynomial(
                     Vector{1.0}, std::numeric_limits<double>::quiet_NaN()),
                 AtlasError);
    EXPECT_THROW(atlas::numerical_methods::evaluate_polynomial(Vector{1e308, 1e308}, 10.0),
                 AtlasError);
}

}  // namespace
