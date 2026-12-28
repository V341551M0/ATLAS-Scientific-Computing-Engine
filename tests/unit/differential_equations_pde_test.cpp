#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/differential_equations/pde.hpp"

namespace {

using atlas::core::AtlasError;

constexpr double pi = 3.141592653589793238462643383279502884;

TEST(PartialDifferentialEquations, HeatEquationMatchesAnalyticDecay) {
    const auto initial = [](double x) { return std::sin(pi * x); };
    const auto result = atlas::differential_equations::heat_equation_1d(
        1.0, 1.0, initial, 0.0, 0.0, 0.1, 21, 100);
    EXPECT_TRUE(result.stable);
    EXPECT_EQ(result.time_steps, 100);
    EXPECT_EQ(result.values.rows(), 101U);
    EXPECT_EQ(result.values.cols(), 21U);
    EXPECT_NEAR(result.spatial_step, 0.05, 1e-15);
    EXPECT_NEAR(result.time_step, 0.001, 1e-15);
    double maximum_error = 0.0;
    const double decay = std::exp(-pi * pi * 0.1);
    for (int i = 0; i <= 20; ++i) {
        const double x = static_cast<double>(i) * result.spatial_step;
        maximum_error = std::max(
            maximum_error,
            std::abs(result.values(100, static_cast<std::size_t>(i)) -
                     std::sin(pi * x) * decay));
    }
    EXPECT_LT(maximum_error, 2e-3);
    EXPECT_NEAR(result.values(50, 0), 0.0, 1e-15);
    EXPECT_NEAR(result.values(50, 20), 0.0, 1e-15);
}

TEST(PartialDifferentialEquations, WaveEquationSatisfiesCflAndTracksSolution) {
    const auto displacement = [](double x) { return std::sin(pi * x); };
    const auto velocity = [](double) { return 0.0; };
    const auto result = atlas::differential_equations::wave_equation_1d(
        1.0, 1.0, displacement, velocity, 0.0, 0.0, 0.25, 101, 25);
    EXPECT_TRUE(result.stable);
    EXPECT_EQ(result.values.rows(), 26U);
    EXPECT_EQ(result.values.cols(), 101U);
    EXPECT_NEAR(result.spatial_step, 0.01, 1e-15);
    EXPECT_NEAR(result.time_step, 0.01, 1e-15);
    const double time_factor = std::cos(pi * 0.25);
    double maximum_error = 0.0;
    for (int i = 0; i <= 100; ++i) {
        const double x = static_cast<double>(i) * result.spatial_step;
        maximum_error = std::max(
            maximum_error,
            std::abs(result.values(25, static_cast<std::size_t>(i)) -
                     std::sin(pi * x) * time_factor));
    }
    EXPECT_LT(maximum_error, 1e-2);
    EXPECT_THROW(atlas::differential_equations::wave_equation_1d(
                     6.0, 1.0, displacement, velocity, 0.0, 0.0, 1.0, 21, 100),
                 AtlasError);
}

TEST(PartialDifferentialEquations, PoissonSolverRecoversManufacturedSolutions) {
    const auto boundary = [](double x, double y) { return x * x + y * y; };
    const auto source = [](double, double) { return 4.0; };
    const auto result = atlas::differential_equations::solve_poisson_2d(
        0.0, 1.0, 0.0, 1.0, 21, 21, source, boundary, 1e-11, 5000, 1.5);
    EXPECT_TRUE(result.converged);
    EXPECT_GT(result.iterations, 0);
    EXPECT_LE(result.residual, 1e-11);
    const double h = 1.0 / 20.0;
    double maximum_error = 0.0;
    for (int i = 0; i <= 20; ++i) {
        for (int j = 0; j <= 20; ++j) {
            const double x = static_cast<double>(i) * h;
            const double y = static_cast<double>(j) * h;
            maximum_error = std::max(
                maximum_error,
                std::abs(result.values(static_cast<std::size_t>(i),
                                       static_cast<std::size_t>(j)) -
                         (x * x + y * y)));
        }
    }
    EXPECT_LT(maximum_error, 1e-8);

    const auto harmonic = [](double x, double y) { return x * x - y * y; };
    const auto zero_source = [](double, double) { return 0.0; };
    const auto laplace = atlas::differential_equations::solve_poisson_2d(
        0.0, 1.0, 0.0, 1.0, 11, 11, zero_source, harmonic, 1e-11, 5000, 1.2);
    EXPECT_TRUE(laplace.converged);
    EXPECT_NEAR(laplace.values(5, 5), 0.0, 1e-8);
}

TEST(PartialDifferentialEquations, ReportsUnconvergedIterationAndValidatesInputs) {
    const auto boundary = [](double, double) { return 0.0; };
    const auto source = [](double, double) { return 1.0; };
    const auto limited = atlas::differential_equations::solve_poisson_2d(
        0.0, 1.0, 0.0, 1.0, 11, 11, source, boundary, 1e-15, 2, 1.0);
    EXPECT_FALSE(limited.converged);
    EXPECT_EQ(limited.iterations, 2);

    const auto initial = [](double x) { return x * (1.0 - x); };
    EXPECT_THROW(atlas::differential_equations::heat_equation_1d(
                     0.0, 1.0, initial, 0.0, 0.0, 0.1, 21, 100),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::heat_equation_1d(
                     1.0, 1.0, nullptr, 0.0, 0.0, 0.1, 21, 100),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::heat_equation_1d(
                     1.0, 1.0, initial, 0.0, 0.0, 0.1, 2, 100),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::heat_equation_1d(
                     1.0, 1.0, initial, 0.0, 0.0, 0.1, 21, 1),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::wave_equation_1d(
                     1.0, 1.0, initial, nullptr, 0.0, 0.0, 0.1, 21, 10),
                 AtlasError);
    const auto nan_initial = [](double) { return std::numeric_limits<double>::quiet_NaN(); };
    EXPECT_THROW(atlas::differential_equations::heat_equation_1d(
                     1.0, 1.0, nan_initial, 0.0, 0.0, 0.1, 21, 100),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::solve_poisson_2d(
                     0.0, 1.0, 0.0, 1.0, 2, 10, source, boundary),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::solve_poisson_2d(
                     1.0, 1.0, 0.0, 1.0, 10, 10, source, boundary),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::solve_poisson_2d(
                     0.0, 1.0, 0.0, 1.0, 10, 10, nullptr, boundary),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::solve_poisson_2d(
                     0.0, 1.0, 0.0, 1.0, 10, 10, source, boundary, 1e-10, 10, 2.0),
                 AtlasError);
}

}  // namespace
