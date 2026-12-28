#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/differential_equations/ode.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::linear_algebra::Vector;

TEST(DifferentialEquations, FixedStepSolversApproximateExponentialDecay) {
    const auto decay = [](double, const Vector& state) { return -state; };
    const Vector initial{1.0};
    const double exact = std::exp(-2.0);

    const auto euler =
        atlas::differential_equations::forward_euler(decay, 0.0, 2.0, initial, 10000);
    EXPECT_TRUE(euler.converged);
    EXPECT_EQ(euler.steps, 10000);
    EXPECT_EQ(euler.function_evaluations, 10000);
    EXPECT_NEAR(euler.state[0], exact, 1e-3);

    const auto midpoint =
        atlas::differential_equations::midpoint_method(decay, 0.0, 2.0, initial, 200);
    EXPECT_TRUE(midpoint.converged);
    EXPECT_EQ(midpoint.function_evaluations, 400);
    EXPECT_NEAR(midpoint.state[0], exact, 1e-5);

    const auto rk = atlas::differential_equations::rk4(decay, 0.0, 2.0, initial, 100);
    EXPECT_TRUE(rk.converged);
    EXPECT_EQ(rk.function_evaluations, 400);
    EXPECT_DOUBLE_EQ(rk.time, 2.0);
    EXPECT_NEAR(rk.state[0], exact, 1e-8);
}

TEST(DifferentialEquations, Rk4SolvesOscillatorAndNonAutonomousSystem) {
    const auto oscillator = [](double, const Vector& state) {
        return Vector{state[1], -state[0]};
    };
    const double two_pi = 2.0 * std::acos(-1.0);
    const auto oscillator_result =
        atlas::differential_equations::rk4(oscillator, 0.0, two_pi, Vector{1.0, 0.0}, 1000);
    EXPECT_NEAR(oscillator_result.state[0], 1.0, 1e-7);
    EXPECT_NEAR(oscillator_result.state[1], 0.0, 1e-7);
    EXPECT_NEAR(oscillator_result.state.squared_norm(), 1.0, 1e-8);

    const auto non_autonomous = [](double time, const Vector&) { return Vector{time}; };
    const auto integrated =
        atlas::differential_equations::rk4(non_autonomous, 0.0, 1.0, Vector{0.0}, 10);
    EXPECT_NEAR(integrated.state[0], 0.5, 1e-14);
}

TEST(DifferentialEquations, AdaptiveRk45HandlesDecayAndOscillator) {
    const auto decay = [](double, const Vector& state) { return -state; };
    const auto decay_result = atlas::differential_equations::rk45_adaptive(
        decay, 0.0, 5.0, Vector{1.0}, 1e-9, 0.5, 1e-12, 1.0, 1000);
    EXPECT_TRUE(decay_result.converged);
    EXPECT_DOUBLE_EQ(decay_result.time, 5.0);
    EXPECT_NEAR(decay_result.state[0], std::exp(-5.0), 1e-8);
    EXPECT_GT(decay_result.steps, 1);
    EXPECT_LT(decay_result.steps, 200);
    EXPECT_GE(decay_result.function_evaluations, 7 * decay_result.steps);

    const auto oscillator = [](double, const Vector& state) {
        return Vector{state[1], -state[0]};
    };
    const double two_pi = 2.0 * std::acos(-1.0);
    const auto oscillator_result = atlas::differential_equations::rk45_adaptive(
        oscillator, 0.0, two_pi, Vector{1.0, 0.0}, 1e-9, 0.1, 1e-12, 0.5, 5000);
    EXPECT_TRUE(oscillator_result.converged);
    EXPECT_NEAR(oscillator_result.state[0], 1.0, 1e-7);
    EXPECT_NEAR(oscillator_result.state[1], 0.0, 1e-7);
    EXPECT_NEAR(oscillator_result.state.squared_norm(), 1.0, 1e-8);
}

TEST(DifferentialEquations, HandlesDegenerateAndLimitedIntegrations) {
    const auto decay = [](double, const Vector& state) { return -state; };
    const Vector initial{2.0};
    const auto zero_interval =
        atlas::differential_equations::rk4(decay, 1.0, 1.0, initial, 10);
    EXPECT_TRUE(zero_interval.converged);
    EXPECT_EQ(zero_interval.steps, 0);
    EXPECT_EQ(zero_interval.state[0], 2.0);
    const auto adaptive_zero = atlas::differential_equations::rk45_adaptive(
        decay, 1.0, 1.0, initial, 1e-6, 0.1, 1e-12, 0.5, 10);
    EXPECT_TRUE(adaptive_zero.converged);
    EXPECT_EQ(adaptive_zero.function_evaluations, 0);

    const auto limited = atlas::differential_equations::rk45_adaptive(
        decay, 0.0, 100.0, initial, 1e-12, 0.1, 1e-12, 0.1, 2);
    EXPECT_FALSE(limited.converged);
    EXPECT_EQ(limited.steps, 2);
}

TEST(DifferentialEquations, ValidatesInputs) {
    const auto decay = [](double, const Vector& state) { return -state; };
    const Vector initial{1.0};
    EXPECT_THROW(atlas::differential_equations::rk4(nullptr, 0.0, 1.0, initial, 10), AtlasError);
    EXPECT_THROW(atlas::differential_equations::rk4(decay, 0.0, 1.0, Vector{}, 10), AtlasError);
    EXPECT_THROW(atlas::differential_equations::rk4(decay, 0.0, 1.0, Vector{1.0}, 0), AtlasError);
    EXPECT_THROW(atlas::differential_equations::rk4(decay, 1.0, 0.0, initial, 10), AtlasError);
    EXPECT_THROW(atlas::differential_equations::forward_euler(
                     decay, 0.0, 1.0, Vector{std::numeric_limits<double>::infinity()}, 10),
                 AtlasError);
    const auto wrong_dimension = [](double, const Vector&) { return Vector{1.0, 2.0}; };
    EXPECT_THROW(atlas::differential_equations::rk4(wrong_dimension, 0.0, 1.0, initial, 10),
                 AtlasError);
    const auto non_finite = [](double, const Vector&) {
        return Vector{std::numeric_limits<double>::quiet_NaN()};
    };
    EXPECT_THROW(atlas::differential_equations::rk4(non_finite, 0.0, 1.0, initial, 10),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::rk45_adaptive(decay, 0.0, 1.0, initial, 0.0),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::rk45_adaptive(decay, 0.0, 1.0, initial, 1e-6,
                                                              0.0),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::rk45_adaptive(decay, 0.0, 1.0, initial, 1e-6,
                                                              0.1, 1.0, 0.01),
                 AtlasError);
    EXPECT_THROW(atlas::differential_equations::rk45_adaptive(decay, 0.0, 1.0, initial, 1e-6,
                                                              0.1, 1e-12, 1.0, 0),
                 AtlasError);
}

}  // namespace
