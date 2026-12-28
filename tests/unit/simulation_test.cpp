#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atlas/core/error.hpp"
#include "atlas/simulation/simulation.hpp"

namespace {

using atlas::core::AtlasError;
using atlas::simulation::HeatDiffusionConfig;
using atlas::simulation::LotkaVolterraParameters;
using atlas::simulation::Particle;
using atlas::simulation::SirParameters;
using atlas::simulation::Vec3;

TEST(Simulation, VectorAlgebraAndHarmonicOscillator) {
    const Vec3 first{1.0, 2.0, 3.0};
    const Vec3 second{4.0, 5.0, 6.0};
    const Vec3 sum = first + second;
    EXPECT_DOUBLE_EQ(sum.x, 5.0);
    EXPECT_DOUBLE_EQ(sum.y, 7.0);
    EXPECT_DOUBLE_EQ(sum.z, 9.0);
    const Vec3 difference = second - first;
    EXPECT_DOUBLE_EQ(difference.x, 3.0);
    EXPECT_DOUBLE_EQ(difference.y, 3.0);
    EXPECT_DOUBLE_EQ(difference.z, 3.0);
    const Vec3 scaled = first * 2.0;
    EXPECT_DOUBLE_EQ(scaled.z, 6.0);
    const Vec3 divided = second / 2.0;
    EXPECT_DOUBLE_EQ(divided.x, 2.0);
    EXPECT_DOUBLE_EQ(atlas::simulation::dot(first, second), 32.0);
    const Vec3 product = atlas::simulation::cross(first, second);
    EXPECT_DOUBLE_EQ(product.x, -3.0);
    EXPECT_DOUBLE_EQ(product.y, 6.0);
    EXPECT_DOUBLE_EQ(product.z, -3.0);
    EXPECT_DOUBLE_EQ(first.norm_squared(), 14.0);
    EXPECT_DOUBLE_EQ(first.norm(), std::sqrt(14.0));
    EXPECT_THROW(first / 0.0, AtlasError);
    Vec3 mutable_vector{1.0, 2.0, 3.0};
    mutable_vector += first;
    EXPECT_DOUBLE_EQ(mutable_vector.y, 4.0);
    mutable_vector -= first;
    mutable_vector *= 3.0;
    EXPECT_DOUBLE_EQ(mutable_vector.z, 9.0);
    const Vec3 negated = -first;
    EXPECT_DOUBLE_EQ(negated.x, -1.0);

    const double pi = std::acos(-1.0);
    const auto result = atlas::simulation::simulate_harmonic_oscillator(1.0, 0.0, 1.0, 4.0, 0.0,
                                                                         pi, 0.01);
    ASSERT_GT(result.times.size(), 300U);
    EXPECT_NEAR(result.times.back(), pi, 1e-12);
    EXPECT_NEAR(result.positions.back(), 1.0, 1e-5);
    EXPECT_NEAR(result.velocities.back(), 0.0, 1e-5);
    EXPECT_NEAR(result.final_energy, 2.0, 1e-5);
}

TEST(Simulation, DampedOscillatorDissipatesEnergy) {
    const auto damped = atlas::simulation::simulate_harmonic_oscillator(1.0, 0.0, 1.0, 1.0, 0.5,
                                                                        10.0, 0.01);
    EXPECT_NEAR(damped.times.back(), 10.0, 1e-12);
    EXPECT_LT(damped.final_energy, 0.05);
    EXPECT_GT(damped.final_energy, 0.0);
    EXPECT_THROW(atlas::simulation::simulate_harmonic_oscillator(1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
                                                                  0.01),
                 AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_harmonic_oscillator(1.0, 0.0, 1.0, -1.0, 0.0, 1.0,
                                                                  0.01),
                 AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_harmonic_oscillator(1.0, 0.0, 1.0, 1.0, -0.1, 1.0,
                                                                  0.01),
                 AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_harmonic_oscillator(1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
                                                                  0.0),
                 AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_harmonic_oscillator(1.0, 0.0, 1.0, 1.0, 0.0, -1.0,
                                                                  0.01),
                 AtlasError);
    const auto zero = atlas::simulation::simulate_harmonic_oscillator(2.0, 3.0, 2.0, 1.0, 0.0,
                                                                       0.0, 0.1);
    ASSERT_EQ(zero.times.size(), 1U);
    EXPECT_DOUBLE_EQ(zero.positions.front(), 2.0);
    EXPECT_DOUBLE_EQ(zero.velocities.front(), 3.0);
}

TEST(Simulation, NBodyEnergyAndOrbit) {
    const Particle first{{-1.0, 0.0, 0.0}, {0.0, -0.5, 0.0}, 1.0};
    const Particle second{{1.0, 0.0, 0.0}, {0.0, 0.5, 0.0}, 1.0};
    const std::vector<Particle> orbit{first, second};
    EXPECT_DOUBLE_EQ(atlas::simulation::nbody_kinetic_energy(orbit), 0.25);
    EXPECT_DOUBLE_EQ(atlas::simulation::nbody_potential_energy(orbit, 1.0, 0.0), -0.5);
    EXPECT_DOUBLE_EQ(atlas::simulation::nbody_total_energy(orbit, 1.0, 0.0), -0.25);

    const double pi = std::acos(-1.0);
    const double period = 4.0 * pi;
    const auto result = atlas::simulation::simulate_nbody(orbit, period, 0.001, 1.0, 0.0);
    EXPECT_NEAR(result.time, period, 1e-9);
    EXPECT_GT(result.steps, 12000);
    EXPECT_DOUBLE_EQ(result.initial_energy, -0.25);
    EXPECT_NEAR(result.final_energy, result.initial_energy, 1e-5);

    const std::vector<Particle> coincident{Particle{}, Particle{}};
    EXPECT_THROW(atlas::simulation::nbody_total_energy(coincident, 1.0, 0.0), AtlasError);
    EXPECT_NEAR(atlas::simulation::nbody_total_energy(coincident, 1.0, 0.1), -10.0, 1e-12);

    Particle invalid_mass{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, -1.0};
    EXPECT_THROW(atlas::simulation::simulate_nbody({invalid_mass}, 1.0, 0.1), AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_nbody(orbit, -1.0, 0.1, 1.0), AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_nbody(orbit, 1.0, 0.0, 1.0), AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_nbody(orbit, 1.0, 0.1, -1.0), AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_nbody(orbit, 1.0, 0.1, 1.0, -0.1), AtlasError);

    const auto zero = atlas::simulation::simulate_nbody(orbit, 0.0, 0.1, 1.0);
    EXPECT_EQ(zero.steps, 0);
    EXPECT_DOUBLE_EQ(zero.time, 0.0);
}

TEST(Simulation, LotkaVolterraEquilibriumAndInvariant) {
    LotkaVolterraParameters parameters;
    const auto equilibrium = atlas::simulation::simulate_lotka_volterra(5.0, 10.0, parameters,
                                                                        10.0, 0.01);
    ASSERT_EQ(equilibrium.times.size(), 1001U);
    for (double value : equilibrium.prey) {
        EXPECT_NEAR(value, 5.0, 1e-8);
    }
    for (double value : equilibrium.predators) {
        EXPECT_NEAR(value, 10.0, 1e-8);
    }

    const auto orbit = atlas::simulation::simulate_lotka_volterra(10.0, 5.0, parameters, 20.0,
                                                                  0.01);
    const auto invariant = [&](double prey, double predators) {
        return parameters.delta * prey - parameters.gamma * std::log(prey) +
               parameters.beta * predators - parameters.alpha * std::log(predators);
    };
    const double initial_invariant = invariant(10.0, 5.0);
    const double final_invariant =
        invariant(orbit.prey.back(), orbit.predators.back());
    EXPECT_NEAR(final_invariant, initial_invariant, 1e-5);
    for (std::size_t i = 0; i < orbit.prey.size(); ++i) {
        EXPECT_GT(orbit.prey[i], 0.0);
        EXPECT_GT(orbit.predators[i], 0.0);
    }
    const auto zero = atlas::simulation::simulate_lotka_volterra(10.0, 5.0, parameters, 0.0,
                                                                 0.01);
    ASSERT_EQ(zero.times.size(), 1U);
    EXPECT_DOUBLE_EQ(zero.prey.front(), 10.0);
    EXPECT_DOUBLE_EQ(zero.predators.front(), 5.0);
    EXPECT_THROW(atlas::simulation::simulate_lotka_volterra(-1.0, 5.0, parameters, 1.0, 0.01),
                 AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_lotka_volterra(10.0, 5.0, parameters, 1.0, 0.0),
                 AtlasError);
    LotkaVolterraParameters invalid = parameters;
    invalid.beta = -0.1;
    EXPECT_THROW(atlas::simulation::simulate_lotka_volterra(10.0, 5.0, invalid, 1.0, 0.01),
                 AtlasError);
}

TEST(Simulation, SirConservesPopulation) {
    SirParameters parameters;
    const auto result = atlas::simulation::simulate_sir(999.0, 1.0, 0.0, parameters, 100.0,
                                                        0.1);
    ASSERT_EQ(result.times.size(), 1001U);
    double peak_infected = 0.0;
    for (std::size_t i = 0; i < result.times.size(); ++i) {
        const double total = result.susceptible[i] + result.infected[i] + result.recovered[i];
        EXPECT_NEAR(total, 1000.0, 1e-9);
        peak_infected = std::max(peak_infected, result.infected[i]);
    }
    EXPECT_GT(peak_infected, 1.0);
    EXPECT_LT(result.susceptible.back(), 999.0);
    EXPECT_GT(result.recovered.back(), 0.0);
    EXPECT_LT(result.infected.back(), peak_infected);
    EXPECT_THROW(atlas::simulation::simulate_sir(999.0, 1.0, 0.0, parameters, 1.0, 0.0),
                 AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_sir(-1.0, 1.0, 0.0, parameters, 1.0, 0.1),
                 AtlasError);
    EXPECT_THROW(atlas::simulation::simulate_sir(0.0, 0.0, 0.0, parameters, 1.0, 0.1),
                 AtlasError);
    SirParameters invalid;
    invalid.beta = -0.3;
    EXPECT_THROW(atlas::simulation::simulate_sir(999.0, 1.0, 0.0, invalid, 1.0, 0.1),
                 AtlasError);
}

TEST(Simulation, HeatDiffusionConvergesAndPreservesSteadyState) {
    constexpr std::size_t cells = 10;
    HeatDiffusionConfig config;
    config.cells = cells;
    config.length = 1.0;
    config.diffusivity = 1.0;
    config.left_temperature = 100.0;
    config.right_temperature = 0.0;
    config.initial_temperatures.resize(cells + 1);
    for (std::size_t i = 0; i <= cells; ++i) {
        const double position = static_cast<double>(i) / static_cast<double>(cells);
        config.initial_temperatures[i] = 100.0 * (1.0 - position);
    }
    const auto steady = atlas::simulation::simulate_heat_diffusion(config, 0.1, 0.002);
    EXPECT_EQ(steady.steps, 50);
    EXPECT_NEAR(steady.time, 0.1, 1e-12);
    EXPECT_NEAR(steady.positions.front(), 0.0, 1e-12);
    EXPECT_NEAR(steady.positions.back(), 1.0, 1e-12);
    for (std::size_t i = 0; i <= cells; ++i) {
        EXPECT_NEAR(steady.temperatures[i], config.initial_temperatures[i], 1e-10);
    }

    config.initial_temperatures.clear();
    const auto transient = atlas::simulation::simulate_heat_diffusion(config, 2.0, 0.002);
    EXPECT_EQ(transient.steps, 1000);
    EXPECT_NEAR(transient.temperatures.front(), 100.0, 1e-12);
    EXPECT_NEAR(transient.temperatures.back(), 0.0, 1e-12);
    for (std::size_t i = 1; i < cells; ++i) {
        const double expected = 100.0 * (1.0 - transient.positions[i]);
        EXPECT_NEAR(transient.temperatures[i], expected, 1e-3);
    }

    EXPECT_THROW(atlas::simulation::simulate_heat_diffusion(config, 0.1, 0.006), AtlasError);
    config.cells = 1;
    EXPECT_THROW(atlas::simulation::simulate_heat_diffusion(config, 0.1, 0.002), AtlasError);
    config.cells = cells;
    config.initial_temperatures = {0.0, 1.0};
    EXPECT_THROW(atlas::simulation::simulate_heat_diffusion(config, 0.1, 0.002), AtlasError);
    config.initial_temperatures = std::vector<double>(cells + 1, 0.0);
    config.initial_temperatures[3] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(atlas::simulation::simulate_heat_diffusion(config, 0.1, 0.002), AtlasError);

    config.initial_temperatures.clear();
    const auto zero = atlas::simulation::simulate_heat_diffusion(config, 0.0, 0.002);
    EXPECT_EQ(zero.steps, 0);
    EXPECT_DOUBLE_EQ(zero.time, 0.0);
    EXPECT_DOUBLE_EQ(zero.temperatures.front(), 100.0);
    EXPECT_DOUBLE_EQ(zero.temperatures.back(), 0.0);
}

}  // namespace
