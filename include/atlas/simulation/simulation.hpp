#pragma once

#include <cstddef>
#include <vector>

namespace atlas::simulation {

struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};

    Vec3 operator+(const Vec3& other) const noexcept;
    Vec3 operator-(const Vec3& other) const noexcept;
    Vec3 operator*(double scalar) const noexcept;
    Vec3 operator/(double scalar) const;
    Vec3 operator-() const noexcept;
    Vec3& operator+=(const Vec3& other) noexcept;
    Vec3& operator-=(const Vec3& other) noexcept;
    Vec3& operator*=(double scalar) noexcept;
    double norm_squared() const noexcept;
    double norm() const noexcept;
};

double dot(const Vec3& first, const Vec3& second) noexcept;
Vec3 cross(const Vec3& first, const Vec3& second) noexcept;

struct Particle {
    Vec3 position;
    Vec3 velocity;
    double mass{1.0};
};

struct OscillatorResult {
    std::vector<double> times;
    std::vector<double> positions;
    std::vector<double> velocities;
    double final_energy{0.0};
};

OscillatorResult simulate_harmonic_oscillator(double initial_position, double initial_velocity,
                                               double mass, double stiffness, double damping,
                                               double duration, double time_step);

struct NBodyResult {
    std::vector<Particle> particles;
    double time{0.0};
    int steps{0};
    double initial_energy{0.0};
    double final_energy{0.0};
};

double nbody_kinetic_energy(const std::vector<Particle>& particles);
double nbody_potential_energy(const std::vector<Particle>& particles,
                              double gravitational_constant = 6.67430e-11,
                              double softening = 0.0);
double nbody_total_energy(const std::vector<Particle>& particles,
                          double gravitational_constant = 6.67430e-11, double softening = 0.0);

NBodyResult simulate_nbody(std::vector<Particle> particles, double duration, double time_step,
                           double gravitational_constant = 6.67430e-11, double softening = 0.0);

struct LotkaVolterraParameters {
    double alpha{1.0};
    double beta{0.1};
    double gamma{0.1};
    double delta{0.02};
};

struct PopulationSeries {
    std::vector<double> times;
    std::vector<double> prey;
    std::vector<double> predators;
};

PopulationSeries simulate_lotka_volterra(double initial_prey, double initial_predators,
                                         const LotkaVolterraParameters& parameters,
                                         double duration, double time_step);

struct SirParameters {
    double beta{0.3};
    double gamma{0.1};
};

struct SirSeries {
    std::vector<double> times;
    std::vector<double> susceptible;
    std::vector<double> infected;
    std::vector<double> recovered;
};

SirSeries simulate_sir(double initial_susceptible, double initial_infected,
                       double initial_recovered, const SirParameters& parameters, double duration,
                       double time_step);

struct HeatDiffusionConfig {
    double length{1.0};
    std::size_t cells{50};
    double diffusivity{1.0};
    double left_temperature{100.0};
    double right_temperature{0.0};
    std::vector<double> initial_temperatures;
};

struct HeatDiffusionResult {
    std::vector<double> positions;
    std::vector<double> temperatures;
    double time{0.0};
    int steps{0};
};

HeatDiffusionResult simulate_heat_diffusion(const HeatDiffusionConfig& config, double duration,
                                            double time_step);

}  // namespace atlas::simulation
