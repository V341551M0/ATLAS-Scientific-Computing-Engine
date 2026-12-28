#include "atlas/simulation/simulation.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::simulation {

namespace {

void require_finite(double value, const char* name, const char* context) {
    if (!std::isfinite(value)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be finite", context);
    }
}

void require_positive(double value, const char* name, const char* context) {
    require_finite(value, name, context);
    if (value <= 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be positive", context);
    }
}

void require_non_negative(double value, const char* name, const char* context) {
    require_finite(value, name, context);
    if (value < 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               std::string(name) + " must be non-negative", context);
    }
}

void validate_particles(const std::vector<Particle>& particles, const char* context) {
    for (const Particle& particle : particles) {
        require_positive(particle.mass, "particle mass", context);
        require_finite(particle.position.x, "particle position", context);
        require_finite(particle.position.y, "particle position", context);
        require_finite(particle.position.z, "particle position", context);
        require_finite(particle.velocity.x, "particle velocity", context);
        require_finite(particle.velocity.y, "particle velocity", context);
        require_finite(particle.velocity.z, "particle velocity", context);
    }
}

std::vector<Vec3> nbody_accelerations(const std::vector<Particle>& particles,
                                      double gravitational_constant, double softening) {
    const auto count = particles.size();
    std::vector<Vec3> accelerations(count);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            if (i == j) {
                continue;
            }
            const Vec3 difference = particles[j].position - particles[i].position;
            const double distance_squared = difference.norm_squared() + softening * softening;
            if (distance_squared <= 0.0) {
                if (gravitational_constant == 0.0) {
                    continue;
                }
                throw core::AtlasError(core::ErrorCode::domain_error,
                                       "coincident particles require softening",
                                       "simulate_nbody");
            }
            const double inverse_distance_cubed =
                1.0 / (distance_squared * std::sqrt(distance_squared));
            accelerations[i] += difference *
                                (gravitational_constant * particles[j].mass *
                                 inverse_distance_cubed);
        }
    }
    return accelerations;
}

void rk4_step(double& x, double& y, double& z, double step,
              const std::function<void(double, double, double, double&, double&, double&)>&
                  derivative) {
    double k1x = 0.0;
    double k1y = 0.0;
    double k1z = 0.0;
    double k2x = 0.0;
    double k2y = 0.0;
    double k2z = 0.0;
    double k3x = 0.0;
    double k3y = 0.0;
    double k3z = 0.0;
    double k4x = 0.0;
    double k4y = 0.0;
    double k4z = 0.0;
    derivative(x, y, z, k1x, k1y, k1z);
    derivative(x + 0.5 * step * k1x, y + 0.5 * step * k1y, z + 0.5 * step * k1z, k2x, k2y,
               k2z);
    derivative(x + 0.5 * step * k2x, y + 0.5 * step * k2y, z + 0.5 * step * k2z, k3x, k3y,
               k3z);
    derivative(x + step * k3x, y + step * k3y, z + step * k3z, k4x, k4y, k4z);
    x += step * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0;
    y += step * (k1y + 2.0 * k2y + 2.0 * k3y + k4y) / 6.0;
    z += step * (k1z + 2.0 * k2z + 2.0 * k3z + k4z) / 6.0;
}

}  // namespace

Vec3 Vec3::operator+(const Vec3& other) const noexcept {
    return {x + other.x, y + other.y, z + other.z};
}

Vec3 Vec3::operator-(const Vec3& other) const noexcept {
    return {x - other.x, y - other.y, z - other.z};
}

Vec3 Vec3::operator*(double scalar) const noexcept {
    return {x * scalar, y * scalar, z * scalar};
}

Vec3 Vec3::operator/(double scalar) const {
    if (scalar == 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument, "division by zero in Vec3",
                               "Vec3::operator/");
    }
    return {x / scalar, y / scalar, z / scalar};
}

Vec3 Vec3::operator-() const noexcept {
    return {-x, -y, -z};
}

Vec3& Vec3::operator+=(const Vec3& other) noexcept {
    x += other.x;
    y += other.y;
    z += other.z;
    return *this;
}

Vec3& Vec3::operator-=(const Vec3& other) noexcept {
    x -= other.x;
    y -= other.y;
    z -= other.z;
    return *this;
}

Vec3& Vec3::operator*=(double scalar) noexcept {
    x *= scalar;
    y *= scalar;
    z *= scalar;
    return *this;
}

double Vec3::norm_squared() const noexcept {
    return dot(*this, *this);
}

double Vec3::norm() const noexcept {
    return std::sqrt(norm_squared());
}

double dot(const Vec3& first, const Vec3& second) noexcept {
    return first.x * second.x + first.y * second.y + first.z * second.z;
}

Vec3 cross(const Vec3& first, const Vec3& second) noexcept {
    return {first.y * second.z - first.z * second.y,
            first.z * second.x - first.x * second.z,
            first.x * second.y - first.y * second.x};
}

OscillatorResult simulate_harmonic_oscillator(double initial_position, double initial_velocity,
                                               double mass, double stiffness, double damping,
                                               double duration, double time_step) {
    constexpr const char* context = "simulate_harmonic_oscillator";
    require_finite(initial_position, "initial position", context);
    require_finite(initial_velocity, "initial velocity", context);
    require_positive(mass, "mass", context);
    require_non_negative(stiffness, "stiffness", context);
    require_non_negative(damping, "damping", context);
    require_non_negative(duration, "duration", context);
    require_positive(time_step, "time step", context);

    OscillatorResult result;
    double position = initial_position;
    double velocity = initial_velocity;
    result.times.push_back(0.0);
    result.positions.push_back(position);
    result.velocities.push_back(velocity);
    double time = 0.0;
    const int total_steps = duration > 0.0
                                ? static_cast<int>(std::ceil(duration / time_step - 1e-12))
                                : 0;
    for (int index = 0; index < total_steps; ++index) {
        const double step = index + 1 == total_steps ? duration - time : time_step;
        const auto acceleration = [&](double x, double v) {
            return (-stiffness * x - damping * v) / mass;
        };
        const double k1x = velocity;
        const double k1v = acceleration(position, velocity);
        const double k2x = velocity + 0.5 * step * k1v;
        const double k2v = acceleration(position + 0.5 * step * k1x, velocity + 0.5 * step * k1v);
        const double k3x = velocity + 0.5 * step * k2v;
        const double k3v = acceleration(position + 0.5 * step * k2x, velocity + 0.5 * step * k2v);
        const double k4x = velocity + step * k3v;
        const double k4v = acceleration(position + step * k3x, velocity + step * k3v);
        position += step * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0;
        velocity += step * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0;
        time += step;
        result.times.push_back(time);
        result.positions.push_back(position);
        result.velocities.push_back(velocity);
    }
    if (total_steps > 0) {
        result.times.back() = duration;
    }
    result.final_energy =
        0.5 * mass * velocity * velocity + 0.5 * stiffness * position * position;
    return result;
}

double nbody_kinetic_energy(const std::vector<Particle>& particles) {
    validate_particles(particles, "nbody_kinetic_energy");
    double energy = 0.0;
    for (const Particle& particle : particles) {
        energy += 0.5 * particle.mass * particle.velocity.norm_squared();
    }
    return energy;
}

double nbody_potential_energy(const std::vector<Particle>& particles,
                              double gravitational_constant, double softening) {
    constexpr const char* context = "nbody_potential_energy";
    validate_particles(particles, context);
    require_non_negative(gravitational_constant, "gravitational constant", context);
    require_non_negative(softening, "softening", context);
    double energy = 0.0;
    for (std::size_t i = 0; i < particles.size(); ++i) {
        for (std::size_t j = i + 1; j < particles.size(); ++j) {
            const double distance_squared = (particles[j].position - particles[i].position)
                                                .norm_squared() +
                                            softening * softening;
            if (distance_squared <= 0.0) {
                if (gravitational_constant == 0.0) {
                    continue;
                }
                throw core::AtlasError(core::ErrorCode::domain_error,
                                       "coincident particles require softening", context);
            }
            energy -= gravitational_constant * particles[i].mass * particles[j].mass /
                      std::sqrt(distance_squared);
        }
    }
    return energy;
}

double nbody_total_energy(const std::vector<Particle>& particles, double gravitational_constant,
                          double softening) {
    return nbody_kinetic_energy(particles) +
           nbody_potential_energy(particles, gravitational_constant, softening);
}

NBodyResult simulate_nbody(std::vector<Particle> particles, double duration, double time_step,
                           double gravitational_constant, double softening) {
    constexpr const char* context = "simulate_nbody";
    validate_particles(particles, context);
    require_non_negative(duration, "duration", context);
    require_positive(time_step, "time step", context);
    require_non_negative(gravitational_constant, "gravitational constant", context);
    require_non_negative(softening, "softening", context);

    NBodyResult result;
    result.particles = std::move(particles);
    result.initial_energy =
        nbody_total_energy(result.particles, gravitational_constant, softening);
    double time = 0.0;
    const int total_steps = duration > 0.0
                                ? static_cast<int>(std::ceil(duration / time_step - 1e-12))
                                : 0;
    for (int index = 0; index < total_steps; ++index) {
        const double step = index + 1 == total_steps ? duration - time : time_step;
        std::vector<Vec3> accelerations =
            nbody_accelerations(result.particles, gravitational_constant, softening);
        for (std::size_t i = 0; i < result.particles.size(); ++i) {
            result.particles[i].position +=
                result.particles[i].velocity * step + accelerations[i] * (0.5 * step * step);
            result.particles[i].velocity += accelerations[i] * (0.5 * step);
        }
        const std::vector<Vec3> next_accelerations =
            nbody_accelerations(result.particles, gravitational_constant, softening);
        for (std::size_t i = 0; i < result.particles.size(); ++i) {
            result.particles[i].velocity += next_accelerations[i] * (0.5 * step);
        }
        time += step;
        ++result.steps;
    }
    result.time = total_steps > 0 ? duration : 0.0;
    result.final_energy =
        nbody_total_energy(result.particles, gravitational_constant, softening);
    return result;
}

PopulationSeries simulate_lotka_volterra(double initial_prey, double initial_predators,
                                         const LotkaVolterraParameters& parameters,
                                         double duration, double time_step) {
    constexpr const char* context = "simulate_lotka_volterra";
    require_non_negative(initial_prey, "initial prey", context);
    require_non_negative(initial_predators, "initial predators", context);
    require_non_negative(parameters.alpha, "alpha", context);
    require_non_negative(parameters.beta, "beta", context);
    require_non_negative(parameters.gamma, "gamma", context);
    require_non_negative(parameters.delta, "delta", context);
    require_non_negative(duration, "duration", context);
    require_positive(time_step, "time step", context);

    PopulationSeries result;
    double prey = initial_prey;
    double predators = initial_predators;
    result.times.push_back(0.0);
    result.prey.push_back(prey);
    result.predators.push_back(predators);
    const auto derivative = [&](double x, double y, double, double& dx, double& dy,
                                double& dz) {
        dz = 0.0;
        dx = parameters.alpha * x - parameters.beta * x * y;
        dy = parameters.delta * x * y - parameters.gamma * y;
    };
    double time = 0.0;
    double ignored = 0.0;
    const int total_steps = duration > 0.0
                                ? static_cast<int>(std::ceil(duration / time_step - 1e-12))
                                : 0;
    for (int index = 0; index < total_steps; ++index) {
        const double step = index + 1 == total_steps ? duration - time : time_step;
        rk4_step(prey, predators, ignored, step, derivative);
        time += step;
        result.times.push_back(time);
        result.prey.push_back(prey);
        result.predators.push_back(predators);
    }
    if (total_steps > 0) {
        result.times.back() = duration;
    }
    return result;
}

SirSeries simulate_sir(double initial_susceptible, double initial_infected,
                       double initial_recovered, const SirParameters& parameters, double duration,
                       double time_step) {
    constexpr const char* context = "simulate_sir";
    require_non_negative(initial_susceptible, "initial susceptible", context);
    require_non_negative(initial_infected, "initial infected", context);
    require_non_negative(initial_recovered, "initial recovered", context);
    require_non_negative(parameters.beta, "beta", context);
    require_non_negative(parameters.gamma, "gamma", context);
    require_non_negative(duration, "duration", context);
    require_positive(time_step, "time step", context);
    const double total = initial_susceptible + initial_infected + initial_recovered;
    if (total <= 0.0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "initial population must be positive", context);
    }

    SirSeries result;
    double susceptible = initial_susceptible;
    double infected = initial_infected;
    double recovered = initial_recovered;
    result.times.push_back(0.0);
    result.susceptible.push_back(susceptible);
    result.infected.push_back(infected);
    result.recovered.push_back(recovered);
    const auto derivative = [&](double s, double i, double, double& ds, double& di,
                                double& dr) {
        const double infection_rate = parameters.beta * s * i / total;
        ds = -infection_rate;
        di = infection_rate - parameters.gamma * i;
        dr = parameters.gamma * i;
    };
    double time = 0.0;
    const int total_steps = duration > 0.0
                                ? static_cast<int>(std::ceil(duration / time_step - 1e-12))
                                : 0;
    for (int index = 0; index < total_steps; ++index) {
        const double step = index + 1 == total_steps ? duration - time : time_step;
        rk4_step(susceptible, infected, recovered, step, derivative);
        time += step;
        result.times.push_back(time);
        result.susceptible.push_back(susceptible);
        result.infected.push_back(infected);
        result.recovered.push_back(recovered);
    }
    if (total_steps > 0) {
        result.times.back() = duration;
    }
    return result;
}

HeatDiffusionResult simulate_heat_diffusion(const HeatDiffusionConfig& config, double duration,
                                            double time_step) {
    constexpr const char* context = "simulate_heat_diffusion";
    require_positive(config.length, "length", context);
    require_positive(config.diffusivity, "diffusivity", context);
    require_finite(config.left_temperature, "left temperature", context);
    require_finite(config.right_temperature, "right temperature", context);
    require_non_negative(duration, "duration", context);
    require_positive(time_step, "time step", context);
    if (config.cells < 2) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "at least two cells are required", context);
    }
    const double spacing = config.length / static_cast<double>(config.cells);
    const double ratio = config.diffusivity * time_step / (spacing * spacing);
    if (ratio > 0.5 + 1e-12) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "time step violates the explicit stability condition",
                               context);
    }
    std::vector<double> temperatures(config.cells + 1, 0.0);
    if (!config.initial_temperatures.empty()) {
        if (config.initial_temperatures.size() != config.cells + 1) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "initial temperatures must match the grid size", context);
        }
        temperatures = config.initial_temperatures;
        for (double value : temperatures) {
            require_finite(value, "initial temperature", context);
        }
    }
    HeatDiffusionResult result;
    result.positions.resize(config.cells + 1);
    for (std::size_t i = 0; i <= config.cells; ++i) {
        result.positions[i] = spacing * static_cast<double>(i);
    }
    temperatures.front() = config.left_temperature;
    temperatures.back() = config.right_temperature;
    double time = 0.0;
    const int total_steps = duration > 0.0
                                ? static_cast<int>(std::ceil(duration / time_step - 1e-12))
                                : 0;
    for (int index = 0; index < total_steps; ++index) {
        const double step = index + 1 == total_steps ? duration - time : time_step;
        const double local_ratio = config.diffusivity * step / (spacing * spacing);
        std::vector<double> next = temperatures;
        for (std::size_t i = 1; i < config.cells; ++i) {
            next[i] = temperatures[i] +
                      local_ratio *
                          (temperatures[i + 1] - 2.0 * temperatures[i] + temperatures[i - 1]);
        }
        next.front() = config.left_temperature;
        next.back() = config.right_temperature;
        temperatures = std::move(next);
        time += step;
        ++result.steps;
    }
    result.temperatures = std::move(temperatures);
    result.time = total_steps > 0 ? duration : 0.0;
    return result;
}

}  // namespace atlas::simulation
