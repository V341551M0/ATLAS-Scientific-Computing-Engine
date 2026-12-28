#include "atlas/differential_equations/ode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include "atlas/core/error.hpp"

namespace atlas::differential_equations {

namespace {

using linear_algebra::Vector;

void require_function(const OdeFunction& function, const char* context) {
    if (!function) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "ODE function must not be empty", context);
    }
}

void require_initial_state(const Vector& state, const char* context) {
    if (state.empty()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "initial state must not be empty", context);
    }
    for (std::size_t i = 0; i < state.size(); ++i) {
        if (!std::isfinite(state[i])) {
            throw core::AtlasError(core::ErrorCode::invalid_argument,
                                   "initial state must be finite", context);
        }
    }
}

void require_time_domain(double t0, double t1, const char* context) {
    if (!std::isfinite(t0) || !std::isfinite(t1)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "time bounds must be finite", context);
    }
    if (t1 < t0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "final time must not precede initial time", context);
    }
}

void require_fixed_steps(int steps, const char* context) {
    if (steps <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "step count must be positive", context);
    }
}

Vector evaluate(const OdeFunction& function, double t, const Vector& state, const char* context) {
    Vector result = function(t, state);
    if (result.size() != state.size()) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "ODE function output dimension does not match state", context);
    }
    for (std::size_t i = 0; i < result.size(); ++i) {
        if (!std::isfinite(result[i])) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "ODE function produced a non-finite derivative", context);
        }
    }
    return result;
}

Vector add_scaled(const Vector& base, const Vector& increment, double scale) {
    return base + increment * scale;
}

OdeResult fixed_step_integration(const OdeFunction& function, double t0, double t1,
                                 const Vector& initial_state, int steps, int stages,
                                 const char* context) {
    require_function(function, context);
    require_initial_state(initial_state, context);
    require_time_domain(t0, t1, context);
    require_fixed_steps(steps, context);
    if (t0 == t1) {
        return {initial_state, t0, 0, 0, true};
    }
    const double h = (t1 - t0) / static_cast<double>(steps);
    Vector state = initial_state;
    double time = t0;
    int evaluations = 0;
    for (int step = 0; step < steps; ++step) {
        if (stages == 1) {
            [[maybe_unused]] const Vector k1 =
                evaluate(function, time, state, context);
            ++evaluations;
            state = add_scaled(state, k1, h);
        } else if (stages == 2) {
            const Vector k1 = evaluate(function, time, state, context);
            const Vector k2 =
                evaluate(function, time + 0.5 * h, add_scaled(state, k1, 0.5 * h), context);
            evaluations += 2;
            state = add_scaled(state, k2, h);
        } else {
            const Vector k1 = evaluate(function, time, state, context);
            const Vector k2 =
                evaluate(function, time + 0.5 * h, add_scaled(state, k1, 0.5 * h), context);
            const Vector k3 =
                evaluate(function, time + 0.5 * h, add_scaled(state, k2, 0.5 * h), context);
            const Vector k4 = evaluate(function, time + h, add_scaled(state, k3, h), context);
            evaluations += 4;
            state = state + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6.0);
        }
        time = (step + 1 == steps) ? t1 : t0 + static_cast<double>(step + 1) * h;
        for (std::size_t i = 0; i < state.size(); ++i) {
            if (!std::isfinite(state[i])) {
                throw core::AtlasError(core::ErrorCode::numerical_error,
                                       "integration state became non-finite", context);
            }
        }
    }
    return {state, t1, steps, evaluations, true};
}

Vector dormand_prince_candidate(const OdeFunction& function, double time, const Vector& state,
                                double h, std::array<Vector, 7>& stages, int& evaluations,
                                const char* context) {
    stages[0] = evaluate(function, time, state, context);
    stages[1] = evaluate(function, time + h / 5.0,
                         state + stages[0] * (h / 5.0), context);
    stages[2] = evaluate(function, time + 3.0 * h / 10.0,
                         state + (stages[0] * (3.0 / 40.0) + stages[1] * (9.0 / 40.0)) * h,
                         context);
    stages[3] = evaluate(
        function, time + 4.0 * h / 5.0,
        state + (stages[0] * (44.0 / 45.0) + stages[1] * (-56.0 / 15.0) +
                 stages[2] * (32.0 / 9.0)) *
                    h,
        context);
    stages[4] = evaluate(
        function, time + 8.0 * h / 9.0,
        state + (stages[0] * (19372.0 / 6561.0) + stages[1] * (-25360.0 / 2187.0) +
                 stages[2] * (64448.0 / 6561.0) + stages[3] * (-212.0 / 729.0)) *
                    h,
        context);
    stages[5] = evaluate(
        function, time + h,
        state + (stages[0] * (9017.0 / 3168.0) + stages[1] * (-355.0 / 33.0) +
                 stages[2] * (46732.0 / 5247.0) + stages[3] * (49.0 / 176.0) +
                 stages[4] * (-5103.0 / 18656.0)) *
                    h,
        context);
    const Vector fifth =
        state + (stages[0] * (35.0 / 384.0) + stages[2] * (500.0 / 1113.0) +
                 stages[3] * (125.0 / 192.0) + stages[4] * (-2187.0 / 6784.0) +
                 stages[5] * (11.0 / 84.0)) *
                    h;
    stages[6] = evaluate(function, time + h, fifth, context);
    evaluations += 7;
    return fifth;
}

Vector dormand_prince_error(const std::array<Vector, 7>& stages, double h) {
    return (stages[0] * (71.0 / 57600.0) + stages[2] * (-71.0 / 16695.0) +
            stages[3] * (71.0 / 1920.0) + stages[4] * (-17253.0 / 339200.0) +
            stages[5] * (22.0 / 525.0) + stages[6] * (-1.0 / 40.0)) *
           h;
}

double error_norm(const Vector& error, const Vector& state, const Vector& candidate,
                  double tolerance) {
    double total = 0.0;
    for (std::size_t i = 0; i < error.size(); ++i) {
        const double scale =
            tolerance * std::max(1.0, std::max(std::abs(state[i]), std::abs(candidate[i])));
        const double ratio = error[i] / scale;
        total += ratio * ratio;
    }
    return std::sqrt(total / static_cast<double>(error.size()));
}

}  // namespace

OdeResult forward_euler(const OdeFunction& function, double t0, double t1,
                        const Vector& initial_state, int steps) {
    return fixed_step_integration(function, t0, t1, initial_state, steps, 1, "forward_euler");
}

OdeResult midpoint_method(const OdeFunction& function, double t0, double t1,
                          const Vector& initial_state, int steps) {
    return fixed_step_integration(function, t0, t1, initial_state, steps, 2, "midpoint_method");
}

OdeResult rk4(const OdeFunction& function, double t0, double t1,
              const Vector& initial_state, int steps) {
    return fixed_step_integration(function, t0, t1, initial_state, steps, 4, "rk4");
}

OdeResult rk45_adaptive(const OdeFunction& function, double t0, double t1,
                        const Vector& initial_state, double tolerance, double initial_step,
                        double min_step, double max_step, int max_steps) {
    require_function(function, "rk45_adaptive");
    require_initial_state(initial_state, "rk45_adaptive");
    require_time_domain(t0, t1, "rk45_adaptive");
    if (!(tolerance > 0.0) || !std::isfinite(tolerance)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "tolerance must be finite and positive", "rk45_adaptive");
    }
    if (!(initial_step > 0.0) || !std::isfinite(initial_step)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "initial step must be finite and positive", "rk45_adaptive");
    }
    if (!(min_step > 0.0) || !std::isfinite(min_step)) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "minimum step must be finite and positive", "rk45_adaptive");
    }
    if (!(max_step > 0.0) || !std::isfinite(max_step) || max_step < min_step) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "maximum step must be finite, positive and at least minimum step",
                               "rk45_adaptive");
    }
    if (max_steps <= 0) {
        throw core::AtlasError(core::ErrorCode::invalid_argument,
                               "maximum steps must be positive", "rk45_adaptive");
    }
    if (t0 == t1) {
        return {initial_state, t0, 0, 0, true};
    }

    Vector state = initial_state;
    double time = t0;
    double step = std::clamp(initial_step, min_step, max_step);
    int accepted_steps = 0;
    int evaluations = 0;
    std::array<Vector, 7> stages;
    while (time < t1) {
        if (accepted_steps >= max_steps) {
            return {state, time, accepted_steps, evaluations, false};
        }
        double actual_step = std::min(step, t1 - time);
        const bool final_step = actual_step >= t1 - time;
        if (actual_step < min_step && !final_step) {
            throw core::AtlasError(core::ErrorCode::numerical_error,
                                   "adaptive step size underflowed", "rk45_adaptive");
        }
        Vector candidate =
            dormand_prince_candidate(function, time, state, actual_step, stages, evaluations,
                                     "rk45_adaptive");
        const Vector error = dormand_prince_error(stages, actual_step);
        const double norm = error_norm(error, state, candidate, tolerance);
        double factor = norm == 0.0 ? 5.0 : 0.9 * std::pow(norm, -0.2);
        factor = std::clamp(factor, 0.2, 5.0);
        if (norm <= 1.0) {
            time += actual_step;
            if (final_step) {
                time = t1;
            }
            state = std::move(candidate);
            for (std::size_t i = 0; i < state.size(); ++i) {
                if (!std::isfinite(state[i])) {
                    throw core::AtlasError(core::ErrorCode::numerical_error,
                                           "integration state became non-finite",
                                           "rk45_adaptive");
                }
            }
            ++accepted_steps;
            if (!final_step) {
                step = std::clamp(actual_step * factor, min_step, max_step);
            }
        } else {
            const double reduced = actual_step * factor;
            if (reduced < min_step) {
                throw core::AtlasError(core::ErrorCode::numerical_error,
                                       "adaptive step size underflowed", "rk45_adaptive");
            }
            step = reduced;
        }
    }
    return {state, t1, accepted_steps, evaluations, true};
}

}  // namespace atlas::differential_equations
