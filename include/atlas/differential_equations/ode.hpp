#pragma once

#include <functional>

#include "atlas/linear_algebra/vector.hpp"

namespace atlas::differential_equations {

using OdeFunction = std::function<linear_algebra::Vector(double, const linear_algebra::Vector&)>;

struct OdeResult {
    linear_algebra::Vector state;
    double time{0.0};
    int steps{0};
    int function_evaluations{0};
    bool converged{false};
};

OdeResult forward_euler(const OdeFunction& function, double t0, double t1,
                        const linear_algebra::Vector& initial_state, int steps);
OdeResult midpoint_method(const OdeFunction& function, double t0, double t1,
                          const linear_algebra::Vector& initial_state, int steps);
OdeResult rk4(const OdeFunction& function, double t0, double t1,
              const linear_algebra::Vector& initial_state, int steps);

OdeResult rk45_adaptive(const OdeFunction& function, double t0, double t1,
                        const linear_algebra::Vector& initial_state, double tolerance = 1e-6,
                        double initial_step = 1e-3, double min_step = 1e-12,
                        double max_step = 1.0, int max_steps = 100000);

}  // namespace atlas::differential_equations
